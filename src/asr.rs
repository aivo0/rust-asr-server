use crate::config::{Config, AsrConfig, LanguageModel, ModelType, PseudoStreamingConfig, MergeAlgorithm};
// use crate::vad::{VadService, VadResult};  // Temporarily disabled due to sherpa-rs update

// Temporary dummy types for VAD (disabled due to sherpa-rs update)
#[derive(Clone)]
struct VadService;
impl VadService {
    fn new<T>(_config: &T) -> Result<Self> {
        Ok(VadService)
    }
    #[allow(dead_code)]
    fn is_speech(&self, _audio: &[f32]) -> bool {
        true  // Always return true (no VAD)
    }
    fn create_session(&self, _session_id: Uuid) -> Result<()> {
        Ok(())
    }
    fn process_audio(&self, _session_id: Uuid, _audio: Vec<f32>) -> Result<VadResult> {
        Ok(VadResult {
            has_speech: true,
            speech_prob: 1.0,
            speech_segments: vec![],
        })
    }
    fn is_enabled(&self) -> bool {
        false
    }
    fn remove_session(&self, _session_id: Uuid) {}
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct VadResult {
    has_speech: bool,
    speech_prob: f32,
    speech_segments: Vec<(f32, f32)>,
}

use crate::audio_utils::AudioConverter;
use anyhow::{Context, Result};
use sherpa_rs::{sherpa_rs_sys, whisper::{WhisperRecognizer, WhisperConfig}};
use std::sync::Arc;
use std::ffi::CString;
use std::mem;
use tokio::sync::{mpsc, RwLock};
use std::sync::Mutex;
use tracing::{debug, error, info, warn};
use uuid::Uuid;
use std::collections::HashMap;
use std::process::Command;
use tempfile::NamedTempFile;

fn cstring_from_str(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new("").unwrap())
}

mod utils {
    use std::ffi::CStr;

    #[allow(dead_code)]
    pub fn cstr_to_string(ptr: *const i8) -> String {
        if ptr.is_null() {
            return String::new();
        }
        unsafe {
            CStr::from_ptr(ptr)
                .to_string_lossy()
                .into_owned()
        }
    }
}

#[derive(Clone)]
pub struct AsrService {
    config: Arc<AsrConfig>,
    active_sessions: Arc<RwLock<HashMap<Uuid, AsrSession>>>,
    recognizer_pools: Arc<HashMap<String, Vec<Arc<Mutex<Option<OnlineRecognizer>>>>>>,
    _processing_pool: Arc<rayon::ThreadPool>,
    vad_service: VadService,
}

pub struct OnlineRecognizer {
    recognizer: *const sherpa_rs_sys::SherpaOnnxOnlineRecognizer,
}

unsafe impl Send for OnlineRecognizer {}
unsafe impl Sync for OnlineRecognizer {}

impl Drop for OnlineRecognizer {
    fn drop(&mut self) {
        unsafe {
            if !self.recognizer.is_null() {
                sherpa_rs_sys::SherpaOnnxDestroyOnlineRecognizer(self.recognizer as *mut _);
            }
        }
    }
}

pub struct OnlineStream {
    stream: *mut sherpa_rs_sys::SherpaOnnxOnlineStream,
}

impl std::fmt::Debug for OnlineStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OnlineStream({:p})", self.stream)
    }
}

unsafe impl Send for OnlineStream {}
unsafe impl Sync for OnlineStream {}

impl Drop for OnlineStream {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                sherpa_rs_sys::SherpaOnnxDestroyOnlineStream(self.stream);
            }
        }
    }
}

// Trait for offline recognizers
pub trait OfflineRecognizerTrait: Send + Sync {
    fn transcribe(&mut self, sample_rate: u32, samples: &[f32]) -> Result<String>;
}

// Wrapper for Whisper recognizer
pub struct WhisperOfflineRecognizer {
    recognizer: WhisperRecognizer,
}

impl OfflineRecognizerTrait for WhisperOfflineRecognizer {
    fn transcribe(&mut self, sample_rate: u32, samples: &[f32]) -> Result<String> {
        let result = self.recognizer.transcribe(sample_rate, samples);
        Ok(result.text)
    }
}

unsafe impl Send for WhisperOfflineRecognizer {}
unsafe impl Sync for WhisperOfflineRecognizer {}

// Wrapper for NeMo Transducer recognizer using CLI subprocess
pub struct NemoTransducerRecognizer {
    encoder_path: String,
    decoder_path: String,
    joiner_path: String,
    tokens_path: String,
    num_threads: usize,
}

impl OfflineRecognizerTrait for NemoTransducerRecognizer {
    fn transcribe(&mut self, sample_rate: u32, samples: &[f32]) -> Result<String> {
        // Write audio to temporary WAV file
        let mut temp_file = NamedTempFile::new()?;
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };

        {
            let mut writer = hound::WavWriter::new(&mut temp_file, spec)?;
            for &sample in samples {
                let sample_i16 = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
                writer.write_sample(sample_i16)?;
            }
            writer.finalize()?;
        }

        // Call sherpa-onnx-offline CLI
        let output = Command::new("sherpa-onnx-offline")
            .arg(format!("--encoder={}", self.encoder_path))
            .arg(format!("--decoder={}", self.decoder_path))
            .arg(format!("--joiner={}", self.joiner_path))
            .arg(format!("--tokens={}", self.tokens_path))
            .arg(format!("--num-threads={}", self.num_threads))
            .arg("--model-type=nemo_transducer")
            .arg(temp_file.path())
            .output()
            .context("Failed to execute sherpa-onnx-offline")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("sherpa-onnx-offline failed: {}", stderr);
        }

        // sherpa-onnx-offline outputs to stdout
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        // Try stdout first, then stderr
        let combined = format!("{}{}", stdout, stderr);

        // Extract text from JSON output (format: {"text": "...", ...})
        if let Some(start) = combined.find(r#""text": ""#) {
            let text_start = start + r#""text": ""#.len();
            if let Some(end) = combined[text_start..].find('"') {
                let text = combined[text_start..text_start + end].to_string();
                return Ok(text);
            }
        }

        warn!("Could not parse text from sherpa-onnx-offline output");
        Ok(String::new())
    }
}

unsafe impl Send for NemoTransducerRecognizer {}
unsafe impl Sync for NemoTransducerRecognizer {}

// Offline recognizer for batch processing
pub struct OfflineRecognizer {
    recognizer: Box<dyn OfflineRecognizerTrait>,
    #[allow(dead_code)]
    audio_converter: AudioConverter,
}

unsafe impl Send for OfflineRecognizer {}
unsafe impl Sync for OfflineRecognizer {}

impl OfflineRecognizer {
    pub fn process_audio_chunk(&mut self, samples: &[f32], sample_rate: u32) -> Result<String> {
        self.recognizer.transcribe(sample_rate, samples)
    }
}

#[derive(Debug)]
pub enum SessionMode {
    OnlineStreaming { stream: OnlineStream },
    OfflineBuffered {
        buffer_size_seconds: f32,
        pseudo_streaming_config: Option<PseudoStreamingConfig>,
    },
}

pub struct AsrSession {
    pub last_activity: std::time::Instant,
    pub result_sender: mpsc::UnboundedSender<AsrResult>,
    pub accumulated_samples: Vec<f32>,
    pub mode: Option<SessionMode>,
    pub language: String,
    pub model_type: ModelType,
    // Pseudo-streaming state
    pub processed_samples: usize,
    pub last_transcription: Option<String>,
    pub overlap_region_text: Option<String>,
    pub cumulative_text: String,  // Accumulated text across all chunks
}

#[derive(Debug, Clone)]
pub struct AsrResult {
    pub session_id: Uuid,
    pub text: String,
    pub is_final: bool,
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub data: Vec<f32>,
    pub sample_rate: u32,
}

impl AsrService {
    fn get_recognizer_for_session(&self, session_id: Uuid, language: &str) -> Option<Arc<Mutex<Option<OnlineRecognizer>>>> {
        // Get the pool for the specified language
        let pool = self.recognizer_pools.get(language)?;

        // Use session_id hash to consistently map sessions to recognizers
        let session_hash = session_id.as_u128() as usize;
        let recognizer_index = session_hash % pool.len();
        Some(pool[recognizer_index].clone())
    }

    fn try_create_online_recognizer(config: &AsrConfig, model: &LanguageModel) -> Result<OnlineRecognizer> {
        let tokens = cstring_from_str(&model.tokens_path.as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default());
        let provider = cstring_from_str(&config.provider);
        let decoding_method = cstring_from_str("greedy_search");

        // Determine sample rate (use model-specific rate or config default)
        let sample_rate = model.sample_rate.unwrap_or(config.sample_rate) as i32;

        match model.model_type {
            ModelType::Transducer => {
                let encoder = cstring_from_str(&model.model_path.to_string_lossy());
                let decoder = cstring_from_str(&model.model_path.to_string_lossy().replace("encoder", "decoder"));
                let joiner = cstring_from_str(&model.model_path.to_string_lossy().replace("encoder", "joiner"));

                let online_config = unsafe {
                    sherpa_rs_sys::SherpaOnnxOnlineRecognizerConfig {
                        feat_config: sherpa_rs_sys::SherpaOnnxFeatureConfig {
                            sample_rate: sample_rate,
                            feature_dim: 80,
                        },
                        model_config: sherpa_rs_sys::SherpaOnnxOnlineModelConfig {
                            transducer: sherpa_rs_sys::SherpaOnnxOnlineTransducerModelConfig {
                                encoder: encoder.as_ptr(),
                                decoder: decoder.as_ptr(),
                                joiner: joiner.as_ptr(),
                            },
                            paraformer: mem::zeroed(),
                            zipformer2_ctc: mem::zeroed(),
                            nemo_ctc: mem::zeroed(),
                            tokens: tokens.as_ptr(),
                            num_threads: (config.num_threads as i32).max(4),
                            provider: provider.as_ptr(),
                            debug: 0,
                            model_type: std::ptr::null(),
                            modeling_unit: std::ptr::null(),
                            bpe_vocab: std::ptr::null(),
                            tokens_buf: std::ptr::null(),
                            tokens_buf_size: 0,
                        },
                        decoding_method: decoding_method.as_ptr(),
                        max_active_paths: 4,
                        enable_endpoint: 0,
                        rule1_min_trailing_silence: 1.2,
                        rule2_min_trailing_silence: 0.8,
                        rule3_min_utterance_length: 0.0,
                        hotwords_file: std::ptr::null(),
                        hotwords_score: 1.5,
                        ctc_fst_decoder_config: mem::zeroed(),
                        rule_fsts: std::ptr::null(),
                        rule_fars: std::ptr::null(),
                        blank_penalty: 0.0,
                        hotwords_buf: std::ptr::null(),
                        hotwords_buf_size: 0,
                        hr: mem::zeroed(),
                    }
                };

                let recognizer = unsafe { sherpa_rs_sys::SherpaOnnxCreateOnlineRecognizer(&online_config) };

                if recognizer.is_null() {
                    anyhow::bail!("Failed to create online transducer recognizer");
                }

                Ok(OnlineRecognizer { recognizer })
            }
            ModelType::Ctc => {
                let model_path = cstring_from_str(&model.model_path.to_string_lossy());

                let online_config = unsafe {
                    sherpa_rs_sys::SherpaOnnxOnlineRecognizerConfig {
                        feat_config: sherpa_rs_sys::SherpaOnnxFeatureConfig {
                            sample_rate: sample_rate,
                            feature_dim: 80,
                        },
                        model_config: sherpa_rs_sys::SherpaOnnxOnlineModelConfig {
                            transducer: mem::zeroed(),
                            paraformer: mem::zeroed(),
                            zipformer2_ctc: sherpa_rs_sys::SherpaOnnxOnlineZipformer2CtcModelConfig {
                                model: model_path.as_ptr(),
                            },
                            nemo_ctc: mem::zeroed(),
                            tokens: tokens.as_ptr(),
                            num_threads: (config.num_threads as i32).max(4),
                            provider: provider.as_ptr(),
                            debug: 0,
                            model_type: std::ptr::null(),
                            modeling_unit: std::ptr::null(),
                            bpe_vocab: std::ptr::null(),
                            tokens_buf: std::ptr::null(),
                            tokens_buf_size: 0,
                        },
                        decoding_method: decoding_method.as_ptr(),
                        max_active_paths: 4,
                        enable_endpoint: 0,
                        rule1_min_trailing_silence: 1.2,
                        rule2_min_trailing_silence: 0.8,
                        rule3_min_utterance_length: 0.0,
                        hotwords_file: std::ptr::null(),
                        hotwords_score: 1.5,
                        ctc_fst_decoder_config: mem::zeroed(),
                        rule_fsts: std::ptr::null(),
                        rule_fars: std::ptr::null(),
                        blank_penalty: 0.0,
                        hotwords_buf: std::ptr::null(),
                        hotwords_buf_size: 0,
                        hr: mem::zeroed(),
                    }
                };

                let recognizer = unsafe { sherpa_rs_sys::SherpaOnnxCreateOnlineRecognizer(&online_config) };

                if recognizer.is_null() {
                    anyhow::bail!("Failed to create online CTC recognizer");
                }

                Ok(OnlineRecognizer { recognizer })
            }
            ModelType::NemoCtc => {
                let model_path = cstring_from_str(&model.model_path.to_string_lossy());

                let online_config = unsafe {
                    sherpa_rs_sys::SherpaOnnxOnlineRecognizerConfig {
                        feat_config: sherpa_rs_sys::SherpaOnnxFeatureConfig {
                            sample_rate: sample_rate,
                            feature_dim: 80,
                        },
                        model_config: sherpa_rs_sys::SherpaOnnxOnlineModelConfig {
                            transducer: mem::zeroed(),
                            paraformer: mem::zeroed(),
                            zipformer2_ctc: mem::zeroed(),
                            nemo_ctc: sherpa_rs_sys::SherpaOnnxOnlineNemoCtcModelConfig {
                                model: model_path.as_ptr(),
                            },
                            tokens: tokens.as_ptr(),
                            num_threads: (config.num_threads as i32).max(4),
                            provider: provider.as_ptr(),
                            debug: 0,
                            model_type: std::ptr::null(),
                            modeling_unit: std::ptr::null(),
                            bpe_vocab: std::ptr::null(),
                            tokens_buf: std::ptr::null(),
                            tokens_buf_size: 0,
                        },
                        decoding_method: decoding_method.as_ptr(),
                        max_active_paths: 4,
                        enable_endpoint: 0,
                        rule1_min_trailing_silence: 1.2,
                        rule2_min_trailing_silence: 0.8,
                        rule3_min_utterance_length: 0.0,
                        hotwords_file: std::ptr::null(),
                        hotwords_score: 1.5,
                        ctc_fst_decoder_config: mem::zeroed(),
                        rule_fsts: std::ptr::null(),
                        rule_fars: std::ptr::null(),
                        blank_penalty: 0.0,
                        hotwords_buf: std::ptr::null(),
                        hotwords_buf_size: 0,
                        hr: mem::zeroed(),
                    }
                };

                let recognizer = unsafe { sherpa_rs_sys::SherpaOnnxCreateOnlineRecognizer(&online_config) };

                if recognizer.is_null() {
                    anyhow::bail!("Failed to create online NeMo CTC recognizer");
                }

                Ok(OnlineRecognizer { recognizer })
            }
            ModelType::Whisper => {
                // Whisper models use offline processing, but we'll create a dummy online recognizer
                // The actual Whisper processing will be handled separately with OfflineRecognizer
                anyhow::bail!("Whisper models require offline processing and are not supported in online mode")
            }
            ModelType::NemoTransducer => {
                anyhow::bail!("NeMo Transducer models require offline processing and are not supported in online mode")
            }
        }

    }

    pub fn try_create_offline_whisper_recognizer(config: &AsrConfig, model: &LanguageModel) -> Result<OfflineRecognizer> {
        let encoder_path = model.encoder_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Encoder path is required for Whisper models"))?;
        let decoder_path = model.decoder_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Decoder path is required for Whisper models"))?;
        let tokens_path = model.tokens_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Tokens path is required for Whisper models"))?;

        // Determine language (auto-detect if "auto", otherwise use specified language)
        let language = if model.language_code == "auto" {
            "auto".to_string()
        } else {
            model.language_code.clone()
        };

        let sample_rate = model.sample_rate.unwrap_or(config.sample_rate);

        let whisper_config = WhisperConfig {
            encoder: encoder_path.to_string_lossy().to_string(),
            decoder: decoder_path.to_string_lossy().to_string(),
            tokens: tokens_path.to_string_lossy().to_string(),
            language,
            bpe_vocab: None,
            tail_paddings: Some(0),
            provider: Some(config.provider.clone()),
            num_threads: Some(config.num_threads as i32),
            debug: false,
        };

        let whisper = WhisperRecognizer::new(whisper_config)
            .map_err(|e| anyhow::anyhow!("Failed to create Whisper recognizer: {}", e))?;

        let recognizer = Box::new(WhisperOfflineRecognizer {
            recognizer: whisper,
        });

        let audio_converter = AudioConverter::new(sample_rate);

        info!("Successfully created Whisper offline recognizer: {}", model.name);
        Ok(OfflineRecognizer {
            recognizer,
            audio_converter,
        })
    }

    pub fn try_create_offline_nemo_transducer_recognizer(config: &AsrConfig, model: &LanguageModel) -> Result<OfflineRecognizer> {
        let encoder_path = model.encoder_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Encoder path is required for NeMo transducer models"))?;
        let decoder_path = model.decoder_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Decoder path is required for NeMo transducer models"))?;
        let joiner_path = model.joiner_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Joiner path is required for NeMo transducer models"))?;
        let tokens_path = model.tokens_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Tokens path is required for NeMo transducer models"))?;

        let sample_rate = model.sample_rate.unwrap_or(config.sample_rate);

        let nemo_recognizer = NemoTransducerRecognizer {
            encoder_path: encoder_path.to_string_lossy().to_string(),
            decoder_path: decoder_path.to_string_lossy().to_string(),
            joiner_path: joiner_path.to_string_lossy().to_string(),
            tokens_path: tokens_path.to_string_lossy().to_string(),
            num_threads: config.num_threads,
        };

        let recognizer = Box::new(nemo_recognizer);
        let audio_converter = AudioConverter::new(sample_rate);

        info!("Successfully created NeMo transducer CLI-based offline recognizer: {}", model.name);
        Ok(OfflineRecognizer {
            recognizer,
            audio_converter,
        })
    }

    pub async fn new(config: &Config) -> Result<Self> {
        config.asr.validate_model_path()?;

        info!("Initializing ASR service with sherpa-onnx");

        // Initialize VAD service
        let vad_service = VadService::new(&config.vad)
            .context("Failed to initialize VAD service")?;

        let processing_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.processing.processing_threads)
            .thread_name(|i| format!("asr-worker-{}", i))
            .build()
            .context("Failed to create processing thread pool")?;

        // Create pools of recognizers for all streaming languages (Transducer/CTC)
        let num_recognizers = config.processing.processing_threads;
        let mut recognizer_pools: HashMap<String, Vec<Arc<Mutex<Option<OnlineRecognizer>>>>> = HashMap::new();

        // Iterate through all configured models and create pools for streaming types
        for (lang_code, model) in &config.asr.models {
            if matches!(model.model_type, ModelType::Transducer | ModelType::Ctc | ModelType::NemoCtc) {
                info!("Initializing recognizer pool for language '{}' ({})", lang_code, model.name);
                let mut pool = Vec::with_capacity(num_recognizers);

                for i in 0..num_recognizers {
                    let recognizer = match Self::try_create_online_recognizer(&config.asr, model) {
                        Ok(rec) => {
                            info!("Created recognizer {} of {} for language '{}'", i + 1, num_recognizers, lang_code);
                            Some(rec)
                        }
                        Err(e) => {
                            warn!("Failed to create recognizer {} for language '{}': {}. This worker will be disabled.", i + 1, lang_code, e);
                            None
                        }
                    };
                    pool.push(Arc::new(Mutex::new(recognizer)));
                }

                recognizer_pools.insert(lang_code.clone(), pool);
            }
        }

        let service = Self {
            config: Arc::new(config.asr.clone()),
            active_sessions: Arc::new(RwLock::new(HashMap::new())),
            recognizer_pools: Arc::new(recognizer_pools),
            _processing_pool: Arc::new(processing_pool),
            vad_service,
        };

        info!("ASR service initialized with {} recognizers and {} processing threads",
               num_recognizers, config.processing.processing_threads);
        Ok(service)
    }

    pub async fn create_session(&self) -> Result<(Uuid, mpsc::UnboundedReceiver<AsrResult>)> {
        self.create_session_with_language(&self.config.default_language).await
    }

    pub async fn create_session_with_language(&self, language: &str) -> Result<(Uuid, mpsc::UnboundedReceiver<AsrResult>)> {
        let session_id = Uuid::new_v4();
        let (result_sender, result_receiver) = mpsc::unbounded_channel();

        // Get model info to determine session mode
        let model = self.config.models.get(language)
            .ok_or_else(|| anyhow::anyhow!("Language '{}' not found", language))?;

        let mode = match model.model_type {
            ModelType::Transducer | ModelType::Ctc | ModelType::NemoCtc => {
                // Online streaming models - create persistent stream
                match self.get_recognizer_for_session(session_id, language) {
                    Some(assigned_recognizer) => {
                        let recognizer_guard = assigned_recognizer.lock().unwrap();
                        match recognizer_guard.as_ref() {
                            Some(recognizer) => {
                                unsafe {
                                    let stream_ptr = sherpa_rs_sys::SherpaOnnxCreateOnlineStream(recognizer.recognizer);
                                    if !stream_ptr.is_null() {
                                        info!("Created online streaming session for: {} ({}) with language '{}'", session_id, model.name, language);
                                        Some(SessionMode::OnlineStreaming {
                                            stream: OnlineStream { stream: stream_ptr as *mut _ }
                                        })
                                    } else {
                                        warn!("Failed to create stream for session: {}", session_id);
                                        None
                                    }
                                }
                            }
                            None => {
                                info!("No recognizer available in pool for language '{}' - session will run without ASR", language);
                                None
                            }
                        }
                    }
                    None => {
                        warn!("No recognizer pool found for language '{}' - session will run without ASR", language);
                        None
                    }
                }
            }
            ModelType::Whisper | ModelType::NemoTransducer => {
                // Offline models - use buffered mode
                // Get pseudo-streaming config (model-specific or global)
                let pseudo_streaming_config = model.pseudo_streaming.clone()
                    .or_else(|| self.config.pseudo_streaming.clone());

                // Determine buffer size based on pseudo-streaming or default
                let buffer_size = if let Some(ref ps_config) = pseudo_streaming_config {
                    if ps_config.enabled {
                        info!("Created offline buffered session with pseudo-streaming for: {} ({}) - chunk every {:.1}s (window {:.1}s)",
                              session_id, model.name, ps_config.chunk_duration_seconds, ps_config.total_buffer_seconds);
                        ps_config.total_buffer_seconds  // Use total window size as initial buffer
                    } else {
                        let size = if model.model_type == ModelType::NemoTransducer { 15.0 } else { 10.0 };
                        info!("Created offline buffered session for: {} ({}) - will process every {}s",
                              session_id, model.name, size);
                        size
                    }
                } else {
                    let size = if model.model_type == ModelType::NemoTransducer { 15.0 } else { 10.0 };
                    info!("Created offline buffered session for: {} ({}) - will process every {}s",
                          session_id, model.name, size);
                    size
                };

                Some(SessionMode::OfflineBuffered {
                    buffer_size_seconds: buffer_size,
                    pseudo_streaming_config,
                })
            }
        };

        let session = AsrSession {
            last_activity: std::time::Instant::now(),
            result_sender,
            accumulated_samples: Vec::new(),
            mode,
            language: language.to_string(),
            model_type: model.model_type.clone(),
            processed_samples: 0,
            last_transcription: None,
            overlap_region_text: None,
            cumulative_text: String::new(),
        };

        // Create VAD session
        if let Err(e) = self.vad_service.create_session(session_id) {
            warn!("Failed to create VAD session for {}: {}", session_id, e);
        }

        self.active_sessions.write().await.insert(session_id, session);

        info!("Created ASR session: {} for language '{}'", session_id, language);
        Ok((session_id, result_receiver))
    }

    pub async fn process_audio(&self, session_id: Uuid, audio_chunk: AudioChunk) -> Result<()> {
        if audio_chunk.sample_rate != self.config.sample_rate {
            warn!("Audio sample rate mismatch: expected {}, got {}",
                  self.config.sample_rate, audio_chunk.sample_rate);
        }

        // Accumulate audio samples before processing
        let mut sessions = self.active_sessions.write().await;
        let session = sessions.get_mut(&session_id)
            .ok_or_else(|| anyhow::anyhow!("Session not found: {}", session_id))?;

        session.last_activity = std::time::Instant::now();
        session.accumulated_samples.extend_from_slice(&audio_chunk.data);

        debug!("Received {} audio samples, total accumulated: {}",
               audio_chunk.data.len(), session.accumulated_samples.len());

        // Handle different session modes
        match &session.mode {
            Some(SessionMode::OnlineStreaming { .. }) => {
                // Online streaming - process immediately
                let vad_result = match self.vad_service.process_audio(session_id, audio_chunk.data.clone()) {
                    Ok(result) => result,
                    Err(e) => {
                        warn!("VAD processing failed for session {}: {}", session_id, e);
                        VadResult {
                            has_speech: true,
                            speech_prob: 1.0,
                            speech_segments: Vec::new(),
                        }
                    }
                };

                if vad_result.has_speech || !self.vad_service.is_enabled() {
                    let samples = audio_chunk.data.clone();
                    let result_sender = session.result_sender.clone();
                    let language = session.language.clone();
                    let assigned_recognizer = match self.get_recognizer_for_session(session_id, &language) {
                        Some(recognizer) => recognizer,
                        None => {
                            warn!("No recognizer available for language '{}' in session {}", language, session_id);
                            return Ok(());
                        }
                    };
                    let active_sessions = self.active_sessions.clone();
                    let processing_pool = self._processing_pool.clone();

                    processing_pool.spawn(move || {
                        if let Err(e) = Self::process_audio_with_persistent_stream_safe(
                            samples,
                            session_id,
                            result_sender,
                            assigned_recognizer,
                            active_sessions
                        ) {
                            error!("Error in Rayon processing for session {}: {}", session_id, e);
                        }
                    });
                }
            }
            Some(SessionMode::OfflineBuffered { buffer_size_seconds, pseudo_streaming_config }) => {
                // Offline buffered - accumulate and process
                let sample_rate = audio_chunk.sample_rate;

                // Check if pseudo-streaming is enabled
                if let Some(ref ps_config) = pseudo_streaming_config {
                    if ps_config.enabled {
                        // Pseudo-streaming mode: process in chunks with overlapping windows
                        // Check if we should process
                        if Self::should_process_chunk(session, sample_rate, ps_config) {
                            debug!("Processing pseudo-streaming chunk for session {}", session_id);

                            // Extract necessary data before dropping borrow
                            let window = Self::extract_processing_window(session, sample_rate, ps_config);
                            let language = session.language.clone();
                            let result_sender = session.result_sender.clone();
                            let is_first_chunk = session.processed_samples == 0;
                            let prev_overlap = session.overlap_region_text.clone();
                            let merge_algorithm = ps_config.merge_algorithm.clone();
                            let overlap_duration = ps_config.left_context_seconds;
                            let total_buffer_duration = ps_config.total_buffer_seconds;

                            // Update processed samples
                            session.processed_samples += (ps_config.chunk_duration_seconds * sample_rate as f32) as usize;

                            // Clone service for async task
                            let asr_service = self.clone();

                            // Drop locks before spawning
                            drop(sessions);

                            // Process in background
                            tokio::spawn(async move {
                                match asr_service.transcribe_offline(window, &language, None).await {
                                    Ok(raw_text) => {
                                        let merged_text = if is_first_chunk {
                                            raw_text.clone()
                                        } else if let Some(prev_overlap_text) = prev_overlap {
                                            Self::merge_transcriptions(
                                                &prev_overlap_text,
                                                &raw_text,
                                                &merge_algorithm,
                                                overlap_duration,
                                                total_buffer_duration,
                                            )
                                        } else {
                                            raw_text.clone()
                                        };

                                        // Extract overlap for next merge
                                        let overlap_text = Self::extract_overlap_text(&raw_text);

                                        // Update session state and accumulate text
                                        let cumulative_result = if let Ok(mut sessions) = asr_service.active_sessions.try_write() {
                                            if let Some(session) = sessions.get_mut(&session_id) {
                                                session.overlap_region_text = Some(overlap_text);
                                                session.last_transcription = Some(raw_text);

                                                // Accumulate text: add merged_text to cumulative (only if non-empty after trimming)
                                                let trimmed_merged = merged_text.trim();
                                                if !trimmed_merged.is_empty() {
                                                    if !session.cumulative_text.is_empty() {
                                                        session.cumulative_text.push(' ');
                                                    }
                                                    session.cumulative_text.push_str(trimmed_merged);
                                                }

                                                session.cumulative_text.clone()
                                            } else {
                                                merged_text.clone()
                                            }
                                        } else {
                                            merged_text.clone()
                                        };

                                        // Send cumulative result (not just the delta)
                                        let result = AsrResult {
                                            session_id,
                                            text: cumulative_result,
                                            is_final: false,
                                            confidence: None,
                                        };
                                        let _ = result_sender.send(result);
                                    }
                                    Err(e) => {
                                        error!("Pseudo-streaming transcription failed for session {}: {}", session_id, e);
                                    }
                                }
                            });

                            return Ok(());
                        }
                        // If not ready to process, just accumulate
                        return Ok(());
                    }
                }

                // Regular buffered mode: process when buffer is full
                let max_samples = (buffer_size_seconds * sample_rate as f32) as usize;

                if session.accumulated_samples.len() >= max_samples {
                    // Buffer is full - process it
                    debug!("Buffer full ({} samples), processing with offline model for session {}",
                           session.accumulated_samples.len(), session_id);

                    let samples = session.accumulated_samples.clone();
                    let language = session.language.clone();
                    let result_sender = session.result_sender.clone();
                    let asr_service = self.clone();

                    // Clear the buffer
                    session.accumulated_samples.clear();
                    session.processed_samples = 0;

                    // Drop the lock before spawning
                    drop(sessions);

                    // Process in background
                    tokio::spawn(async move {
                        match asr_service.transcribe_offline(samples, &language, None).await {
                            Ok(text) => {
                                let result = AsrResult {
                                    session_id,
                                    text,
                                    is_final: false,
                                    confidence: None,
                                };
                                let _ = result_sender.send(result);
                            }
                            Err(e) => {
                                error!("Offline transcription failed for session {}: {}", session_id, e);
                            }
                        }
                    });

                    return Ok(());
                }
            }
            None => {
                info!("No mode available for session {} - ASR disabled", session_id);
            }
        }

        Ok(())
    }

    fn process_audio_with_persistent_stream_safe(
        samples: Vec<f32>,
        session_id: Uuid,
        result_sender: mpsc::UnboundedSender<AsrResult>,
        assigned_recognizer: Arc<Mutex<Option<OnlineRecognizer>>>,
        active_sessions: Arc<RwLock<HashMap<Uuid, AsrSession>>>,
    ) -> Result<()> {
        debug!("process_audio_with_persistent_stream_safe called with {} samples for session {}",
               samples.len(), session_id);

        let recognizer_guard = assigned_recognizer.lock().unwrap();

        let text = match recognizer_guard.as_ref() {
            Some(rec) => {
                // Access the stream from the session
                let sessions = active_sessions.blocking_read();
                match sessions.get(&session_id) {
                    Some(session) => {
                        match &session.mode {
                            Some(SessionMode::OnlineStreaming { stream }) => {
                                unsafe {
                                    let stream_ptr = stream.stream;
                                    if !stream_ptr.is_null() {
                                        debug!("Feeding {} samples to persistent stream", samples.len());
                                        sherpa_rs_sys::SherpaOnnxOnlineStreamAcceptWaveform(
                                            stream_ptr,
                                            16000,
                                            samples.as_ptr(),
                                            samples.len() as i32,
                                        );

                                        // Check if stream is ready before decoding
                                        let is_ready = sherpa_rs_sys::SherpaOnnxIsOnlineStreamReady(rec.recognizer, stream_ptr) != 0;
                                        debug!("Stream ready: {}", is_ready);

                                        if is_ready {
                                            debug!("Decoding persistent stream");
                                            sherpa_rs_sys::SherpaOnnxDecodeOnlineStream(rec.recognizer, stream_ptr);
                                        }

                                        debug!("Getting result from persistent stream");
                                        let result = sherpa_rs_sys::SherpaOnnxGetOnlineStreamResult(rec.recognizer, stream_ptr);
                                        let text = if !result.is_null() {
                                            let text_ptr = (*result).text;
                                            if !text_ptr.is_null() {
                                                let text = std::ffi::CStr::from_ptr(text_ptr)
                                                    .to_string_lossy()
                                                    .to_string();
                                                debug!("Got result text from persistent stream (length: {})", text.len());
                                                text
                                            } else {
                                                debug!("Result text pointer is null");
                                                String::new()
                                            }
                                        } else {
                                            debug!("Result is null");
                                            String::new()
                                        };

                                        if !result.is_null() {
                                            sherpa_rs_sys::SherpaOnnxDestroyOnlineRecognizerResult(result);
                                        }
                                        text
                                    } else {
                                        "Error: Stream pointer is null".to_string()
                                    }
                                }
                            }
                            Some(SessionMode::OfflineBuffered { .. }) => {
                                "Error: Session is in offline buffered mode, not streaming".to_string()
                            }
                            None => {
                                "Error: No mode configured for session".to_string()
                            }
                        }
                    }
                    None => {
                        "Error: Session not found".to_string()
                    }
                }
            }
            None => {
                info!("No ASR recognizer available - transcription disabled");
                format!("Received {} audio samples (ASR disabled)", samples.len())
            }
        };

        // Only send result if we have actual text
        if !text.trim().is_empty() && !text.contains("Error:") {
            let result = AsrResult {
                session_id,
                text,
                is_final: false,
                confidence: None,
            };

            if let Err(e) = result_sender.send(result) {
                warn!("Failed to send ASR result for session {}: {}", session_id, e);
            }
        }

        Ok(())
    }

    pub async fn finalize_session(&self, session_id: Uuid) -> Result<()> {
        let mut sessions = self.active_sessions.write().await;

        if let Some(session) = sessions.get(&session_id) {
            let result_sender = session.result_sender.clone();

            info!("Finalizing session {}", session_id);

            // For offline buffered models, process any remaining samples before finalizing
            if let Some(SessionMode::OfflineBuffered { .. }) = &session.mode {
                let accumulated_samples = session.accumulated_samples.clone();
                debug!("Session {} has {} accumulated samples", session_id, accumulated_samples.len());

                if !accumulated_samples.is_empty() {
                    debug!("Processing {} remaining samples before finalization for session {}",
                           accumulated_samples.len(), session_id);

                    let language = session.language.clone();
                    let asr_service = self.clone();
                    let result_sender_clone = result_sender.clone();

                    // Drop the lock before processing
                    drop(sessions);

                    // Process remaining buffer synchronously
                    match asr_service.transcribe_offline(accumulated_samples, &language, None).await {
                        Ok(text) => {
                            if !text.trim().is_empty() {
                                debug!("Final buffer transcription completed (length: {})", text.trim().len());
                                let result = AsrResult {
                                    session_id,
                                    text,
                                    is_final: false,  // Not final yet, [Session Ended] comes next
                                    confidence: None,
                                };
                                let _ = result_sender_clone.send(result);
                            }
                        }
                        Err(e) => {
                            error!("Failed to process remaining buffer for session {}: {}", session_id, e);
                        }
                    }

                    // Re-acquire lock for final cleanup
                    sessions = self.active_sessions.write().await;
                }
            }

            // Send final result
            let final_result = AsrResult {
                session_id,
                text: "[Session Ended]".to_string(),
                is_final: true,
                confidence: None,
            };

            if let Err(e) = result_sender.send(final_result) {
                warn!("Failed to send final ASR result for session {}: {}", session_id, e);
            }
        }

        sessions.remove(&session_id);

        // Clean up VAD session
        self.vad_service.remove_session(session_id);

        info!("Finalized and removed ASR session: {}", session_id);
        Ok(())
    }

    // Pseudo-streaming helper functions

    fn should_process_chunk(
        session: &AsrSession,
        sample_rate: u32,
        ps_config: &PseudoStreamingConfig,
    ) -> bool {
        let buffer_duration = session.accumulated_samples.len() as f32 / sample_rate as f32;
        let processed_duration = session.processed_samples as f32 / sample_rate as f32;
        let new_audio_duration = buffer_duration - processed_duration;

        // Process when we have chunk_duration_seconds of NEW audio
        // and we have enough total audio for the window
        if new_audio_duration >= ps_config.chunk_duration_seconds
            && buffer_duration >= ps_config.total_buffer_seconds
        {
            return true;
        }

        // Also check if too much time has passed (end of stream scenario)
        false  // For now, only process on chunk_duration threshold
    }

    fn extract_processing_window(
        session: &AsrSession,
        sample_rate: u32,
        ps_config: &PseudoStreamingConfig,
    ) -> Vec<f32> {
        let chunk_samples = (ps_config.chunk_duration_seconds * sample_rate as f32) as usize;
        let total_samples = (ps_config.total_buffer_seconds * sample_rate as f32) as usize;
        let left_context_samples =
            (ps_config.left_context_seconds * sample_rate as f32) as usize;

        // Calculate window boundaries
        let window_start = if session.processed_samples >= left_context_samples {
            session.processed_samples - left_context_samples
        } else {
            0 // First chunk - no left context available
        };

        let window_end =
            (window_start + total_samples).min(session.accumulated_samples.len());

        // Extract window
        session.accumulated_samples[window_start..window_end].to_vec()
    }

    fn merge_transcriptions(
        previous_overlap: &str,
        current_text: &str,
        merge_algorithm: &MergeAlgorithm,
        overlap_duration: f32,
        window_duration: f32,
    ) -> String {
        match merge_algorithm {
            MergeAlgorithm::Simple => {
                Self::merge_simple(previous_overlap, current_text, overlap_duration, window_duration)
            }
            MergeAlgorithm::WordBoundary => Self::merge_word_boundary(
                previous_overlap,
                current_text,
                overlap_duration,
                window_duration,
            ),
            MergeAlgorithm::LCS => {
                Self::merge_lcs(previous_overlap, current_text, overlap_duration, window_duration)
            }
        }
    }

    fn merge_simple(
        _previous_overlap: &str,
        current_text: &str,
        overlap_duration: f32,
        window_duration: f32,
    ) -> String {
        // Simple: skip first N words from current window based on overlap ratio
        // overlap_duration is how much of the current window overlaps with previous
        // window_duration is the total duration of the current window
        let overlap_ratio = overlap_duration / window_duration;
        let words: Vec<&str> = current_text.split_whitespace().collect();
        let skip_words = (words.len() as f32 * overlap_ratio) as usize;

        if skip_words >= words.len() {
            return String::new();
        }

        words[skip_words..].join(" ")
    }

    fn normalize_word(word: &str) -> String {
        // Strip punctuation for comparison
        word.trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase()
    }

    fn merge_word_boundary(
        previous_overlap: &str,
        current_text: &str,
        overlap_duration: f32,
        window_duration: f32,
    ) -> String {
        let prev_words: Vec<&str> = previous_overlap.split_whitespace().collect();
        let curr_words: Vec<&str> = current_text.split_whitespace().collect();

        if prev_words.is_empty() {
            return current_text.to_string();
        }

        // Expected overlap region in current window
        // overlap_duration (e.g. 1.2s) / window_duration (e.g. 4.0s) = 0.3 (30%)
        let overlap_ratio = overlap_duration / window_duration;
        let overlap_word_count = (curr_words.len() as f32 * overlap_ratio) as usize;
        let search_region_end = overlap_word_count.min(curr_words.len());

        if search_region_end == 0 {
            return current_text.to_string();
        }

        // Normalize words for comparison (strip punctuation)
        let prev_normalized: Vec<String> = prev_words.iter().map(|w| Self::normalize_word(w)).collect();
        let curr_normalized: Vec<String> = curr_words.iter().map(|w| Self::normalize_word(w)).collect();

        // Find best match position using sliding window
        let mut best_match_score = 0;
        let mut best_match_pos = 0;
        let mut best_compare_len = 0;

        for start_pos in 0..search_region_end {
            let mut match_score = 0;
            let compare_len = prev_normalized
                .len()
                .min(search_region_end - start_pos);

            for i in 0..compare_len {
                if let (Some(prev_word), Some(curr_word)) = (
                    prev_normalized.get(prev_normalized.len() - compare_len + i),
                    curr_normalized.get(start_pos + i),
                ) {
                    if prev_word == curr_word && !prev_word.is_empty() {
                        match_score += 1;
                    }
                }
            }

            // Require at least 50% match and prefer longer matches
            let match_ratio = if compare_len > 0 { match_score as f32 / compare_len as f32 } else { 0.0 };
            if match_ratio >= 0.5 && (match_score > best_match_score ||
                (match_score == best_match_score && compare_len > best_compare_len)) {
                best_match_score = match_score;
                best_match_pos = start_pos;
                best_compare_len = compare_len;
            }
        }

        // Only skip if we found a good match (at least 2 words or 50% match)
        if best_match_score < 2 {
            // No good match found, return all text
            return current_text.to_string();
        }

        // Skip to after the matched region (use original words with punctuation)
        let skip_words = best_match_pos + best_compare_len;
        if skip_words >= curr_words.len() {
            return String::new();
        }

        curr_words[skip_words..].join(" ")
    }

    fn merge_lcs(
        previous_overlap: &str,
        current_text: &str,
        overlap_duration: f32,
        window_duration: f32,
    ) -> String {
        let prev_words: Vec<&str> = previous_overlap.split_whitespace().collect();
        let curr_words: Vec<&str> = current_text.split_whitespace().collect();

        if prev_words.is_empty() {
            return current_text.to_string();
        }

        // Normalize words for comparison
        let prev_normalized: Vec<String> = prev_words.iter().map(|w| Self::normalize_word(w)).collect();
        let curr_normalized: Vec<String> = curr_words.iter().map(|w| Self::normalize_word(w)).collect();

        // Build LCS table
        let m = prev_normalized.len();
        let n = curr_normalized.len();
        let mut lcs_table = vec![vec![0usize; n + 1]; m + 1];

        for i in 1..=m {
            for j in 1..=n {
                if prev_normalized[i - 1] == curr_normalized[j - 1] && !prev_normalized[i - 1].is_empty() {
                    lcs_table[i][j] = lcs_table[i - 1][j - 1] + 1;
                } else {
                    lcs_table[i][j] = lcs_table[i - 1][j].max(lcs_table[i][j - 1]);
                }
            }
        }

        // Find longest match in overlap region
        let overlap_ratio = overlap_duration / window_duration;
        let overlap_words = (n as f32 * overlap_ratio) as usize;
        let search_end = overlap_words.min(n);

        let mut max_len = 0;
        let mut max_j = 0;

        for j_pos in 0..search_end {
            if lcs_table[m][j_pos] > max_len {
                max_len = lcs_table[m][j_pos];
                max_j = j_pos;
            }
        }

        // Skip past the matched sequence
        if max_j >= curr_words.len() {
            return String::new();
        }

        curr_words[max_j..].join(" ")
    }

    fn extract_overlap_text(text: &str) -> String {
        // Extract the "chunk" portion of the window (middle section)
        // This will overlap with the next window's left context
        // Window structure: [left_context | chunk | right_context]
        // left_context = 1.2s, chunk = 1.6s, total = 4.0s
        // So chunk is at 30%-70% of the window (1.2/4.0 to 2.8/4.0)
        let words: Vec<&str> = text.split_whitespace().collect();
        let chunk_start = (words.len() as f32 * 0.30) as usize;
        let chunk_end = (words.len() as f32 * 0.70) as usize;

        if chunk_start >= words.len() {
            return text.to_string();
        }

        let chunk_end = chunk_end.min(words.len());
        words[chunk_start..chunk_end].join(" ")
    }

    pub fn get_available_languages(&self) -> Vec<String> {
        self.config.get_available_languages()
    }

    pub fn get_default_language(&self) -> &str {
        &self.config.default_language
    }

    pub fn is_language_supported(&self, language: &str) -> bool {
        self.config.models.contains_key(language)
    }

    pub fn get_available_offline_models(&self) -> Vec<String> {
        self.config.models
            .iter()
            .filter(|(_, model)| {
                model.model_type == ModelType::Whisper ||
                model.model_type == ModelType::NemoTransducer
            })
            .map(|(key, _)| key.clone())
            .collect()
    }

    pub async fn transcribe_offline(&self, samples: Vec<f32>, model_name: &str, _language: Option<&str>) -> Result<String> {
        // Get the model configuration
        let model = self.config.models.get(model_name)
            .ok_or_else(|| anyhow::anyhow!("Model '{}' not found", model_name))?;

        // Create offline recognizer based on model type
        let mut offline_recognizer = match model.model_type {
            ModelType::Whisper => {
                Self::try_create_offline_whisper_recognizer(&self.config, model)?
            }
            ModelType::NemoTransducer => {
                Self::try_create_offline_nemo_transducer_recognizer(&self.config, model)?
            }
            _ => {
                return Err(anyhow::anyhow!("Model '{}' is not an offline model", model_name));
            }
        };

        // Process the audio
        let sample_rate = model.sample_rate.unwrap_or(self.config.sample_rate);
        let text = offline_recognizer.process_audio_chunk(&samples, sample_rate)?;

        debug!("Offline transcription completed using model '{}'", model_name);
        Ok(text)
    }

    pub fn get_processing_pool(&self) -> Arc<rayon::ThreadPool> {
        self._processing_pool.clone()
    }

}

impl AsrConfig {
    fn validate_model_path(&self) -> Result<()> {
        // Validate all configured language models
        for (lang, model) in &self.models {
            if !model.model_path.exists() {
                anyhow::bail!("ASR model path for language '{}' does not exist: {:?}", lang, model.model_path);
            }
        }

        // Validate default language exists
        if !self.models.contains_key(&self.default_language) {
            anyhow::bail!("Default language '{}' not found in models configuration", self.default_language);
        }

        Ok(())
    }

    pub fn get_available_languages(&self) -> Vec<String> {
        self.models.keys().cloned().collect()
    }

    pub fn get_model(&self, language: &str) -> Option<&LanguageModel> {
        self.models.get(language)
    }
}

pub fn bytes_to_f32_samples(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2)
        .map(|chunk| {
            let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
            sample as f32 / 32768.0
        })
        .collect()
}
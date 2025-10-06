use crate::config::{Config, AsrConfig, LanguageModel, ModelType};
// use crate::vad::{VadService, VadResult};  // Temporarily disabled due to sherpa-rs update

// Temporary dummy types for VAD (disabled due to sherpa-rs update)
#[derive(Clone)]
struct VadService;
impl VadService {
    fn new<T>(_config: &T) -> Result<Self> {
        Ok(VadService)
    }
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
struct VadResult {
    has_speech: bool,
    speech_prob: f32,
    speech_segments: Vec<(f32, f32)>,
}

use crate::audio_utils::AudioConverter;
use anyhow::{Context, Result};
use sherpa_rs::{sherpa_rs_sys, whisper::{WhisperRecognizer, WhisperConfig}};
use std::sync::Arc;
use std::ffi::{CString, CStr};
use std::mem;
use tokio::sync::{mpsc, RwLock};
use std::sync::Mutex;
use tracing::{error, info, warn};
use uuid::Uuid;
use std::collections::HashMap;

fn cstring_from_str(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new("").unwrap())
}

mod utils {
    use std::ffi::CStr;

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
    recognizer_pool: Arc<Vec<Arc<Mutex<Option<OnlineRecognizer>>>>>,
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

// Wrapper for NeMo Transducer recognizer
pub struct NemoTransducerRecognizer {
    recognizer: *const sherpa_rs_sys::SherpaOnnxOfflineRecognizer,
}

impl OfflineRecognizerTrait for NemoTransducerRecognizer {
    fn transcribe(&mut self, sample_rate: u32, samples: &[f32]) -> Result<String> {
        unsafe {
            let stream = sherpa_rs_sys::SherpaOnnxCreateOfflineStream(self.recognizer);
            sherpa_rs_sys::SherpaOnnxAcceptWaveformOffline(
                stream,
                sample_rate as i32,
                samples.as_ptr(),
                samples.len() as i32,
            );
            sherpa_rs_sys::SherpaOnnxDecodeOfflineStream(self.recognizer, stream);
            let result_ptr = sherpa_rs_sys::SherpaOnnxGetOfflineStreamResult(stream);
            let raw_result = result_ptr.read();

            let text = utils::cstr_to_string(raw_result.text as _);

            // Free
            sherpa_rs_sys::SherpaOnnxDestroyOfflineRecognizerResult(result_ptr);
            sherpa_rs_sys::SherpaOnnxDestroyOfflineStream(stream);
            Ok(text)
        }
    }
}

unsafe impl Send for NemoTransducerRecognizer {}
unsafe impl Sync for NemoTransducerRecognizer {}

impl Drop for NemoTransducerRecognizer {
    fn drop(&mut self) {
        unsafe {
            sherpa_rs_sys::SherpaOnnxDestroyOfflineRecognizer(self.recognizer);
        }
    }
}

// Offline recognizer for batch processing
pub struct OfflineRecognizer {
    recognizer: Box<dyn OfflineRecognizerTrait>,
    audio_converter: AudioConverter,
}

unsafe impl Send for OfflineRecognizer {}
unsafe impl Sync for OfflineRecognizer {}

impl OfflineRecognizer {
    pub fn process_audio_chunk(&mut self, samples: &[f32], sample_rate: u32) -> Result<String> {
        self.recognizer.transcribe(sample_rate, samples)
    }
}

pub struct AsrSession {
    pub last_activity: std::time::Instant,
    pub result_sender: mpsc::UnboundedSender<AsrResult>,
    pub accumulated_samples: Vec<f32>,
    pub stream: Option<OnlineStream>,
    pub language: String,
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
    fn get_recognizer_for_session(&self, session_id: Uuid) -> Arc<Mutex<Option<OnlineRecognizer>>> {
        // Use session_id hash to consistently map sessions to recognizers
        let session_hash = session_id.as_u128() as usize;
        let recognizer_index = session_hash % self.recognizer_pool.len();
        self.recognizer_pool[recognizer_index].clone()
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
        use std::ptr::null;

        let encoder_path = model.encoder_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Encoder path is required for NeMo transducer models"))?;
        let decoder_path = model.decoder_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Decoder path is required for NeMo transducer models"))?;
        let joiner_path = model.joiner_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Joiner path is required for NeMo transducer models"))?;
        let tokens_path = model.tokens_path.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Tokens path is required for NeMo transducer models"))?;

        let sample_rate = model.sample_rate.unwrap_or(config.sample_rate);

        // Create C strings for sherpa-onnx FFI
        let decoder_ptr = cstring_from_str(&decoder_path.to_string_lossy());
        let encoder_ptr = cstring_from_str(&encoder_path.to_string_lossy());
        let joiner_ptr = cstring_from_str(&joiner_path.to_string_lossy());
        let provider_ptr = cstring_from_str(&config.provider);
        let tokens_ptr = cstring_from_str(&tokens_path.to_string_lossy());
        let model_type_ptr = cstring_from_str("nemo_transducer");
        let decoding_method_ptr = cstring_from_str("greedy_search");

        let transducer_config = sherpa_rs_sys::SherpaOnnxOfflineTransducerModelConfig {
            decoder: decoder_ptr.as_ptr(),
            encoder: encoder_ptr.as_ptr(),
            joiner: joiner_ptr.as_ptr(),
        };

        // Offline model config with model_type set for NeMo transducer
        let model_config = sherpa_rs_sys::SherpaOnnxOfflineModelConfig {
            num_threads: config.num_threads as i32,
            debug: 0,
            provider: provider_ptr.as_ptr(),
            transducer: transducer_config,
            tokens: tokens_ptr.as_ptr(),
            model_type: model_type_ptr.as_ptr(),
            // NULLs
            bpe_vocab: null(),
            modeling_unit: null(),
            paraformer: sherpa_rs_sys::SherpaOnnxOfflineParaformerModelConfig { model: null() },
            tdnn: sherpa_rs_sys::SherpaOnnxOfflineTdnnModelConfig { model: null() },
            fire_red_asr: sherpa_rs_sys::SherpaOnnxOfflineFireRedAsrModelConfig {
                encoder: null(),
                decoder: null(),
            },
            telespeech_ctc: null(),
            nemo_ctc: sherpa_rs_sys::SherpaOnnxOfflineNemoEncDecCtcModelConfig { model: null() },
            whisper: sherpa_rs_sys::SherpaOnnxOfflineWhisperModelConfig {
                encoder: null(),
                decoder: null(),
                language: null(),
                task: null(),
                tail_paddings: 0,
            },
            sense_voice: sherpa_rs_sys::SherpaOnnxOfflineSenseVoiceModelConfig {
                language: null(),
                model: null(),
                use_itn: 0,
            },
            moonshine: sherpa_rs_sys::SherpaOnnxOfflineMoonshineModelConfig {
                preprocessor: null(),
                encoder: null(),
                uncached_decoder: null(),
                cached_decoder: null(),
            },
            dolphin: sherpa_rs_sys::SherpaOnnxOfflineDolphinModelConfig {
                model: null(),
            },
        };

        // Recognizer config
        let recognizer_config = sherpa_rs_sys::SherpaOnnxOfflineRecognizerConfig {
            model_config,
            decoding_method: decoding_method_ptr.as_ptr(),
            blank_penalty: 0.0,
            feat_config: sherpa_rs_sys::SherpaOnnxFeatureConfig {
                sample_rate: 16000,
                feature_dim: 80,
            },
            hotwords_file: null(),
            hotwords_score: 0.0,
            lm_config: sherpa_rs_sys::SherpaOnnxOfflineLMConfig {
                model: null(),
                scale: 0.0,
            },
            max_active_paths: 4,
            rule_fars: null(),
            rule_fsts: null(),
            hr: sherpa_rs_sys::SherpaOnnxHomophoneReplacerConfig {
                dict_dir: null(),
                lexicon: null(),
                rule_fsts: null(),
            },
        };

        let recognizer_ptr = unsafe {
            sherpa_rs_sys::SherpaOnnxCreateOfflineRecognizer(&recognizer_config)
        };

        if recognizer_ptr.is_null() {
            anyhow::bail!("Failed to create NeMo transducer recognizer");
        }

        let nemo_recognizer = NemoTransducerRecognizer {
            recognizer: recognizer_ptr,
        };

        let recognizer = Box::new(nemo_recognizer);

        let audio_converter = AudioConverter::new(sample_rate);

        info!("Successfully created NeMo transducer offline recognizer: {}", model.name);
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

        // Create a pool of recognizers (one per processing thread)
        let num_recognizers = config.processing.processing_threads;
        let mut recognizer_pool = Vec::with_capacity(num_recognizers);

        // Create recognizers using the default language model
        let default_model = config.asr.models.get(&config.asr.default_language)
            .ok_or_else(|| anyhow::anyhow!("Default language model '{}' not found", config.asr.default_language))?;

        for i in 0..num_recognizers {
            let recognizer = match Self::try_create_online_recognizer(&config.asr, default_model) {
                Ok(rec) => {
                    info!("Created recognizer {} of {} for language '{}'", i + 1, num_recognizers, config.asr.default_language);
                    Some(rec)
                }
                Err(e) => {
                    warn!("Failed to create recognizer {}: {}. This worker will be disabled.", i + 1, e);
                    None
                }
            };
            recognizer_pool.push(Arc::new(Mutex::new(recognizer)));
        }

        let service = Self {
            config: Arc::new(config.asr.clone()),
            active_sessions: Arc::new(RwLock::new(HashMap::new())),
            recognizer_pool: Arc::new(recognizer_pool),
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

        // Create persistent stream using assigned recognizer from pool
        let assigned_recognizer = self.get_recognizer_for_session(session_id);
        let stream = {
            let recognizer_guard = assigned_recognizer.lock().unwrap();
            match recognizer_guard.as_ref() {
                Some(recognizer) => {
                    unsafe {
                        let stream_ptr = sherpa_rs_sys::SherpaOnnxCreateOnlineStream(recognizer.recognizer);
                        if !stream_ptr.is_null() {
                            info!("Created persistent stream for session: {} using recognizer pool", session_id);
                            Some(OnlineStream { stream: stream_ptr as *mut _ })
                        } else {
                            warn!("Failed to create stream for session: {}", session_id);
                            None
                        }
                    }
                }
                None => {
                    info!("No recognizer available in pool - session will run without ASR");
                    None
                }
            }
        };

        let session = AsrSession {
            last_activity: std::time::Instant::now(),
            result_sender,
            accumulated_samples: Vec::new(),
            stream,
            language: language.to_string(),
        };

        // Create VAD session
        if let Err(e) = self.vad_service.create_session(session_id) {
            warn!("Failed to create VAD session for {}: {}", session_id, e);
        }

        self.active_sessions.write().await.insert(session_id, session);

        info!("Created ASR session: {}", session_id);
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

        info!("Received {} audio samples, total accumulated: {}",
              audio_chunk.data.len(), session.accumulated_samples.len());

        // Check if we have a persistent stream
        match &session.stream {
            Some(_) => {
                // Run VAD on audio first
                let vad_result = match self.vad_service.process_audio(session_id, audio_chunk.data.clone()) {
                    Ok(result) => result,
                    Err(e) => {
                        warn!("VAD processing failed for session {}: {}", session_id, e);
                        // If VAD fails, fall back to processing all audio
                        VadResult {
                            has_speech: true,
                            speech_prob: 1.0,
                            speech_segments: Vec::new(),
                        }
                    }
                };

                // Only process with ASR if VAD detected speech or VAD is disabled
                if vad_result.has_speech || !self.vad_service.is_enabled() {
                    // Process immediately with each chunk using dedicated Rayon thread pool
                    let samples = audio_chunk.data.clone();
                    let result_sender = session.result_sender.clone();
                    let assigned_recognizer = self.get_recognizer_for_session(session_id);
                    let active_sessions = self.active_sessions.clone();
                    let processing_pool = self._processing_pool.clone();

                    info!("VAD detected speech - Processing {} audio samples for session {} using Rayon pool",
                          samples.len(), session_id);

                    // Process audio using dedicated Rayon thread pool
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
                } else {
                    info!("VAD detected silence - Skipping ASR processing for session {}", session_id);
                }
            }
            None => {
                info!("No stream available for session {} - ASR disabled", session_id);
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
        info!("process_audio_with_persistent_stream_safe called with {} samples for session {}",
              samples.len(), session_id);

        let recognizer_guard = assigned_recognizer.lock().unwrap();

        let text = match recognizer_guard.as_ref() {
            Some(rec) => {
                // Access the stream from the session
                let sessions = active_sessions.blocking_read();
                match sessions.get(&session_id) {
                    Some(session) => {
                        match &session.stream {
                            Some(stream) => {
                                unsafe {
                                    let stream_ptr = stream.stream;
                                    if !stream_ptr.is_null() {
                                        info!("Feeding {} samples to persistent stream", samples.len());
                                        sherpa_rs_sys::SherpaOnnxOnlineStreamAcceptWaveform(
                                            stream_ptr,
                                            16000,
                                            samples.as_ptr(),
                                            samples.len() as i32,
                                        );

                                        // Check if stream is ready before decoding
                                        let is_ready = sherpa_rs_sys::SherpaOnnxIsOnlineStreamReady(rec.recognizer, stream_ptr) != 0;
                                        info!("Stream ready: {}", is_ready);

                                        if is_ready {
                                            info!("Decoding persistent stream");
                                            sherpa_rs_sys::SherpaOnnxDecodeOnlineStream(rec.recognizer, stream_ptr);
                                        }

                                        info!("Getting result from persistent stream");
                                        let result = sherpa_rs_sys::SherpaOnnxGetOnlineStreamResult(rec.recognizer, stream_ptr);
                                        let text = if !result.is_null() {
                                            let text_ptr = (*result).text;
                                            if !text_ptr.is_null() {
                                                let text = std::ffi::CStr::from_ptr(text_ptr)
                                                    .to_string_lossy()
                                                    .to_string();
                                                info!("Got result text from persistent stream: '{}'", text);
                                                text
                                            } else {
                                                info!("Result text pointer is null");
                                                String::new()
                                            }
                                        } else {
                                            info!("Result is null");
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
                            None => {
                                "Error: No stream in session".to_string()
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

        info!("Offline transcription completed using model '{}': {} characters", model_name, text.len());
        Ok(text)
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
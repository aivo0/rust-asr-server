use crate::config::{Config, AsrConfig, LanguageModel, ModelType, PseudoStreamingConfig, MergeAlgorithm};
use crate::online_punctuation::{OnlinePunctuation, OnlinePunctuationConfig};
use crate::parakeet_backend::{ParakeetPool, ParakeetRecognizer};

// VAD implementation using sherpa_rs_sys directly
pub struct SileroVad {
    vad: *const sherpa_rs_sys::SherpaOnnxVoiceActivityDetector,
}

unsafe impl Send for SileroVad {}
unsafe impl Sync for SileroVad {}

impl SileroVad {
    pub fn new(model_path: &str, sample_rate: i32, threshold: f32, min_silence_duration: f32, min_speech_duration: f32, buffer_size_seconds: f32) -> Result<Self> {
        let model_cstr = cstring_from_str(model_path);
        let provider_cstr = cstring_from_str("cpu");

        let silero_config = sherpa_rs_sys::SherpaOnnxSileroVadModelConfig {
            model: model_cstr.as_ptr(),
            threshold,
            min_silence_duration,
            min_speech_duration,
            window_size: 512,
            max_speech_duration: 30.0,  // Max 30 seconds per segment
        };

        let vad_config = unsafe {
            sherpa_rs_sys::SherpaOnnxVadModelConfig {
                debug: 0,
                provider: provider_cstr.as_ptr(),
                num_threads: 1,
                sample_rate,
                silero_vad: silero_config,
                ten_vad: mem::zeroed(),
            }
        };

        let vad = unsafe {
            sherpa_rs_sys::SherpaOnnxCreateVoiceActivityDetector(&vad_config, buffer_size_seconds)
        };

        if vad.is_null() {
            anyhow::bail!("Failed to create VAD");
        }

        Ok(Self { vad })
    }

    pub fn accept_waveform(&mut self, samples: &[f32]) {
        unsafe {
            sherpa_rs_sys::SherpaOnnxVoiceActivityDetectorAcceptWaveform(
                self.vad,
                samples.as_ptr(),
                samples.len() as i32,
            );
        }
    }

    pub fn is_speech_detected(&self) -> bool {
        unsafe { sherpa_rs_sys::SherpaOnnxVoiceActivityDetectorDetected(self.vad) == 1 }
    }

    pub fn is_empty(&self) -> bool {
        unsafe { sherpa_rs_sys::SherpaOnnxVoiceActivityDetectorEmpty(self.vad) == 1 }
    }

    pub fn pop_segment(&mut self) -> Option<Vec<f32>> {
        if self.is_empty() {
            return None;
        }

        unsafe {
            let segment_ptr = sherpa_rs_sys::SherpaOnnxVoiceActivityDetectorFront(self.vad);
            if segment_ptr.is_null() {
                return None;
            }

            let raw_segment = segment_ptr.read();
            let samples: &[f32] = std::slice::from_raw_parts(raw_segment.samples, raw_segment.n as usize);
            let result = samples.to_vec();

            sherpa_rs_sys::SherpaOnnxDestroySpeechSegment(segment_ptr);
            sherpa_rs_sys::SherpaOnnxVoiceActivityDetectorPop(self.vad);

            Some(result)
        }
    }

    pub fn flush(&mut self) {
        unsafe {
            sherpa_rs_sys::SherpaOnnxVoiceActivityDetectorFlush(self.vad);
        }
    }

    pub fn clear(&mut self) {
        unsafe {
            sherpa_rs_sys::SherpaOnnxVoiceActivityDetectorClear(self.vad);
        }
    }
}

impl Drop for SileroVad {
    fn drop(&mut self) {
        unsafe {
            if !self.vad.is_null() {
                sherpa_rs_sys::SherpaOnnxDestroyVoiceActivityDetector(self.vad);
            }
        }
    }
}

// VadService wrapper for session-based VAD
#[derive(Clone)]
struct VadService {
    enabled: bool,
    model_path: String,
    threshold: f32,
    min_silence_duration: f32,
    min_speech_duration: f32,
}

impl VadService {
    fn new(config: &crate::config::VadConfig) -> Result<Self> {
        if !config.enabled {
            info!("VAD is disabled in configuration");
            return Ok(Self {
                enabled: false,
                model_path: String::new(),
                threshold: 0.5,
                min_silence_duration: 0.3,
                min_speech_duration: 0.2,
            });
        }

        let model_path = config.model_path.to_string_lossy().to_string();
        if !std::path::Path::new(&model_path).exists() {
            anyhow::bail!("VAD model not found: {}", model_path);
        }

        info!("VAD service initialized with model: {}", model_path);

        Ok(Self {
            enabled: true,
            model_path,
            threshold: config.threshold,
            min_silence_duration: config.min_silence_duration,
            min_speech_duration: config.min_speech_duration,
        })
    }

    fn create_vad_instance(&self) -> Result<SileroVad> {
        SileroVad::new(
            &self.model_path,
            16000,  // sample rate
            self.threshold,
            self.min_silence_duration,
            self.min_speech_duration,
            60.0,   // buffer size in seconds
        )
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn remove_session(&self, _session_id: Uuid) {
        // VAD cleanup handled by AsrSession drop
    }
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
    parakeet_pools: Arc<HashMap<String, Arc<ParakeetPool>>>,
    _processing_pool: Arc<rayon::ThreadPool>,
    vad_service: VadService,
    punctuation: Option<Arc<Mutex<OnlinePunctuation>>>,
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

/// Tracks stability of individual words in CTC output to avoid emitting corrupted mid-word tokens
#[derive(Debug, Clone)]
pub struct WordStabilityTracker {
    /// Word entries ordered by position in transcription
    words: Vec<WordStabilityEntry>,
    /// Number of words that have been emitted to client
    emitted_count: usize,
    /// Number of consecutive chunks a word must be stable before emission
    required_stable_chunks: usize,
    /// Current chunk number (increments each audio chunk)
    current_chunk: usize,
}

#[derive(Debug, Clone)]
pub struct WordStabilityEntry {
    /// Current word content
    content: String,
    /// Number of consecutive chunks with same content
    stable_chunk_count: usize,
}

impl WordStabilityTracker {
    pub fn new(required_stable_chunks: usize) -> Self {
        Self {
            words: Vec::new(),
            emitted_count: 0,
            required_stable_chunks,
            current_chunk: 0,
        }
    }

    /// Called each time CTC model returns cumulative text
    /// Returns: (text_to_emit, junction_punct)
    pub fn update(&mut self, punctuated_full_text: &str) -> (String, String) {
        self.current_chunk += 1;

        let new_words: Vec<&str> = punctuated_full_text.split_whitespace().collect();

        // Phase 1: Check for junction punctuation on last emitted word
        let junction_punct = self.detect_junction_punct(&new_words);

        // Phase 2: Update word stability entries
        self.update_word_entries(&new_words);

        // Phase 3: Find and emit stable words
        let text_to_emit = self.emit_stable_words();

        debug!(
            "WordStability: chunk={}, total_words={}, emitted={}, buffered={}, emitting='{}'",
            self.current_chunk,
            self.words.len(),
            self.emitted_count,
            self.buffered_word_count(),
            text_to_emit
        );

        (text_to_emit, junction_punct)
    }

    fn update_word_entries(&mut self, new_words: &[&str]) {
        for (pos, word) in new_words.iter().enumerate() {
            if pos < self.words.len() {
                let entry = &mut self.words[pos];

                if entry.content == *word {
                    // Word unchanged - increment stability
                    entry.stable_chunk_count += 1;
                } else {
                    // Word changed - reset stability counter
                    debug!(
                        "WordStability: word[{}] changed '{}' -> '{}', resetting stability",
                        pos, entry.content, word
                    );
                    entry.content = word.to_string();
                    entry.stable_chunk_count = 1;
                }
            } else {
                // New word position - create entry
                self.words.push(WordStabilityEntry {
                    content: word.to_string(),
                    stable_chunk_count: 1,
                });
            }
        }

        // Handle word removal (truncation) - rare but possible
        // Only truncate un-emitted words to preserve history
        if new_words.len() < self.words.len() {
            let safe_len = self.emitted_count.max(new_words.len());
            self.words.truncate(safe_len);
        }
    }

    fn emit_stable_words(&mut self) -> String {
        let mut words_to_emit = Vec::new();

        // Start from first un-emitted word
        for pos in self.emitted_count..self.words.len() {
            let entry = &self.words[pos];

            // Check if this word is stable enough
            if entry.stable_chunk_count >= self.required_stable_chunks {
                words_to_emit.push(entry.content.clone());
            } else {
                // Stop at first unstable word - preserve ordering
                break;
            }
        }

        // Update emitted count
        self.emitted_count += words_to_emit.len();

        words_to_emit.join(" ")
    }

    fn detect_junction_punct(&self, new_words: &[&str]) -> String {
        // Check if last emitted word gained terminal punctuation
        if self.emitted_count == 0 || new_words.len() < self.emitted_count {
            return String::new();
        }

        let last_emitted_pos = self.emitted_count - 1;
        let last_emitted_content = &self.words[last_emitted_pos].content;

        if let Some(current_word) = new_words.get(last_emitted_pos) {
            if current_word.starts_with(last_emitted_content.as_str()) {
                let suffix = &current_word[last_emitted_content.len()..];
                if suffix == "." || suffix == "?" || suffix == "!" {
                    debug!("WordStability: junction punct detected: '{}'", suffix);
                    return suffix.to_string();
                }
            }
        }

        String::new()
    }

    /// Force emit all remaining words (for timeout or session end)
    pub fn flush_all(&mut self) -> String {
        let mut words_to_emit = Vec::new();

        for pos in self.emitted_count..self.words.len() {
            words_to_emit.push(self.words[pos].content.clone());
        }
        self.emitted_count = self.words.len();

        words_to_emit.join(" ")
    }

    /// Get count of words waiting in buffer (not yet stable enough)
    pub fn buffered_word_count(&self) -> usize {
        self.words.len().saturating_sub(self.emitted_count)
    }

    /// Get the total emitted word count
    pub fn emitted_word_count(&self) -> usize {
        self.emitted_count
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
    ParakeetStreaming {
        recognizer: Arc<ParakeetRecognizer>,
        chunk_size: usize,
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
    pub is_processing: bool,  // Lock to prevent concurrent chunk processing
    pub last_chunk_time: std::time::Instant,  // Time when last chunk was processed
    // Stable history state (for models that shouldn't revise words)
    pub stable_history_enabled: bool,
    pub last_stable_text: String,
    // Delta tracking for CTC models (emit only new words)
    pub last_emitted_word_count: usize,
    pub last_punctuated_text: String,  // Store full punctuated text for buffer flush at finalization
    pub last_ctc_result_time: Option<std::time::Instant>,  // Track when last CTC result was emitted for timeout flush
    pub cumulative_emitted_text: String,  // Track all text emitted to client for punctuation context
    pub last_raw_text: String,  // Store last full raw ASR text for timeout/finalization punctuation
    // Per-model punctuation flag
    pub punctuation_enabled: bool,
    // Word stability tracking for CTC models
    pub word_stability: Option<WordStabilityTracker>,
    // VAD instance for speech boundary detection
    pub vad: Option<SileroVad>,
    pub vad_buffer: Vec<f32>,  // Buffer for VAD-grouped audio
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

        // Enable endpoint detection if stable_history is configured
        let enable_endpoint = if model.stable_history.unwrap_or(false) { 1 } else { 0 };
        if enable_endpoint == 1 {
            info!("Enabling endpoint detection for model '{}' (stable_history mode)", model.name);
        }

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
                        enable_endpoint,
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
                        enable_endpoint,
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
                        enable_endpoint,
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
            ModelType::ParakeetEOU => {
                anyhow::bail!("Parakeet EOU models use custom streaming and are not supported in online mode")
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
        let mut parakeet_pools: HashMap<String, Arc<ParakeetPool>> = HashMap::new();

        // Iterate through all configured models and create pools for streaming types
        for (lang_code, model) in &config.asr.models {
            match model.model_type {
                ModelType::Transducer | ModelType::Ctc | ModelType::NemoCtc => {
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
                ModelType::ParakeetEOU => {
                    info!("Initializing Parakeet EOU pool for language '{}' ({})", lang_code, model.name);
                    // Use 2 recognizers for Parakeet to balance load
                    let parakeet_pool_size = 2;
                    match ParakeetPool::new(&model.model_path, parakeet_pool_size) {
                        Ok(pool) => {
                            info!("Created Parakeet pool with {} recognizers for language '{}'", parakeet_pool_size, lang_code);
                            parakeet_pools.insert(lang_code.clone(), Arc::new(pool));
                        }
                        Err(e) => {
                            error!("Failed to create Parakeet pool for language '{}': {}", lang_code, e);
                        }
                    }
                }
                _ => {}
            }
        }

        // Initialize punctuation model if configured (English CNN-BiLSTM model)
        let punctuation = if let Some(ref punct_config) = config.asr.punctuation {
            if punct_config.enabled {
                info!("Initializing English punctuation model from {:?}", punct_config.model_path);
                let online_punct_config = OnlinePunctuationConfig {
                    model_path: punct_config.model_path.to_string_lossy().to_string(),
                    bpe_vocab_path: punct_config.bpe_vocab_path.to_string_lossy().to_string(),
                    num_threads: punct_config.num_threads.map(|n| n as i32).unwrap_or(2),
                    provider: config.asr.provider.clone(),
                };
                match OnlinePunctuation::new(online_punct_config) {
                    Ok(punct) => {
                        info!("English punctuation model initialized successfully");
                        Some(Arc::new(Mutex::new(punct)))
                    }
                    Err(e) => {
                        error!("Failed to initialize punctuation model: {}. Punctuation will be disabled.", e);
                        None
                    }
                }
            } else {
                info!("Punctuation disabled in config");
                None
            }
        } else {
            debug!("No punctuation config found");
            None
        };

        let service = Self {
            config: Arc::new(config.asr.clone()),
            active_sessions: Arc::new(RwLock::new(HashMap::new())),
            recognizer_pools: Arc::new(recognizer_pools),
            parakeet_pools: Arc::new(parakeet_pools),
            _processing_pool: Arc::new(processing_pool),
            vad_service,
            punctuation,
        };

        info!("ASR service initialized with {} recognizers and {} processing threads",
               num_recognizers, config.processing.processing_threads);
        Ok(service)
    }

    /// Apply punctuation to text if punctuation model is available
    pub fn add_punctuation(&self, text: &str) -> String {
        if text.trim().is_empty() {
            return text.to_string();
        }

        if let Some(ref punct) = self.punctuation {
            if let Ok(punct_guard) = punct.lock() {
                let punctuated = punct_guard.add_punctuation(text);
                debug!("Punctuated: '{}' -> '{}'", text, punctuated);
                return punctuated;
            }
        }
        text.to_string()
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
            ModelType::ParakeetEOU => {
                // Parakeet EOU streaming model
                match self.parakeet_pools.get(language) {
                    Some(pool) => {
                        let recognizer = pool.get_recognizer();
                        let chunk_size = recognizer.chunk_size();
                        info!("Created Parakeet streaming session for: {} ({}) with language '{}'", session_id, model.name, language);
                        Some(SessionMode::ParakeetStreaming {
                            recognizer,
                            chunk_size,
                        })
                    }
                    None => {
                        warn!("No Parakeet pool found for language '{}' - session will run without ASR", language);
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

        // Check if stable history is enabled for this model
        let stable_history_enabled = model.stable_history.unwrap_or(false);
        if stable_history_enabled {
            info!("Session {} using stable history mode (no word revisions)", session_id);
        }

        // Check if punctuation is enabled for this model (default false)
        let punctuation_enabled = model.punctuation.unwrap_or(false);
        if punctuation_enabled {
            info!("Session {} has punctuation post-processing enabled", session_id);
        }

        // Create word stability tracker for CTC models (tracks word content changes across chunks)
        // Stability tracking ensures we only emit words that have appeared consistently
        // in consecutive decoder outputs (prevents emitting corrupted mid-word tokens)
        let word_stability = if matches!(model.model_type, ModelType::NemoCtc | ModelType::Ctc) {
            if language.contains("80ms") {
                // 80ms model: outputs every ~200ms, require 10 stable outputs (~2s)
                info!("Session {} using word stability tracking (10 chunks) for 80ms model", session_id);
                Some(WordStabilityTracker::new(10))
            } else {
                // 1040ms model: outputs every ~1s, require 2 stable outputs (~2s)
                info!("Session {} using word stability tracking (2 chunks) for 1040ms model", session_id);
                Some(WordStabilityTracker::new(2))
            }
        } else {
            None
        };

        // Create VAD instance if enabled (for speech boundary detection)
        let vad = if self.vad_service.is_enabled() {
            match self.vad_service.create_vad_instance() {
                Ok(vad_instance) => {
                    info!("Session {} using VAD for speech boundary detection", session_id);
                    Some(vad_instance)
                }
                Err(e) => {
                    warn!("Session {} failed to create VAD instance: {}", session_id, e);
                    None
                }
            }
        } else {
            None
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
            is_processing: false,  // Initially not processing
            last_chunk_time: std::time::Instant::now(),  // Initialize to now
            stable_history_enabled,
            last_stable_text: String::new(),
            last_emitted_word_count: 0,
            last_punctuated_text: String::new(),
            last_ctc_result_time: None,
            cumulative_emitted_text: String::new(),
            last_raw_text: String::new(),
            punctuation_enabled,
            word_stability,
            vad,
            vad_buffer: Vec::new(),
        };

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
            Some(SessionMode::ParakeetStreaming { recognizer, chunk_size }) => {
                // Parakeet streaming - process in fixed-size chunks
                let chunk_size = *chunk_size;
                let recognizer = recognizer.clone();
                let result_sender = session.result_sender.clone();
                let punctuation = self.punctuation.clone();
                let punctuation_enabled = session.punctuation_enabled;

                // Process all complete chunks
                while session.accumulated_samples.len() >= chunk_size {
                    let chunk: Vec<f32> = session.accumulated_samples.drain(0..chunk_size).collect();

                    let recognizer_clone = recognizer.clone();
                    let result_sender_clone = result_sender.clone();
                    let punct_clone = punctuation.clone();

                    tokio::spawn(async move {
                        match recognizer_clone.transcribe_chunk(&chunk, false) {
                            Ok(text) => {
                                if !text.trim().is_empty() {
                                    // Apply punctuation if enabled for this model
                                    let punctuated_text = if punctuation_enabled {
                                        if let Some(ref punct) = punct_clone {
                                            if let Ok(mut punct_guard) = punct.lock() {
                                                punct_guard.add_punctuation(&text)
                                            } else {
                                                text
                                            }
                                        } else {
                                            text
                                        }
                                    } else {
                                        text
                                    };

                                    let result = AsrResult {
                                        session_id,
                                        text: punctuated_text,
                                        is_final: false,
                                        confidence: None,
                                    };
                                    let _ = result_sender_clone.send(result);
                                }
                            }
                            Err(e) => {
                                error!("Parakeet transcription failed for session {}: {}", session_id, e);
                            }
                        }
                    });
                }
            }
            Some(SessionMode::OnlineStreaming { .. }) => {
                // Online streaming with optional VAD for speech boundary grouping

                // If VAD is enabled, use it to group audio at speech boundaries
                let segments_to_process: Vec<Vec<f32>> = if let Some(ref mut vad) = session.vad {
                    // Feed audio to VAD
                    vad.accept_waveform(&audio_chunk.data);

                    // Also accumulate in vad_buffer for continuous processing
                    session.vad_buffer.extend_from_slice(&audio_chunk.data);

                    // Collect any complete speech segments (those that ended with silence)
                    let mut segments = Vec::new();
                    while let Some(segment) = vad.pop_segment() {
                        let duration_secs = segment.len() as f32 / 16000.0;
                        info!("VAD detected speech segment: {:.2}s ({} samples)", duration_secs, segment.len());
                        segments.push(segment);
                    }

                    // If we have complete segments, clear the vad_buffer (it's been processed)
                    if !segments.is_empty() {
                        session.vad_buffer.clear();
                    }

                    segments
                } else {
                    // No VAD - process audio directly
                    vec![audio_chunk.data.clone()]
                };

                // Process each segment
                for samples in segments_to_process {
                    if samples.is_empty() {
                        continue;
                    }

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
                    let punctuation = self.punctuation.clone();

                    processing_pool.spawn(move || {
                        if let Err(e) = Self::process_audio_with_persistent_stream_safe(
                            samples,
                            session_id,
                            result_sender,
                            assigned_recognizer,
                            active_sessions,
                            punctuation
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

                        // Check processing lock - prevent concurrent chunk processing
                        if session.is_processing {
                            debug!("Skipping chunk processing for session {} - previous chunk still processing", session_id);
                            return Ok(()); // Skip this chunk, buffer will continue to grow
                        }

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
                            // Calculate ACTUAL overlap between consecutive windows
                            // Window N: [pos_N - context, pos_N - context + buffer]
                            // Window N+1: [pos_N+1 - context, pos_N+1 - context + buffer]
                            // Overlap = buffer - chunk_duration
                            let overlap_duration = ps_config.total_buffer_seconds - ps_config.chunk_duration_seconds;
                            let total_buffer_duration = ps_config.total_buffer_seconds;

                            // Update processed samples
                            session.processed_samples += (ps_config.chunk_duration_seconds * sample_rate as f32) as usize;

                            // Set processing lock to prevent concurrent chunks
                            session.is_processing = true;
                            session.last_chunk_time = std::time::Instant::now();  // Update timestamp
                            debug!("Set processing lock for session {}", session_id);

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

                                        // Extract overlap for next merge FROM RAW TEXT (before merging)
                                        // This ensures we're comparing raw-to-raw, not merged-to-raw
                                        // The raw text represents the model's output for the last 4.0s window
                                        // Only update overlap if we got actual content (non-empty)
                                        let overlap_text = if !raw_text.trim().is_empty() {
                                            Self::extract_overlap_text(&raw_text)
                                        } else {
                                            // If current chunk is empty, keep previous overlap unchanged
                                            String::new()
                                        };

                                        // Update session state and accumulate text
                                        let cumulative_result = if let Ok(mut sessions) = asr_service.active_sessions.try_write() {
                                            if let Some(session) = sessions.get_mut(&session_id) {
                                                // Only update overlap if we got non-empty content
                                                if !raw_text.trim().is_empty() {
                                                    session.overlap_region_text = Some(overlap_text);
                                                }
                                                session.last_transcription = Some(raw_text);

                                                // Accumulate text: add merged_text to cumulative (only if non-empty after trimming)
                                                let trimmed_merged = merged_text.trim();
                                                if !trimmed_merged.is_empty() {
                                                    if !session.cumulative_text.is_empty() {
                                                        session.cumulative_text.push(' ');
                                                    }
                                                    session.cumulative_text.push_str(trimmed_merged);
                                                }

                                                // Release processing lock - allow next chunk to be processed
                                                session.is_processing = false;
                                                debug!("Released processing lock for session {}", session_id);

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
                                        // Release processing lock even on error
                                        if let Ok(mut sessions) = asr_service.active_sessions.try_write() {
                                            if let Some(session) = sessions.get_mut(&session_id) {
                                                session.is_processing = false;
                                                debug!("Released processing lock for session {} after error", session_id);
                                            }
                                        }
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
        punctuation: Option<Arc<Mutex<OnlinePunctuation>>>,
    ) -> Result<()> {
        debug!("process_audio_with_persistent_stream_safe called with {} samples for session {}",
               samples.len(), session_id);

        let recognizer_guard = assigned_recognizer.lock().unwrap();

        // Struct to hold processing results before we release the read lock
        struct ProcessingResult {
            text: String,
            is_endpoint: bool,
            stable_history_enabled: bool,
            last_stable_text: String,
            stream_ptr: *mut sherpa_rs_sys::SherpaOnnxOnlineStream,
            recognizer_ptr: *const sherpa_rs_sys::SherpaOnnxOnlineRecognizer,
            model_type: ModelType,
            last_emitted_word_count: usize,
            punctuation_enabled: bool,
            cumulative_emitted_text: String,  // Previous text emitted for punctuation context
        }

        let processing_result = match recognizer_guard.as_ref() {
            Some(rec) => {
                // Access the stream from the session
                let sessions = active_sessions.blocking_read();
                match sessions.get(&session_id) {
                    Some(session) => {
                        let stable_history_enabled = session.stable_history_enabled;
                        let last_stable_text = session.last_stable_text.clone();
                        let model_type = session.model_type.clone();
                        let last_emitted_word_count = session.last_emitted_word_count;
                        let punctuation_enabled = session.punctuation_enabled;
                        let cumulative_emitted_text = session.cumulative_emitted_text.clone();

                        match &session.mode {
                            Some(SessionMode::ParakeetStreaming { .. }) => {
                                // Parakeet streaming is handled in process_audio, not here
                                ProcessingResult {
                                    text: String::new(),
                                    is_endpoint: false,
                                    stable_history_enabled: false,
                                    last_stable_text: String::new(),
                                    stream_ptr: std::ptr::null_mut(),
                                    recognizer_ptr: std::ptr::null(),
                                    model_type: model_type.clone(),
                                    last_emitted_word_count: 0,
                                    punctuation_enabled: false,
                                    cumulative_emitted_text: String::new(),
                                }
                            }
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

                                        // Check endpoint detection (for stable history mode)
                                        let is_endpoint = sherpa_rs_sys::SherpaOnnxOnlineStreamIsEndpoint(rec.recognizer, stream_ptr) != 0;
                                        if is_endpoint {
                                            debug!("Endpoint detected for session {}", session_id);
                                        }

                                        debug!("Getting result from persistent stream");
                                        let result = sherpa_rs_sys::SherpaOnnxGetOnlineStreamResult(rec.recognizer, stream_ptr);
                                        let text = if !result.is_null() {
                                            let text_ptr = (*result).text;
                                            if !text_ptr.is_null() {
                                                let text = std::ffi::CStr::from_ptr(text_ptr)
                                                    .to_string_lossy()
                                                    .to_string();
                                                debug!("CTC raw output: '{}'", text);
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

                                        ProcessingResult {
                                            text,
                                            is_endpoint,
                                            stable_history_enabled,
                                            last_stable_text,
                                            stream_ptr,
                                            recognizer_ptr: rec.recognizer,
                                            model_type,
                                            last_emitted_word_count,
                                            punctuation_enabled,
                                            cumulative_emitted_text,
                                        }
                                    } else {
                                        ProcessingResult {
                                            text: "Error: Stream pointer is null".to_string(),
                                            is_endpoint: false,
                                            stable_history_enabled: false,
                                            last_stable_text: String::new(),
                                            stream_ptr: std::ptr::null_mut(),
                                            recognizer_ptr: std::ptr::null(),
                                            model_type: model_type.clone(),
                                            last_emitted_word_count: 0,
                                            punctuation_enabled: false,
                                            cumulative_emitted_text: String::new(),
                                        }
                                    }
                                }
                            }
                            Some(SessionMode::OfflineBuffered { .. }) => {
                                ProcessingResult {
                                    text: "Error: Session is in offline buffered mode, not streaming".to_string(),
                                    is_endpoint: false,
                                    stable_history_enabled: false,
                                    last_stable_text: String::new(),
                                    stream_ptr: std::ptr::null_mut(),
                                    recognizer_ptr: std::ptr::null(),
                                    model_type: model_type.clone(),
                                    last_emitted_word_count: 0,
                                    punctuation_enabled: false,
                                    cumulative_emitted_text: String::new(),
                                }
                            }
                            None => {
                                ProcessingResult {
                                    text: "Error: No mode configured for session".to_string(),
                                    is_endpoint: false,
                                    stable_history_enabled: false,
                                    last_stable_text: String::new(),
                                    stream_ptr: std::ptr::null_mut(),
                                    recognizer_ptr: std::ptr::null(),
                                    model_type: model_type.clone(),
                                    last_emitted_word_count: 0,
                                    punctuation_enabled: false,
                                    cumulative_emitted_text: String::new(),
                                }
                            }
                        }
                    }
                    None => {
                        ProcessingResult {
                            text: "Error: Session not found".to_string(),
                            is_endpoint: false,
                            stable_history_enabled: false,
                            last_stable_text: String::new(),
                            stream_ptr: std::ptr::null_mut(),
                            recognizer_ptr: std::ptr::null(),
                            model_type: ModelType::Transducer,
                            last_emitted_word_count: 0,
                            punctuation_enabled: false,
                            cumulative_emitted_text: String::new(),
                        }
                    }
                }
            }
            None => {
                info!("No ASR recognizer available - transcription disabled");
                ProcessingResult {
                    text: format!("Received {} audio samples (ASR disabled)", samples.len()),
                    is_endpoint: false,
                    stable_history_enabled: false,
                    last_stable_text: String::new(),
                    stream_ptr: std::ptr::null_mut(),
                    recognizer_ptr: std::ptr::null(),
                    model_type: ModelType::Transducer,
                    last_emitted_word_count: 0,
                    punctuation_enabled: false,
                    cumulative_emitted_text: String::new(),
                }
            }
        };

        let text = processing_result.text;

        // Handle stable history mode
        if processing_result.stable_history_enabled {
            // In stable history mode, only emit when endpoint is detected
            if !processing_result.is_endpoint {
                debug!("Stable history mode: waiting for endpoint, current text: '{}'", text.trim());
                return Ok(());
            }

            // Endpoint detected - emit stable text
            debug!("Stable history mode: endpoint detected, emitting stable text");

            // Calculate delta: new text that wasn't in last_stable_text
            let delta_text = Self::calculate_stable_delta(&processing_result.last_stable_text, &text);

            if !delta_text.trim().is_empty() {
                // Apply punctuation if enabled for this model
                let punctuated_text = if processing_result.punctuation_enabled {
                    if let Some(ref punct) = punctuation {
                        if let Ok(mut punct_guard) = punct.lock() {
                            let result = punct_guard.add_punctuation(&delta_text);
                            debug!("Punctuated stable text: '{}' -> '{}'", delta_text, result);
                            result
                        } else {
                            delta_text.clone()
                        }
                    } else {
                        delta_text.clone()
                    }
                } else {
                    delta_text.clone()
                };

                // Update last_stable_text in session
                if let Ok(mut sessions) = active_sessions.try_write() {
                    if let Some(session) = sessions.get_mut(&session_id) {
                        // Accumulate stable text
                        if !session.last_stable_text.is_empty() {
                            session.last_stable_text.push(' ');
                        }
                        session.last_stable_text.push_str(punctuated_text.trim());
                        debug!("Updated last_stable_text to: '{}'", session.last_stable_text);
                    }
                }

                let result = AsrResult {
                    session_id,
                    text: punctuated_text,
                    is_final: false,  // Use is_final for actual session end
                    confidence: None,
                };

                if let Err(e) = result_sender.send(result) {
                    warn!("Failed to send ASR result for session {}: {}", session_id, e);
                }
            }

            // Reset stream for next utterance
            if !processing_result.stream_ptr.is_null() && !processing_result.recognizer_ptr.is_null() {
                unsafe {
                    debug!("Resetting stream after endpoint for session {}", session_id);
                    sherpa_rs_sys::SherpaOnnxOnlineStreamReset(
                        processing_result.recognizer_ptr,
                        processing_result.stream_ptr,
                    );
                }
            }

            return Ok(());
        }

        // Regular mode (non-stable history) - emit immediately
        if !text.trim().is_empty() && !text.contains("Error:") {
            // For CTC models, emit only delta (new words since last emission)
            // CTC output is stable, so we can track what we've already sent
            let is_ctc_model = matches!(processing_result.model_type, ModelType::NemoCtc | ModelType::Ctc);

            let (text_to_emit, _new_word_count, _punctuated_full_for_storage) = if is_ctc_model {
                // For CTC: text is the FULL cumulative RAW ASR output
                // Track stability on RAW text, apply punctuation only when emitting
                let raw_text = &text;  // Full RAW ASR output (no punctuation)

                let mut emit_result = (String::new(), 0usize, String::new());

                if let Ok(mut sessions) = active_sessions.try_write() {
                    if let Some(session) = sessions.get_mut(&session_id) {
                        // Store the raw text for timeout/finalization punctuation
                        session.last_raw_text = raw_text.clone();

                        if let Some(ref mut tracker) = session.word_stability {
                            // 80ms model: Track stability on RAW text (not punctuated!)
                            // This prevents punctuation changes from resetting stability
                            let (stable_raw_text, _junction_punct) = tracker.update(raw_text);

                            let new_word_count = tracker.emitted_word_count();
                            let prev_word_count = session.last_emitted_word_count;

                            // Only process if we have new stable words
                            if new_word_count > prev_word_count {
                                // Build cumulative raw text up to stable point
                                let raw_words: Vec<&str> = raw_text.split_whitespace().collect();
                                let cumulative_raw: String = raw_words[..new_word_count].join(" ");

                                // Punctuate the cumulative raw text (full context for punctuation)
                                let punctuated_cumulative = if processing_result.punctuation_enabled {
                                    if let Some(ref punct) = punctuation {
                                        if let Ok(punct_guard) = punct.lock() {
                                            let result = punct_guard.add_punctuation(&cumulative_raw);
                                            debug!("CTC punctuation cumulative: '{}' -> '{}'", cumulative_raw, result);
                                            result
                                        } else {
                                            cumulative_raw.clone()
                                        }
                                    } else {
                                        cumulative_raw.clone()
                                    }
                                } else {
                                    cumulative_raw.clone()
                                };

                                // Extract delta: new words from punctuated cumulative
                                let prev_emitted = &session.cumulative_emitted_text;
                                let delta = Self::extract_punctuated_delta(&punctuated_cumulative, prev_emitted);

                                debug!("CTC delta extraction: prev_emitted='{}', punct_cumulative='{}', delta='{}'",
                                       prev_emitted, punctuated_cumulative, delta);

                                // Update session state
                                session.last_emitted_word_count = new_word_count;
                                session.last_ctc_result_time = Some(std::time::Instant::now());
                                session.last_punctuated_text = punctuated_cumulative.clone();

                                // Update cumulative_emitted_text with the punctuated cumulative (for next delta)
                                session.cumulative_emitted_text = punctuated_cumulative.clone();

                                emit_result = (delta, new_word_count, punctuated_cumulative);
                            } else if !stable_raw_text.is_empty() {
                                // Words became stable but count didn't increase - shouldn't happen normally
                                debug!("CTC: stable_raw_text='{}' but word count unchanged", stable_raw_text);
                            }

                            // Set timeout timer when words are in buffer
                            if session.last_ctc_result_time.is_none() && tracker.buffered_word_count() > 0 {
                                session.last_ctc_result_time = Some(std::time::Instant::now());
                            }
                        } else {
                            // 1040ms/other CTC model: Use word buffer approach
                            // Run punctuation on FULL text first, then extract new words
                            // This gives punctuation model full context for better results
                            const WORD_BUFFER_SIZE: usize = 6; // Hold back 6 words for punctuation context

                            let punctuated_full = if processing_result.punctuation_enabled {
                                if let Some(ref punct) = punctuation {
                                    if let Ok(punct_guard) = punct.lock() {
                                        let result = punct_guard.add_punctuation(raw_text);
                                        debug!("CTC punctuation on full text: '{}' -> '{}'", raw_text, result);
                                        result
                                    } else {
                                        raw_text.clone()
                                    }
                                } else {
                                    raw_text.clone()
                                }
                            } else {
                                raw_text.clone()
                            };

                            // Split into words and use a buffer to allow punctuation to stabilize
                            let words: Vec<&str> = punctuated_full.split_whitespace().collect();
                            let total_words = words.len();
                            let last_count = session.last_emitted_word_count;

                            // Calculate how many words we can safely emit (total - buffer)
                            let safe_to_emit = if total_words > WORD_BUFFER_SIZE {
                                total_words - WORD_BUFFER_SIZE
                            } else {
                                0 // Not enough words yet, hold everything in buffer
                            };

                            if safe_to_emit > last_count {
                                // Extract only the newly-stable words
                                let new_words = &words[last_count..safe_to_emit];
                                let delta = new_words.join(" ");
                                debug!("CTC word delta: emitting {} stable words (total {}, buffer {}): '{}'",
                                       new_words.len(), total_words, WORD_BUFFER_SIZE, delta);

                                // Update session state
                                session.last_emitted_word_count = safe_to_emit;
                                session.last_punctuated_text = punctuated_full.clone();
                                // Track time for timeout flush of remaining buffered words
                                session.last_ctc_result_time = Some(std::time::Instant::now());

                                emit_result = (delta, safe_to_emit, punctuated_full);
                            } else {
                                // No stable words to emit yet (still in buffer zone)
                                debug!("CTC word delta: no stable words yet (safe={}, last={}, total={})",
                                       safe_to_emit, last_count, total_words);
                                // Still update punctuated_full for finalization
                                session.last_punctuated_text = punctuated_full.clone();
                                // Track time for timeout flush when words are buffered
                                if total_words > 0 && session.last_ctc_result_time.is_none() {
                                    session.last_ctc_result_time = Some(std::time::Instant::now());
                                }
                            }
                        }
                    }
                }

                emit_result
            } else {
                // Transducer: emit full text (may revise history)
                // Apply punctuation to full text if enabled for this model
                let punctuated = if processing_result.punctuation_enabled {
                    if let Some(ref punct) = punctuation {
                        if let Ok(punct_guard) = punct.lock() {
                            let result = punct_guard.add_punctuation(&text);
                            debug!("Punctuated streaming text: '{}' -> '{}'", text, result);
                            result
                        } else {
                            text
                        }
                    } else {
                        text
                    }
                } else {
                    text
                };
                (punctuated, 0, String::new())  // Transducer doesn't use punctuated_full storage
            };

            // Only send if we have text to emit
            if !text_to_emit.trim().is_empty() {
                info!("EMIT to client: '{}'", text_to_emit);
                let result = AsrResult {
                    session_id,
                    text: text_to_emit,
                    is_final: false,
                    confidence: None,
                };

                if let Err(e) = result_sender.send(result) {
                    warn!("Failed to send ASR result for session {}: {}", session_id, e);
                }
            }
        }

        Ok(())
    }

    /// Calculate the delta between last stable text and current text
    /// Returns only the new portion that should be emitted
    fn calculate_stable_delta(last_stable: &str, current: &str) -> String {
        if last_stable.is_empty() {
            return current.to_string();
        }

        // Simple approach: current text is the new utterance after stream reset
        // Since we reset the stream after each endpoint, current text IS the delta
        current.to_string()
    }

    /// Extract the new portion of punctuated text that wasn't already emitted.
    /// Handles punctuation variations by comparing word counts.
    fn extract_punctuated_delta(punctuated_cumulative: &str, already_emitted: &str) -> String {
        if already_emitted.is_empty() {
            return punctuated_cumulative.to_string();
        }

        // Word-based comparison to handle punctuation variations
        let emitted_words: Vec<&str> = already_emitted.split_whitespace().collect();
        let cumulative_words: Vec<&str> = punctuated_cumulative.split_whitespace().collect();

        if cumulative_words.len() > emitted_words.len() {
            // Return new words from punctuated cumulative
            cumulative_words[emitted_words.len()..].join(" ")
        } else {
            // No new words (punctuation may have changed but word count same)
            String::new()
        }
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

            // For CTC models with VAD, flush any remaining audio in VAD buffer
            // Note: We just log the flushed segments - the word stability tracker will handle
            // emitting any remaining buffered words in the CTC flush section below
            if let Some(session) = sessions.get_mut(&session_id) {
                if let Some(ref mut vad) = session.vad {
                    // Flush VAD to signal end of input
                    vad.flush();

                    // Log any remaining speech segments (already processed by streaming recognizer)
                    let mut flushed_count = 0;
                    while let Some(segment) = vad.pop_segment() {
                        if !segment.is_empty() {
                            let duration_secs = segment.len() as f32 / 16000.0;
                            info!("VAD finalization: discarded remaining segment {:.2}s ({} samples)", duration_secs, segment.len());
                            flushed_count += 1;
                        }
                    }
                    if flushed_count > 0 {
                        info!("VAD finalization: flushed {} remaining segments for session {}", flushed_count, session_id);
                    }
                }
            }

            // For CTC models, flush any remaining buffered words
            if let Some(session) = sessions.get_mut(&session_id) {
                let is_ctc_model = matches!(session.model_type, ModelType::NemoCtc | ModelType::Ctc);
                if is_ctc_model {
                    if let Some(ref mut tracker) = session.word_stability {
                        // 80ms model with word stability tracker
                        if tracker.buffered_word_count() > 0 {
                            let _remaining_raw = tracker.flush_all();
                            let new_word_count = tracker.emitted_word_count();

                            // Use last_raw_text to build full cumulative raw text
                            let raw_words: Vec<&str> = session.last_raw_text.split_whitespace().collect();
                            if new_word_count <= raw_words.len() {
                                let cumulative_raw: String = raw_words[..new_word_count].join(" ");

                                // Punctuate the cumulative raw text
                                let punctuated_cumulative = if session.punctuation_enabled {
                                    if let Some(ref punct) = self.punctuation {
                                        if let Ok(punct_guard) = punct.lock() {
                                            punct_guard.add_punctuation(&cumulative_raw)
                                        } else {
                                            cumulative_raw.clone()
                                        }
                                    } else {
                                        cumulative_raw.clone()
                                    }
                                } else {
                                    cumulative_raw.clone()
                                };

                                // Extract delta from punctuated cumulative
                                let prev_emitted = &session.cumulative_emitted_text;
                                let delta = Self::extract_punctuated_delta(&punctuated_cumulative, prev_emitted);

                                debug!("CTC finalization flush: cumulative_raw='{}', punct='{}', delta='{}'",
                                       cumulative_raw, punctuated_cumulative, delta);

                                if !delta.trim().is_empty() {
                                    let flush_result = AsrResult {
                                        session_id,
                                        text: delta,
                                        is_final: false,  // Not final yet, [Session Ended] comes next
                                        confidence: None,
                                    };
                                    let _ = result_sender.send(flush_result);
                                }
                            }
                        }
                    } else if !session.last_punctuated_text.is_empty() {
                        // 1040ms/other CTC model with 3-word buffer: flush remaining buffered words
                        let words: Vec<&str> = session.last_punctuated_text.split_whitespace().collect();
                        let total_words = words.len();
                        let emitted_count = session.last_emitted_word_count;

                        // Emit any remaining words that were held in the buffer
                        if total_words > emitted_count {
                            let remaining_words = &words[emitted_count..];
                            let remaining_text = remaining_words.join(" ");
                            debug!("CTC flush: emitting {} remaining buffered words: '{}'",
                                   remaining_words.len(), remaining_text);

                            if !remaining_text.trim().is_empty() {
                                let flush_result = AsrResult {
                                    session_id,
                                    text: remaining_text,
                                    is_final: false,  // Not final yet, [Session Ended] comes next
                                    confidence: None,
                                };
                                let _ = result_sender.send(flush_result);
                            }
                        }
                    }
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

        // For the first chunk, we only need chunk_duration_seconds
        // For subsequent chunks, we need the full window (including context)
        let is_first_chunk = session.processed_samples == 0;
        let required_buffer = if is_first_chunk {
            ps_config.chunk_duration_seconds
        } else {
            ps_config.total_buffer_seconds
        };

        // Process when we have chunk_duration_seconds of NEW audio
        // and we have enough total audio for the window
        if new_audio_duration >= ps_config.chunk_duration_seconds
            && buffer_duration >= required_buffer
        {
            debug!("Processing chunk: is_first={}, buffer_duration={:.2}s, required={:.2}s, new_audio={:.2}s",
                   is_first_chunk, buffer_duration, required_buffer, new_audio_duration);
            return true;
        }

        // Also check if too much time has passed (end of stream scenario)
        // Process remaining buffer after 3 seconds of inactivity if we have some audio
        let timeout_seconds = 3.0;
        let time_since_last_chunk = session.last_chunk_time.elapsed().as_secs_f32();

        if time_since_last_chunk >= timeout_seconds && new_audio_duration > 0.0 {
            debug!("Timeout-triggered processing: time_since_last={:.2}s, new_audio={:.2}s",
                   time_since_last_chunk, new_audio_duration);
            return true;
        }

        false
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

    /// Smith-Waterman local alignment algorithm
    /// Returns (alignment_score, end_position_in_s2)
    fn smith_waterman(s1: &str, s2: &str) -> (i32, usize) {
        let s1_chars: Vec<char> = s1.chars().collect();
        let s2_chars: Vec<char> = s2.chars().collect();
        let len1 = s1_chars.len();
        let len2 = s2_chars.len();

        // Scoring parameters
        const MATCH_SCORE: i32 = 2;
        const MISMATCH_PENALTY: i32 = -1;
        const GAP_PENALTY: i32 = -1;

        // Initialize matrix
        let mut matrix = vec![vec![0i32; len2 + 1]; len1 + 1];
        let mut max_score = 0i32;
        let mut max_j = 0usize;

        // Fill matrix
        for i in 1..=len1 {
            for j in 1..=len2 {
                let match_score = if s1_chars[i - 1] == s2_chars[j - 1] {
                    MATCH_SCORE
                } else {
                    MISMATCH_PENALTY
                };

                let score = (matrix[i - 1][j - 1] + match_score)
                    .max(matrix[i - 1][j] + GAP_PENALTY)
                    .max(matrix[i][j - 1] + GAP_PENALTY)
                    .max(0); // Smith-Waterman allows 0 (restart)

                matrix[i][j] = score;

                // Track maximum score in last row (end of s1)
                if i == len1 && score > max_score {
                    max_score = score;
                    max_j = j;
                }
            }
        }

        (max_score, max_j)
    }

    fn merge_word_boundary(
        previous_overlap: &str,
        current_text: &str,
        overlap_duration: f32,
        window_duration: f32,
    ) -> String {
        let curr_words: Vec<&str> = current_text.split_whitespace().collect();

        debug!("merge_word_boundary: using time-based with word validation");
        debug!("  Previous overlap: {}", previous_overlap);
        debug!("  Current text: {}", current_text);
        debug!("  Overlap duration: {:.2}s, Window duration: {:.2}s", overlap_duration, window_duration);

        if previous_overlap.is_empty() || curr_words.is_empty() {
            return current_text.to_string();
        }

        // TIME-BASED ESTIMATE: Calculate how many words to skip based on timing
        // overlap_duration / window_duration tells us what fraction of the window is repeated
        let overlap_ratio = overlap_duration / window_duration;
        let estimated_skip = (curr_words.len() as f32 * overlap_ratio) as usize;

        debug!("  Overlap ratio: {:.1}%, estimated skip: {} words", overlap_ratio * 100.0, estimated_skip);

        // WORD-LEVEL VALIDATION: Fine-tune the skip position by checking for word matches
        // Start searching from a bit before the estimate to a bit after
        let search_start = estimated_skip.saturating_sub(2).min(curr_words.len());
        let search_end = (estimated_skip + 3).min(curr_words.len());

        let prev_words: Vec<String> = previous_overlap
            .split_whitespace()
            .map(|w| Self::normalize_word(w))
            .collect();

        if prev_words.is_empty() {
            // No previous words to match against - use pure time-based estimate
            if estimated_skip >= curr_words.len() {
                debug!("  Pure time-based: overlap extends to end, no new content");
                return String::new();
            }
            let result = curr_words[estimated_skip..].join(" ");
            debug!("  Pure time-based: skipping {} words, returning: {}", estimated_skip, result);
            return result;
        }

        // Search for the best word-level match near the estimated position
        let mut best_skip_pos = estimated_skip;
        let mut best_match_len = 0;

        for skip_pos in search_start..search_end {
            let curr_normalized: Vec<String> = curr_words[skip_pos..]
                .iter()
                .map(|w| Self::normalize_word(w))
                .collect();

            if curr_normalized.is_empty() {
                continue;
            }

            // Check how many words from END of previous match START of current
            let max_check_len = prev_words.len().min(curr_normalized.len()).min(5);

            for check_len in 1..=max_check_len {
                let prev_suffix = &prev_words[prev_words.len() - check_len..];
                let curr_prefix = &curr_normalized[..check_len];

                if prev_suffix == curr_prefix && check_len > best_match_len {
                    best_match_len = check_len;
                    best_skip_pos = skip_pos + check_len;
                }
            }

            debug!("  Position {}: word_match_len={}", skip_pos, best_match_len);
        }

        // Use the validated skip position (or fall back to time-based estimate)
        let final_skip = if best_match_len > 0 {
            debug!("  Using word-validated position: {} (matched {} words)", best_skip_pos, best_match_len);
            best_skip_pos
        } else {
            debug!("  No word match found, using time-based estimate: {}", estimated_skip);
            estimated_skip
        };

        // Return the non-overlapping portion
        if final_skip >= curr_words.len() {
            debug!("  Skip position extends to end, no new content");
            String::new()
        } else {
            let result = curr_words[final_skip..].join(" ");
            debug!("  Returning {} words: {}", curr_words.len() - final_skip, result);
            result
        }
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
        // Save the last 60% of words from current window
        // This ensures we capture the overlap region regardless of where words are
        // The merge algorithm will figure out what actually overlaps
        // Config: 1.2s left context / 4.0s window = 30% expected overlap minimum
        // We save more (60%) to account for uneven word distribution
        let words: Vec<&str> = text.split_whitespace().collect();
        let overlap_start = (words.len() as f32 * 0.40) as usize;

        if overlap_start >= words.len() {
            return text.to_string();
        }

        words[overlap_start..].join(" ")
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

        // Apply punctuation if enabled
        let punctuated_text = self.add_punctuation(&text);

        debug!("Offline transcription completed using model '{}'", model_name);
        Ok(punctuated_text)
    }

    pub fn get_processing_pool(&self) -> Arc<rayon::ThreadPool> {
        self._processing_pool.clone()
    }

    /// Start a background task that periodically checks for timeouts
    /// This should be called once when the server starts
    pub fn start_timeout_monitor(self: Arc<Self>) {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(1));
            loop {
                interval.tick().await;
                self.check_timeout_and_process().await;
            }
        });
        info!("Started timeout monitor background task");
    }

    /// Check all sessions for timeout and trigger processing if needed
    /// This should be called periodically by a background task
    pub async fn check_timeout_and_process(&self) {
        let sessions_to_process: Vec<(Uuid, Vec<f32>, String, mpsc::UnboundedSender<AsrResult>, bool, Option<String>, MergeAlgorithm, f32, f32)> = {
            // Use WRITE lock from the start to make check-and-set atomic
            // This prevents race condition with regular process_audio
            match self.active_sessions.try_write() {
                Ok(mut sessions) => {
                    let mut to_process = Vec::new();

                    for (session_id, session) in sessions.iter_mut() {
                        // Only check pseudo-streaming sessions
                        if let Some(SessionMode::OfflineBuffered { pseudo_streaming_config: Some(ref ps_config), .. }) = &session.mode {
                            // ATOMICALLY check if not processing AND timeout condition met
                            if !session.is_processing {
                                let sample_rate = 16000;  // Assume 16kHz
                                let buffer_duration = session.accumulated_samples.len() as f32 / sample_rate as f32;
                                let processed_duration = session.processed_samples as f32 / sample_rate as f32;
                                let new_audio_duration = buffer_duration - processed_duration;

                                let timeout_seconds = 3.0;
                                let time_since_last_chunk = session.last_chunk_time.elapsed().as_secs_f32();

                                // Check timeout condition
                                if time_since_last_chunk >= timeout_seconds && new_audio_duration > 0.1 {
                                    debug!("Timeout monitor: session {} needs processing, time_since_last={:.2}s, new_audio={:.2}s",
                                           session_id, time_since_last_chunk, new_audio_duration);

                                    // ATOMICALLY set processing lock BEFORE extracting data
                                    session.is_processing = true;
                                    session.last_chunk_time = std::time::Instant::now();

                                    // Extract processing window BEFORE updating processed_samples
                                    // (extract_processing_window uses processed_samples to calculate position)
                                    let window = Self::extract_processing_window(session, sample_rate, ps_config);
                                    let language = session.language.clone();
                                    let result_sender = session.result_sender.clone();
                                    let is_first_chunk = session.processed_samples == 0;

                                    // NOW update processed samples
                                    session.processed_samples += (ps_config.chunk_duration_seconds * sample_rate as f32) as usize;
                                    let prev_overlap = session.overlap_region_text.clone();
                                    let merge_algorithm = ps_config.merge_algorithm.clone();
                                    let overlap_duration = ps_config.total_buffer_seconds - ps_config.chunk_duration_seconds;
                                    let total_buffer_duration = ps_config.total_buffer_seconds;

                                    debug!("Timeout monitor: atomically set processing lock for session {}", session_id);

                                    to_process.push((
                                        *session_id,
                                        window,
                                        language,
                                        result_sender,
                                        is_first_chunk,
                                        prev_overlap,
                                        merge_algorithm,
                                        overlap_duration,
                                        total_buffer_duration,
                                    ));
                                }
                            }
                        }

                        // CTC word stability timeout flush (2 seconds)
                        // Flush buffered words that haven't stabilized after timeout
                        const CTC_BUFFER_TIMEOUT_SECS: f32 = 2.0;

                        let is_ctc_model = matches!(session.model_type, ModelType::NemoCtc | ModelType::Ctc);
                        if is_ctc_model {
                            if let Some(last_result_time) = session.last_ctc_result_time {
                                let time_since_result = last_result_time.elapsed().as_secs_f32();

                                if time_since_result >= CTC_BUFFER_TIMEOUT_SECS {
                                    // Use word stability tracker to flush remaining buffered words
                                    if let Some(ref mut tracker) = session.word_stability {
                                        if tracker.buffered_word_count() > 0 {
                                            let _remaining_raw = tracker.flush_all();
                                            let new_word_count = tracker.emitted_word_count();

                                            // Use last_raw_text to build full cumulative raw text
                                            let raw_words: Vec<&str> = session.last_raw_text.split_whitespace().collect();
                                            if new_word_count <= raw_words.len() {
                                                let cumulative_raw: String = raw_words[..new_word_count].join(" ");

                                                // Punctuate the cumulative raw text
                                                let punctuated_cumulative = if session.punctuation_enabled {
                                                    if let Some(ref punct) = self.punctuation {
                                                        if let Ok(punct_guard) = punct.lock() {
                                                            punct_guard.add_punctuation(&cumulative_raw)
                                                        } else {
                                                            cumulative_raw.clone()
                                                        }
                                                    } else {
                                                        cumulative_raw.clone()
                                                    }
                                                } else {
                                                    cumulative_raw.clone()
                                                };

                                                // Extract delta from punctuated cumulative
                                                let prev_emitted = &session.cumulative_emitted_text;
                                                let delta = Self::extract_punctuated_delta(&punctuated_cumulative, prev_emitted);

                                                debug!("CTC timeout flush: cumulative_raw='{}', punct='{}', delta='{}'",
                                                       cumulative_raw, punctuated_cumulative, delta);

                                                if !delta.trim().is_empty() {
                                                    // Strip terminal punctuation - don't end mid-speech
                                                    let final_text = {
                                                        let trimmed = delta.trim();
                                                        let last_char = trimmed.chars().last().unwrap_or(' ');
                                                        if last_char == '.' || last_char == '?' || last_char == '!' {
                                                            trimmed[..trimmed.len() - 1].trim().to_string()
                                                        } else {
                                                            trimmed.to_string()
                                                        }
                                                    };

                                                    if !final_text.is_empty() {
                                                        debug!("CTC timeout flush: emitting '{}'", final_text);

                                                        // Update cumulative_emitted_text
                                                        session.cumulative_emitted_text = punctuated_cumulative.clone();

                                                        let flush_result = AsrResult {
                                                            session_id: *session_id,
                                                            text: final_text,
                                                            is_final: false,
                                                            confidence: None,
                                                        };
                                                        let _ = session.result_sender.send(flush_result);
                                                    }
                                                }

                                                // Update state
                                                session.last_emitted_word_count = new_word_count;
                                                session.last_ctc_result_time = None;
                                            }
                                        }
                                    } else if !session.last_punctuated_text.is_empty() {
                                        // 1040ms/other CTC: Timeout flush for word buffer (no word_stability)
                                        let words: Vec<&str> = session.last_punctuated_text.split_whitespace().collect();
                                        let total_words = words.len();
                                        let emitted_count = session.last_emitted_word_count;

                                        if total_words > emitted_count {
                                            let remaining_words = &words[emitted_count..];
                                            let remaining_text = remaining_words.join(" ");

                                            // Strip terminal punctuation for timeout (speech may continue)
                                            let final_text = {
                                                let trimmed = remaining_text.trim();
                                                let last_char = trimmed.chars().last().unwrap_or(' ');
                                                if last_char == '.' || last_char == '?' || last_char == '!' {
                                                    trimmed[..trimmed.len() - 1].trim().to_string()
                                                } else {
                                                    trimmed.to_string()
                                                }
                                            };

                                            if !final_text.is_empty() {
                                                debug!("CTC word buffer timeout flush: '{}'", final_text);

                                                let flush_result = AsrResult {
                                                    session_id: *session_id,
                                                    text: final_text,
                                                    is_final: false,
                                                    confidence: None,
                                                };
                                                let _ = session.result_sender.send(flush_result);

                                                session.last_emitted_word_count = total_words;
                                            }
                                        }
                                        session.last_ctc_result_time = None;
                                    }
                                }
                            }
                        }
                    }

                    to_process
                }
                Err(_) => vec![]
            }
        };

        // Now process each session that needs timeout processing
        for (session_id, window, language, result_sender, is_first_chunk, prev_overlap, merge_algorithm, overlap_duration, total_buffer_duration) in sessions_to_process {
            debug!("Timeout monitor: starting processing for session {}", session_id);

            // Clone service for async task
            let asr_service = self.clone();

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

                        // Only update overlap if we got actual content (non-empty)
                        let overlap_text = if !raw_text.trim().is_empty() {
                            Self::extract_overlap_text(&raw_text)
                        } else {
                            String::new()
                        };

                        // Update session state and accumulate text
                        let cumulative_result = if let Ok(mut sessions) = asr_service.active_sessions.try_write() {
                            if let Some(session) = sessions.get_mut(&session_id) {
                                // Only update overlap if we got non-empty content
                                if !raw_text.trim().is_empty() {
                                    session.overlap_region_text = Some(overlap_text);
                                }

                                // Accumulate text
                                if !session.cumulative_text.is_empty() && !merged_text.trim().is_empty() {
                                    session.cumulative_text.push(' ');
                                }
                                session.cumulative_text.push_str(&merged_text);

                                // Release processing lock
                                session.is_processing = false;
                                debug!("Timeout monitor: released processing lock for session {}", session_id);

                                session.cumulative_text.clone()
                            } else {
                                merged_text.clone()
                            }
                        } else {
                            merged_text.clone()
                        };

                        // Send cumulative result
                        let result = AsrResult {
                            session_id,
                            text: cumulative_result,
                            is_final: false,
                            confidence: None,
                        };
                        let _ = result_sender.send(result);
                    }
                    Err(e) => {
                        error!("Timeout monitor: transcription failed for session {}: {}", session_id, e);
                        // Release processing lock even on error
                        if let Ok(mut sessions) = asr_service.active_sessions.try_write() {
                            if let Some(session) = sessions.get_mut(&session_id) {
                                session.is_processing = false;
                                debug!("Timeout monitor: released processing lock for session {} after error", session_id);
                            }
                        }
                    }
                }
            });
        }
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
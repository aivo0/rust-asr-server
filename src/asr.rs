use crate::config::{Config, AsrConfig};
use anyhow::{Context, Result};
use sherpa_rs::sherpa_rs_sys;
use std::sync::Arc;
use std::ffi::CString;
use std::mem;
use tokio::sync::{mpsc, Mutex, RwLock};
use tracing::{error, info, warn};
use uuid::Uuid;
use std::collections::HashMap;

fn cstring_from_str(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new("").unwrap())
}

#[derive(Clone)]
pub struct AsrService {
    config: Arc<AsrConfig>,
    processing_pool: Arc<tokio::sync::RwLock<rayon::ThreadPool>>,
    active_sessions: Arc<RwLock<HashMap<Uuid, AsrSession>>>,
    shared_recognizer: Arc<Mutex<Option<OnlineRecognizer>>>,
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

pub struct AsrSession {
    pub id: Uuid,
    pub audio_buffer: Vec<f32>,
    pub last_activity: std::time::Instant,
    pub result_sender: mpsc::UnboundedSender<AsrResult>,
    pub accumulated_samples: Vec<f32>,
    pub stream: Option<OnlineStream>,
}

#[derive(Debug, Clone)]
pub struct AsrResult {
    pub session_id: Uuid,
    pub text: String,
    pub is_final: bool,
    pub confidence: Option<f32>,
    pub start_time: Option<f64>,
    pub end_time: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub data: Vec<f32>,
    pub sample_rate: u32,
}

impl AsrService {
    fn try_create_online_recognizer(config: &AsrConfig) -> Result<OnlineRecognizer> {
        let encoder = cstring_from_str(&config.model_path.to_string_lossy().replace("encoder.onnx", "encoder.onnx"));
        let decoder = cstring_from_str(&config.model_path.to_string_lossy().replace("encoder.onnx", "decoder.onnx"));
        let joiner = cstring_from_str(&config.model_path.to_string_lossy().replace("encoder.onnx", "joiner.onnx"));
        let tokens = cstring_from_str(&config.tokens_path.as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default());
        let provider = cstring_from_str(&config.provider);
        let decoding_method = cstring_from_str("greedy_search");

        let online_config = unsafe {
            sherpa_rs_sys::SherpaOnnxOnlineRecognizerConfig {
                feat_config: sherpa_rs_sys::SherpaOnnxFeatureConfig {
                    sample_rate: config.sample_rate as i32,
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
            anyhow::bail!("Failed to create online recognizer");
        }

        Ok(OnlineRecognizer { recognizer })
    }

    pub async fn new(config: &Config) -> Result<Self> {
        config.asr.validate_model_path()?;

        info!("Initializing ASR service with sherpa-onnx");

        let processing_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.processing.processing_threads)
            .thread_name(|i| format!("asr-worker-{}", i))
            .build()
            .context("Failed to create processing thread pool")?;

        // Try to initialize the shared online recognizer, but don't fail if it doesn't work
        let recognizer = match Self::try_create_online_recognizer(&config.asr) {
            Ok(rec) => Some(rec),
            Err(e) => {
                warn!("Failed to create online recognizer: {}. Server will run without ASR functionality.", e);
                None
            }
        };

        let service = Self {
            config: Arc::new(config.asr.clone()),
            processing_pool: Arc::new(RwLock::new(processing_pool)),
            active_sessions: Arc::new(RwLock::new(HashMap::new())),
            shared_recognizer: Arc::new(Mutex::new(recognizer)),
        };

        info!("ASR service initialized successfully");
        Ok(service)
    }

    pub async fn create_session(&self) -> Result<(Uuid, mpsc::UnboundedReceiver<AsrResult>)> {
        let session_id = Uuid::new_v4();
        let (result_sender, result_receiver) = mpsc::unbounded_channel();

        // Create persistent stream if recognizer is available
        let stream = {
            let recognizer_guard = self.shared_recognizer.lock().await;
            match recognizer_guard.as_ref() {
                Some(recognizer) => {
                    unsafe {
                        let stream_ptr = sherpa_rs_sys::SherpaOnnxCreateOnlineStream(recognizer.recognizer);
                        if !stream_ptr.is_null() {
                            info!("Created persistent stream for session: {}", session_id);
                            Some(OnlineStream { stream: stream_ptr as *mut _ })
                        } else {
                            warn!("Failed to create stream for session: {}", session_id);
                            None
                        }
                    }
                }
                None => {
                    info!("No recognizer available - session will run without ASR");
                    None
                }
            }
        };

        let session = AsrSession {
            id: session_id,
            audio_buffer: Vec::new(),
            last_activity: std::time::Instant::now(),
            result_sender,
            accumulated_samples: Vec::new(),
            stream,
        };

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
                // Process immediately with each chunk like the working implementation
                let samples = audio_chunk.data.clone();
                let result_sender = session.result_sender.clone();
                let recognizer = self.shared_recognizer.clone();
                let active_sessions = self.active_sessions.clone();

                info!("Processing {} audio samples immediately for session {}",
                      samples.len(), session_id);

                // Process audio in spawn_blocking with persistent stream access
                tokio::spawn(async move {
                    let result = tokio::task::spawn_blocking(move || {
                        Self::process_audio_with_persistent_stream_safe(
                            samples,
                            session_id,
                            result_sender,
                            recognizer,
                            active_sessions
                        )
                    }).await;

                    if let Err(e) = result {
                        error!("Error in spawn_blocking for session {}: {}", session_id, e);
                    }
                });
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
        recognizer: Arc<Mutex<Option<OnlineRecognizer>>>,
        active_sessions: Arc<RwLock<HashMap<Uuid, AsrSession>>>,
    ) -> Result<()> {
        info!("process_audio_with_persistent_stream_safe called with {} samples for session {}",
              samples.len(), session_id);

        let recognizer_guard = recognizer.blocking_lock();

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
                confidence: Some(0.95),
                start_time: None,
                end_time: None,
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
                start_time: None,
                end_time: None,
            };

            if let Err(e) = result_sender.send(final_result) {
                warn!("Failed to send final ASR result for session {}: {}", session_id, e);
            }
        }

        sessions.remove(&session_id);
        info!("Finalized and removed ASR session: {}", session_id);
        Ok(())
    }


    pub async fn cleanup_inactive_sessions(&self, timeout_seconds: u64) {
        let mut sessions = self.active_sessions.write().await;
        let now = std::time::Instant::now();
        let timeout = std::time::Duration::from_secs(timeout_seconds);

        sessions.retain(|&session_id, session| {
            if now.duration_since(session.last_activity) > timeout {
                info!("Cleaning up inactive session: {}", session_id);
                false
            } else {
                true
            }
        });
    }

    pub async fn get_active_session_count(&self) -> usize {
        self.active_sessions.read().await.len()
    }
}

impl AsrConfig {
    fn validate_model_path(&self) -> Result<()> {
        if !self.model_path.exists() {
            anyhow::bail!("ASR model path does not exist: {:?}", self.model_path);
        }
        Ok(())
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
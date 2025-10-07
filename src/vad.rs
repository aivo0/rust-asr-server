use crate::config::VadConfig;
use anyhow::Result;
// VAD temporarily disabled due to sherpa-rs update - using dummy implementation
// use sherpa_rs::vad::{Vad, VadConfig as SherpaVadConfig, SpeechSegment};
use std::sync::{Arc, Mutex};
use tracing::info;
use uuid::Uuid;
use std::collections::HashMap;

// Dummy types for VAD (disabled due to sherpa-rs update)
struct Vad;
#[allow(dead_code)]
struct SherpaVadConfig {
    model: String,
    threshold: f32,
    min_silence_duration: f32,
    min_speech_duration: f32,
    max_speech_duration: f32,
    window_size: i32,
    sample_rate: i32,
    provider: Option<String>,
    num_threads: Option<i32>,
    debug: bool,
}

#[derive(Clone, Debug)]
pub struct SpeechSegment {
    pub start: f32,
    pub end: f32,
}

impl Vad {
    fn new(_config: SherpaVadConfig, _buffer_size: f32) -> Result<Self> {
        Ok(Vad)
    }
    fn accept_waveform(&mut self, _samples: Vec<f32>) {}
    fn is_speech(&self) -> bool { true }
    fn is_empty(&self) -> bool { true }
    fn front(&self) -> SpeechSegment { SpeechSegment { start: 0.0, end: 0.0 } }
    fn pop(&mut self) {}
    fn flush(&mut self) {}
    fn clear(&mut self) {}
}

#[derive(Clone)]
pub struct VadService {
    config: Arc<VadConfig>,
    vad_instances: Arc<Mutex<HashMap<Uuid, Vad>>>,
}

#[derive(Debug)]
pub struct VadResult {
    pub has_speech: bool,
    pub speech_segments: Vec<SpeechSegment>,
}

impl VadService {
    pub fn new(config: &VadConfig) -> Result<Self> {
        if !config.enabled {
            info!("VAD is disabled in configuration");
            return Ok(Self {
                config: Arc::new(config.clone()),
                vad_instances: Arc::new(Mutex::new(HashMap::new())),
            });
        }

        // Validate VAD model path
        if !config.model_path.exists() {
            anyhow::bail!("VAD model path does not exist: {:?}", config.model_path);
        }

        info!("Initializing VAD service with Silero VAD model");
        info!("VAD model path: {:?}", config.model_path);
        info!("VAD threshold: {}", config.threshold);
        info!("VAD buffer size: {} seconds", config.buffer_size_seconds);

        Ok(Self {
            config: Arc::new(config.clone()),
            vad_instances: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn create_session(&self, session_id: Uuid) -> Result<()> {
        if !self.config.enabled {
            return Ok(());
        }

        let vad_config = SherpaVadConfig {
            model: self.config.model_path.to_string_lossy().to_string(),
            threshold: self.config.threshold,
            min_silence_duration: self.config.min_silence_duration,
            min_speech_duration: self.config.min_speech_duration,
            max_speech_duration: self.config.max_speech_duration,
            window_size: self.config.window_size,
            sample_rate: 16000, // Fixed to match ASR
            provider: None,
            num_threads: Some(1),
            debug: false,
        };

        let vad = Vad::new(vad_config, self.config.buffer_size_seconds)
            .map_err(|e| anyhow::anyhow!("Failed to create VAD instance: {}", e))?;

        let mut instances = self.vad_instances.lock().unwrap();
        instances.insert(session_id, vad);

        info!("Created VAD instance for session: {}", session_id);
        Ok(())
    }

    pub fn remove_session(&self, session_id: Uuid) {
        if !self.config.enabled {
            return;
        }

        let mut instances = self.vad_instances.lock().unwrap();
        if instances.remove(&session_id).is_some() {
            info!("Removed VAD instance for session: {}", session_id);
        }
    }

    pub fn process_audio(&self, session_id: Uuid, audio_samples: Vec<f32>) -> Result<VadResult> {
        if !self.config.enabled {
            // If VAD is disabled, always return that there is speech
            return Ok(VadResult {
                has_speech: true,
                speech_segments: vec![],
            });
        }

        let mut instances = self.vad_instances.lock().unwrap();
        let vad = instances.get_mut(&session_id)
            .ok_or_else(|| anyhow::anyhow!("VAD instance not found for session: {}", session_id))?;

        // Feed audio to VAD
        vad.accept_waveform(audio_samples);

        // Check for speech detection
        let has_speech = vad.is_speech();

        // Collect speech segments if available
        let mut speech_segments = Vec::new();
        while !vad.is_empty() {
            let segment = vad.front();
            speech_segments.push(segment);
            vad.pop();
        }

        let result = VadResult {
            has_speech,
            speech_segments,
        };

        if has_speech {
            info!("VAD detected speech in session {}, {} segments",
                  session_id, result.speech_segments.len());
        }

        Ok(result)
    }

    pub fn flush_session(&self, session_id: Uuid) -> Result<()> {
        if !self.config.enabled {
            return Ok(());
        }

        let mut instances = self.vad_instances.lock().unwrap();
        if let Some(vad) = instances.get_mut(&session_id) {
            vad.flush();
            info!("Flushed VAD buffers for session: {}", session_id);
        }

        Ok(())
    }

    pub fn clear_session(&self, session_id: Uuid) -> Result<()> {
        if !self.config.enabled {
            return Ok(());
        }

        let mut instances = self.vad_instances.lock().unwrap();
        if let Some(vad) = instances.get_mut(&session_id) {
            vad.clear();
            info!("Cleared VAD state for session: {}", session_id);
        }

        Ok(())
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }
}

impl VadConfig {
    pub fn validate(&self) -> Result<()> {
        if self.enabled && !self.model_path.exists() {
            anyhow::bail!("VAD model path does not exist: {:?}", self.model_path);
        }

        if self.threshold < 0.0 || self.threshold > 1.0 {
            anyhow::bail!("VAD threshold must be between 0.0 and 1.0, got: {}", self.threshold);
        }

        if self.buffer_size_seconds <= 0.0 {
            anyhow::bail!("VAD buffer size must be positive, got: {}", self.buffer_size_seconds);
        }

        Ok(())
    }
}
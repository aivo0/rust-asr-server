use crate::config::{Config, TtsConfig, VoiceModel};
use anyhow::Result;
use sherpa_rs::tts::{VitsTts, VitsTtsConfig, CommonTtsConfig};
use sherpa_rs::OnnxConfig;
use std::sync::Arc;
use tokio::sync::{mpsc, RwLock};
use std::sync::Mutex;
use tracing::{error, info, warn};
use uuid::Uuid;
use std::collections::HashMap;

#[derive(Clone)]
pub struct TtsService {
    config: Arc<TtsConfig>,
    active_sessions: Arc<RwLock<HashMap<Uuid, TtsSession>>>,
    tts_pool: Arc<Vec<Arc<Mutex<Option<VitsTts>>>>>,
    _processing_pool: Arc<rayon::ThreadPool>,
}

pub struct TtsSession {
    pub last_activity: std::time::Instant,
    pub result_sender: mpsc::UnboundedSender<TtsResult>,
    pub voice: String,
}

#[derive(Debug, Clone)]
pub struct TtsResult {
    pub session_id: Uuid,
    pub audio_data: Vec<f32>,
    pub sample_rate: u32,
    pub is_final: bool,
}

#[derive(Debug, Clone)]
pub struct SynthesisRequest {
    pub text: String,
    pub voice: Option<String>,
}

impl TtsService {
    fn get_tts_for_session(&self, session_id: Uuid) -> Arc<Mutex<Option<VitsTts>>> {
        // Use session_id hash to consistently map sessions to TTS instances
        let session_hash = session_id.as_u128() as usize;
        let tts_index = session_hash % self.tts_pool.len();
        self.tts_pool[tts_index].clone()
    }

    fn try_create_offline_tts(config: &TtsConfig, model: &VoiceModel) -> Result<VitsTts> {
        let vits_config = VitsTtsConfig {
            model: model.model_path.to_string_lossy().to_string(),
            lexicon: model.lexicon_path.as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default(),
            dict_dir: String::new(),
            tokens: model.tokens_path.as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default(),
            data_dir: model.data_dir.as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default(),
            length_scale: 1.0,
            noise_scale: 0.667,
            noise_scale_w: 0.8,
            silence_scale: 1.0,
            onnx_config: OnnxConfig {
                provider: config.provider.clone(),
                debug: false,
                num_threads: config.num_threads as i32,
            },
            tts_config: CommonTtsConfig {
                rule_fars: String::new(),
                rule_fsts: String::new(),
                max_num_sentences: 1,
                silence_scale: 1.0,
            },
        };

        let tts = VitsTts::new(vits_config);

        info!("Successfully created TTS for voice: {}", model.name);
        Ok(tts)
    }

    pub async fn new(config: &Config, processing_pool: Arc<rayon::ThreadPool>) -> Result<Self> {
        config.tts.validate_model_paths()?;

        info!("Initializing TTS service with sherpa-onnx");

        // Create a pool of TTS instances (one per processing thread)
        let num_tts_instances = config.processing.processing_threads;
        let mut tts_pool = Vec::with_capacity(num_tts_instances);

        // Create TTS instances using the default voice model
        let default_model = config.tts.voices.get(&config.tts.default_voice)
            .ok_or_else(|| anyhow::anyhow!("Default voice '{}' not found", config.tts.default_voice))?;

        for i in 0..num_tts_instances {
            let tts_instance = match Self::try_create_offline_tts(&config.tts, default_model) {
                Ok(tts) => {
                    info!("Created TTS instance {} of {} for voice '{}'", i + 1, num_tts_instances, config.tts.default_voice);
                    Some(tts)
                }
                Err(e) => {
                    warn!("Failed to create TTS instance {}: {}. This worker will be disabled.", i + 1, e);
                    None
                }
            };
            tts_pool.push(Arc::new(Mutex::new(tts_instance)));
        }

        let service = Self {
            config: Arc::new(config.tts.clone()),
            active_sessions: Arc::new(RwLock::new(HashMap::new())),
            tts_pool: Arc::new(tts_pool),
            _processing_pool: processing_pool,
        };

        info!("TTS service initialized with {} instances and {} processing threads",
               num_tts_instances, config.processing.processing_threads);
        Ok(service)
    }

    pub async fn create_session(&self) -> Result<(Uuid, mpsc::UnboundedReceiver<TtsResult>)> {
        self.create_session_with_voice(&self.config.default_voice).await
    }

    pub async fn create_session_with_voice(&self, voice: &str) -> Result<(Uuid, mpsc::UnboundedReceiver<TtsResult>)> {
        let session_id = Uuid::new_v4();
        let (result_sender, result_receiver) = mpsc::unbounded_channel();

        let session = TtsSession {
            last_activity: std::time::Instant::now(),
            result_sender,
            voice: voice.to_string(),
        };

        self.active_sessions.write().await.insert(session_id, session);

        info!("Created TTS session: {} with voice: {}", session_id, voice);
        Ok((session_id, result_receiver))
    }

    pub async fn synthesize(&self, session_id: Uuid, request: SynthesisRequest) -> Result<()> {
        let mut sessions = self.active_sessions.write().await;
        let session = sessions.get_mut(&session_id)
            .ok_or_else(|| anyhow::anyhow!("Session not found: {}", session_id))?;

        session.last_activity = std::time::Instant::now();

        let result_sender = session.result_sender.clone();
        let assigned_tts = self.get_tts_for_session(session_id);
        let processing_pool = self._processing_pool.clone();
        let text = request.text.clone();
        let sample_rate = self.config.sample_rate;

        info!("Synthesizing text for session {}: {} characters", session_id, text.len());

        // Process synthesis using dedicated Rayon thread pool
        processing_pool.spawn(move || {
            if let Err(e) = Self::synthesize_safe(
                text,
                session_id,
                result_sender,
                assigned_tts,
                sample_rate,
            ) {
                error!("Error in synthesis for session {}: {}", session_id, e);
            }
        });

        Ok(())
    }

    fn synthesize_safe(
        text: String,
        session_id: Uuid,
        result_sender: mpsc::UnboundedSender<TtsResult>,
        assigned_tts: Arc<Mutex<Option<VitsTts>>>,
        _sample_rate: u32,
    ) -> Result<()> {
        info!("synthesize_safe called for session {}", session_id);

        let mut tts_guard = assigned_tts.lock().unwrap();

        match tts_guard.as_mut() {
            Some(tts) => {
                info!("Generating audio for text: '{}'", text);

                let generated_audio = tts.create(&text, 0, 1.0)
                    .map_err(|e| anyhow::anyhow!("TTS generation failed: {}", e))?;

                let audio_data = generated_audio.samples;
                let generated_sample_rate = generated_audio.sample_rate;

                // Debug: Check actual sample values
                let max_sample = audio_data.iter().fold(0.0f32, |max, &val| max.max(val.abs()));
                info!("Generated {} audio samples at {}Hz, max_sample: {}", audio_data.len(), generated_sample_rate, max_sample);

                let result = TtsResult {
                    session_id,
                    audio_data,
                    sample_rate: generated_sample_rate,
                    is_final: true,
                };

                if let Err(e) = result_sender.send(result) {
                    warn!("Failed to send TTS result for session {}: {}", session_id, e);
                }
            }
            None => {
                error!("No TTS instance available - synthesis disabled");
                return Err(anyhow::anyhow!("TTS instance not available"));
            }
        }

        Ok(())
    }

    pub async fn finalize_session(&self, session_id: Uuid) -> Result<()> {
        let mut sessions = self.active_sessions.write().await;
        sessions.remove(&session_id);
        info!("Finalized and removed TTS session: {}", session_id);
        Ok(())
    }

    pub fn get_available_voices(&self) -> Vec<String> {
        self.config.get_available_voices()
    }

    pub fn get_default_voice(&self) -> &str {
        &self.config.default_voice
    }

    pub fn is_voice_supported(&self, voice: &str) -> bool {
        self.config.voices.contains_key(voice)
    }
}

impl TtsConfig {
    fn validate_model_paths(&self) -> Result<()> {
        // Validate all configured voice models
        for (voice, model) in &self.voices {
            if !model.model_path.exists() {
                anyhow::bail!("TTS model path for voice '{}' does not exist: {:?}", voice, model.model_path);
            }
        }

        // Validate default voice exists
        if !self.voices.contains_key(&self.default_voice) {
            anyhow::bail!("Default voice '{}' not found in voices configuration", self.default_voice);
        }

        Ok(())
    }

    pub fn get_available_voices(&self) -> Vec<String> {
        self.voices.keys().cloned().collect()
    }

    pub fn get_voice(&self, voice: &str) -> Option<&VoiceModel> {
        self.voices.get(voice)
    }
}

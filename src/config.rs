use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub bind_address: SocketAddr,
    pub asr: AsrConfig,
    pub audio: AudioConfig,
    pub processing: ProcessingConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrConfig {
    pub model_path: PathBuf,
    pub tokens_path: Option<PathBuf>,
    pub provider: String,
    pub num_threads: usize,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub buffer_size: usize,
    pub max_chunk_size: usize,
    pub silence_threshold: f32,
    pub min_speech_duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessingConfig {
    pub max_concurrent_sessions: usize,
    pub processing_threads: usize,
    pub session_timeout_seconds: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind_address: "127.0.0.1:8081".parse().unwrap(),
            asr: AsrConfig {
                model_path: PathBuf::from("./models/streaming-zipformer-large.et-en/encoder.onnx"),
                tokens_path: Some(PathBuf::from("./models/streaming-zipformer-large.et-en/tokens.txt")),
                provider: "cpu".to_string(),
                num_threads: 4,
                sample_rate: 16000,
            },
            audio: AudioConfig {
                buffer_size: 8192,
                max_chunk_size: 4096,
                silence_threshold: 0.01,
                min_speech_duration_ms: 500,
            },
            processing: ProcessingConfig {
                max_concurrent_sessions: 100,
                processing_threads: 4,
                session_timeout_seconds: 300,
            },
        }
    }
}

impl Config {
    pub fn load() -> anyhow::Result<Self> {
        let config_path = std::env::var("ASR_CONFIG")
            .unwrap_or_else(|_| "config.toml".to_string());

        if std::path::Path::new(&config_path).exists() {
            let content = std::fs::read_to_string(&config_path)?;
            let config: Config = toml::from_str(&content)?;
            Ok(config)
        } else {
            let default_config = Config::default();
            tracing::info!("Config file not found, using default configuration");
            tracing::info!("To create a config file, set ASR_CONFIG environment variable");
            Ok(default_config)
        }
    }

    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        if !self.asr.model_path.exists() {
            anyhow::bail!("ASR model path does not exist: {:?}", self.asr.model_path);
        }

        if self.processing.processing_threads == 0 {
            anyhow::bail!("Processing threads must be greater than 0");
        }

        if self.processing.max_concurrent_sessions == 0 {
            anyhow::bail!("Max concurrent sessions must be greater than 0");
        }

        if self.asr.sample_rate == 0 {
            anyhow::bail!("Sample rate must be greater than 0");
        }

        Ok(())
    }
}
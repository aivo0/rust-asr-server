pub mod config;
pub mod asr;
pub mod websocket;
// pub mod vad;  // Temporarily disabled due to sherpa-rs v1.12.9 update
pub mod audio_utils;
pub mod benchmark;
pub mod pseudo_streaming;
pub mod performance_analysis;
pub mod tts;
pub mod tts_websocket;
pub mod parakeet_backend;
pub mod online_punctuation;
pub mod speaker_embedding;
pub mod clustering;
pub mod roster;
pub mod diarization;

pub use config::{Config, AsrConfig, TtsConfig, LanguageModel, VoiceModel, ModelType};
pub use asr::AsrService;
pub use tts::TtsService;
// pub use vad::{VadService, VadResult};  // Temporarily disabled
pub use audio_utils::AudioConverter;
pub use benchmark::WhisperBenchmark;
pub use pseudo_streaming::{PseudoStreamingConfig, PseudoStreamingProcessor, StreamingResult};
pub use performance_analysis::{PerformanceAnalyzer, ModelRecommendations, ModelPerformanceProfile};
pub use parakeet_backend::{ParakeetPool, ParakeetRecognizer};
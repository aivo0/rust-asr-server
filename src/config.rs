use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub bind_address: SocketAddr,
    pub asr: AsrConfig,
    pub tts: TtsConfig,
    pub audio: AudioConfig,
    pub processing: ProcessingConfig,
    pub vad: VadConfig,
    #[serde(default)]
    pub diarization: DiarizationConfig,
    #[serde(default)]
    pub speaker_id: SpeakerIdConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ModelType {
    Transducer,
    Ctc,
    NemoCtc,
    Whisper,
    NemoTransducer,
    ParakeetEOU,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageModel {
    pub model_path: PathBuf,
    pub tokens_path: Option<PathBuf>,
    pub bpe_path: Option<PathBuf>,
    pub encoder_path: Option<PathBuf>, // For Whisper and NeMo models
    pub decoder_path: Option<PathBuf>, // For Whisper and NeMo models
    pub joiner_path: Option<PathBuf>, // For NeMo transducer models
    pub name: String,
    pub language_code: String,
    pub model_type: ModelType,
    pub sample_rate: Option<u32>, // Some models may have different sample rates
    pub pseudo_streaming: Option<PseudoStreamingConfig>, // Per-model pseudo-streaming override
    pub punctuation: Option<bool>, // If true, apply punctuation post-processing (English only)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum MergeAlgorithm {
    Simple,
    WordBoundary,
    LCS,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PseudoStreamingConfig {
    pub enabled: bool,
    pub chunk_duration_seconds: f32,
    pub total_buffer_seconds: f32,
    pub left_context_seconds: f32,
    pub right_context_seconds: f32,
    pub merge_algorithm: MergeAlgorithm,
    pub max_delay_seconds: f32,
}

impl Default for PseudoStreamingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            chunk_duration_seconds: 1.6,
            total_buffer_seconds: 4.0,
            left_context_seconds: 1.2,
            right_context_seconds: 1.2,
            merge_algorithm: MergeAlgorithm::WordBoundary,
            max_delay_seconds: 10.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PunctuationConfig {
    pub enabled: bool,
    pub model_path: PathBuf,
    pub bpe_vocab_path: PathBuf,
    pub num_threads: Option<usize>,
}

impl Default for PunctuationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_path: PathBuf::from("./models/sherpa-onnx-online-punct-en-2024-08-06/model.onnx"),
            bpe_vocab_path: PathBuf::from("./models/sherpa-onnx-online-punct-en-2024-08-06/bpe.vocab"),
            num_threads: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrConfig {
    pub default_language: String,
    pub models: std::collections::HashMap<String, LanguageModel>,
    pub provider: String,
    pub num_threads: usize,
    pub sample_rate: u32,
    pub pseudo_streaming: Option<PseudoStreamingConfig>,
    pub punctuation: Option<PunctuationConfig>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VadConfig {
    pub enabled: bool,
    pub model_path: PathBuf,
    pub threshold: f32,
    pub min_silence_duration: f32,
    pub min_speech_duration: f32,
    pub max_speech_duration: f32,
    pub window_size: i32,
    pub buffer_size_seconds: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiarizationConfig {
    pub enabled: bool,
    pub model_path: PathBuf,
    /// Must match the roster's model_version exactly; embeddings from
    /// different models are not comparable.
    pub model_version: String,
    pub num_threads: usize,
    pub vad_threshold: f32,
    pub vad_min_silence_duration: f32,
    pub vad_min_speech_duration: f32,
    /// Speech shorter than this is carried over and merged with the next segment.
    pub window_min_seconds: f32,
    pub window_target_seconds: f32,
    pub window_max_seconds: f32,
    pub clustering_interval_seconds: f32,
    /// Cosine-distance cut for agglomerative clustering (higher = fewer speakers).
    pub clustering_distance_threshold: f32,
    /// Embedding count cap per session; oldest same-cluster windows are merged beyond it.
    pub max_segments: usize,
}

impl Default for DiarizationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_path: PathBuf::from("./models/speaker/redimnet2-b6-vb2-vox2-lm.onnx"),
            model_version: "redimnet2-b6-vb2-vox2-lm".to_string(),
            num_threads: 2,
            vad_threshold: 0.5,
            vad_min_silence_duration: 0.35,
            vad_min_speech_duration: 0.25,
            window_min_seconds: 1.0,
            window_target_seconds: 3.0,
            window_max_seconds: 5.0,
            clustering_interval_seconds: 5.0,
            // ReDimNet2 cosine distances: ~0.1-0.2 same speaker, ~0.5+ across
            // speakers (measured on 16 kHz test clips); 0.4 splits that margin.
            clustering_distance_threshold: 0.4,
            max_segments: 1000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeakerIdConfig {
    /// roster.json produced by offline-asr `enroll`; None disables name suggestions.
    pub roster_path: Option<PathBuf>,
    pub match_threshold: f32,
}

impl Default for SpeakerIdConfig {
    fn default() -> Self {
        Self {
            roster_path: None,
            match_threshold: 0.6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceModel {
    pub model_path: PathBuf,
    pub tokens_path: Option<PathBuf>,
    pub lexicon_path: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub name: String,
    pub language_code: String,
    pub sample_rate: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsConfig {
    pub default_voice: String,
    pub voices: std::collections::HashMap<String, VoiceModel>,
    pub provider: String,
    pub num_threads: usize,
    pub sample_rate: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind_address: "127.0.0.1:8081".parse().unwrap(),
            tts: TtsConfig {
                default_voice: "et-cv".to_string(),
                voices: {
                    let mut voices = std::collections::HashMap::new();
                    voices.insert("et-cv".to_string(), VoiceModel {
                        model_path: PathBuf::from("./models/tts/vits-coqui-et-cv/model.onnx"),
                        tokens_path: Some(PathBuf::from("./models/tts/vits-coqui-et-cv/tokens.txt")),
                        lexicon_path: None,
                        data_dir: None,
                        name: "Estonian (CommonVoice)".to_string(),
                        language_code: "et".to_string(),
                        sample_rate: Some(22050),
                    });
                    voices
                },
                provider: "cpu".to_string(),
                num_threads: 4,
                sample_rate: 22050,
            },
            asr: AsrConfig {
                default_language: "et".to_string(),
                models: {
                    let mut models = std::collections::HashMap::new();
                    models.insert("et".to_string(), LanguageModel {
                        model_path: PathBuf::from("./models/streaming-zipformer-large.et-en/encoder.onnx"),
                        tokens_path: Some(PathBuf::from("./models/streaming-zipformer-large.et-en/tokens.txt")),
                        bpe_path: None,
                        encoder_path: None,
                        decoder_path: None,
                        joiner_path: None,
                        name: "Estonian/English Zipformer".to_string(),
                        language_code: "et".to_string(),
                        model_type: ModelType::Transducer,
                        sample_rate: None,
                        pseudo_streaming: None,
                        punctuation: None,
                    });
                    // NeMo CTC streaming model for English (80ms latency)
                    models.insert("en".to_string(), LanguageModel {
                        model_path: PathBuf::from("./models/sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms/model.onnx"),
                        tokens_path: Some(PathBuf::from("./models/sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms/tokens.txt")),
                        bpe_path: None,
                        encoder_path: None,
                        decoder_path: None,
                        joiner_path: None,
                        name: "English NeMo Fast Conformer CTC".to_string(),
                        language_code: "en".to_string(),
                        model_type: ModelType::NemoCtc,
                        sample_rate: Some(16000),
                        pseudo_streaming: None,
                        punctuation: None,
                    });

                    // English Zipformer as alternative/fallback
                    models.insert("en_zipformer".to_string(), LanguageModel {
                        model_path: PathBuf::from("./models/streaming-zipformer-en-2023-06-26/encoder-epoch-99-avg-1-chunk-16-left-128.onnx"),
                        tokens_path: Some(PathBuf::from("./models/streaming-zipformer-en-2023-06-26/tokens.txt")),
                        bpe_path: Some(PathBuf::from("./models/streaming-zipformer-en-2023-06-26/bpe.model")),
                        encoder_path: None,
                        decoder_path: None,
                        joiner_path: None,
                        name: "English Zipformer".to_string(),
                        language_code: "en".to_string(),
                        model_type: ModelType::Transducer,
                        sample_rate: None,
                        pseudo_streaming: None,
                        punctuation: None,
                    });
                    // Russian T-One model temporarily disabled due to incompatibility with current sherpa-rs bindings
                    // The T-One CTC model requires t_one_ctc configuration which is not available in sherpa-rs
                    // models.insert("ru".to_string(), LanguageModel {
                    //     model_path: PathBuf::from("./models/sherpa-onnx-streaming-t-one-russian-2025-09-08/model.onnx"),
                    //     tokens_path: Some(PathBuf::from("./models/sherpa-onnx-streaming-t-one-russian-2025-09-08/tokens.txt")),
                    //     bpe_path: None,
                    //     name: "Russian T-One CTC".to_string(),
                    //     language_code: "ru".to_string(),
                    //     model_type: ModelType::Ctc,
                    //     sample_rate: Some(8000),
                    // });

                    // Whisper Large-v3 model for multi-language support
                    models.insert("whisper_large_v3".to_string(), LanguageModel {
                        model_path: PathBuf::from("./models/whisper-large-v3"),
                        tokens_path: Some(PathBuf::from("./models/whisper-large-v3/large-v3-tokens.txt")),
                        bpe_path: None,
                        encoder_path: Some(PathBuf::from("./models/whisper-large-v3/large-v3-encoder.onnx")),
                        decoder_path: Some(PathBuf::from("./models/whisper-large-v3/large-v3-decoder.onnx")),
                        joiner_path: None,
                        name: "Whisper Large-v3 (Multi-language)".to_string(),
                        language_code: "auto".to_string(), // Auto-detect language
                        model_type: ModelType::Whisper,
                        sample_rate: Some(16000),
                        pseudo_streaming: None,
                        punctuation: None,
                    });

                    // Whisper Turbo model for comparison
                    models.insert("whisper_turbo".to_string(), LanguageModel {
                        model_path: PathBuf::from("./models/whisper-turbo"),
                        tokens_path: Some(PathBuf::from("./models/whisper-turbo/turbo-tokens.txt")),
                        bpe_path: None,
                        encoder_path: Some(PathBuf::from("./models/whisper-turbo/turbo-encoder.onnx")),
                        decoder_path: Some(PathBuf::from("./models/whisper-turbo/turbo-decoder.onnx")),
                        joiner_path: None,
                        name: "Whisper Turbo (Multi-language)".to_string(),
                        language_code: "auto".to_string(), // Auto-detect language
                        model_type: ModelType::Whisper,
                        sample_rate: Some(16000),
                        pseudo_streaming: None,
                        punctuation: None,
                    });

                    // NVIDIA Parakeet TDT 0.6B v3 - 25 European languages
                    models.insert("parakeet_tdt_v3".to_string(), LanguageModel {
                        model_path: PathBuf::from("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx"),
                        tokens_path: Some(PathBuf::from("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/tokens.txt")),
                        bpe_path: None,
                        encoder_path: Some(PathBuf::from("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx")),
                        decoder_path: Some(PathBuf::from("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/decoder.int8.onnx")),
                        joiner_path: Some(PathBuf::from("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/joiner.int8.onnx")),
                        name: "Parakeet TDT v3 (25 European languages)".to_string(),
                        language_code: "auto".to_string(), // Auto-detect language
                        model_type: ModelType::NemoTransducer,
                        sample_rate: Some(16000),
                        pseudo_streaming: None,
                        punctuation: None,
                    });
                    models
                },
                provider: "cpu".to_string(),
                num_threads: 4,
                sample_rate: 16000,
                pseudo_streaming: Some(PseudoStreamingConfig::default()),
                punctuation: None,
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
            vad: VadConfig {
                enabled: true,
                model_path: PathBuf::from("./models/silero_vad.onnx"),
                threshold: 0.2,
                min_silence_duration: 0.5,
                min_speech_duration: 0.5,
                max_speech_duration: 20.0,
                window_size: 512,
                buffer_size_seconds: 30.0,
            },
            diarization: DiarizationConfig::default(),
            speaker_id: SpeakerIdConfig::default(),
        }
    }
}

#[allow(dead_code)]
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

}
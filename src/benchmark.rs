// Benchmarking module for comparing Whisper models performance
use crate::audio_utils::AudioConverter;
use crate::config::{Config, LanguageModel, ModelType};
use crate::asr::AsrService;
use anyhow::Result;
use std::path::Path;
use std::time::{Duration, Instant};
use tracing::{info, warn, error};

#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub model_name: String,
    pub audio_file: String,
    pub audio_duration_seconds: f64,
    pub processing_time_seconds: f64,
    pub rtf: f64, // Real-time factor: processing_time / audio_duration
    pub transcription: String,
    pub memory_usage_mb: Option<u64>,
    pub success: bool,
    pub error_message: Option<String>,
}

impl BenchmarkResult {
    pub fn print_summary(&self) {
        println!("=== Benchmark Result ===");
        println!("Model: {}", self.model_name);
        println!("Audio: {}", self.audio_file);
        println!("Duration: {:.2}s", self.audio_duration_seconds);
        println!("Processing Time: {:.2}s", self.processing_time_seconds);
        println!("RTF: {:.3}", self.rtf);
        println!("Success: {}", self.success);

        if let Some(error) = &self.error_message {
            println!("Error: {}", error);
        }

        if !self.transcription.is_empty() {
            println!("Transcription: {}", self.transcription);
        }

        if let Some(memory) = self.memory_usage_mb {
            println!("Memory Usage: {}MB", memory);
        }
        println!();
    }
}

pub struct WhisperBenchmark {
    config: Config,
    converter: AudioConverter,
}

impl WhisperBenchmark {
    pub fn new() -> Result<Self> {
        let config = Config::load()?;
        let converter = AudioConverter::new(16000); // Whisper standard sample rate

        Ok(Self {
            config,
            converter,
        })
    }

    /// Run benchmarks on both Whisper large-v3 and turbo models
    pub async fn run_comprehensive_benchmark(&self, audio_file_path: &Path) -> Result<Vec<BenchmarkResult>> {
        info!("Starting comprehensive Whisper benchmark with {}", audio_file_path.display());

        let mut results = Vec::new();

        // Test Whisper Large-v3
        if let Some(large_v3_model) = self.config.asr.models.get("whisper_large_v3") {
            info!("Benchmarking Whisper Large-v3...");
            match self.benchmark_model(large_v3_model, audio_file_path).await {
                Ok(result) => {
                    result.print_summary();
                    results.push(result);
                }
                Err(e) => {
                    error!("Failed to benchmark Whisper Large-v3: {}", e);
                    results.push(BenchmarkResult {
                        model_name: "Whisper Large-v3".to_string(),
                        audio_file: audio_file_path.display().to_string(),
                        audio_duration_seconds: 0.0,
                        processing_time_seconds: 0.0,
                        rtf: 0.0,
                        transcription: String::new(),
                        memory_usage_mb: None,
                        success: false,
                        error_message: Some(e.to_string()),
                    });
                }
            }
        } else {
            warn!("Whisper Large-v3 model not found in configuration");
        }

        // Test Whisper Turbo
        if let Some(turbo_model) = self.config.asr.models.get("whisper_turbo") {
            info!("Benchmarking Whisper Turbo...");
            match self.benchmark_model(turbo_model, audio_file_path).await {
                Ok(result) => {
                    result.print_summary();
                    results.push(result);
                }
                Err(e) => {
                    error!("Failed to benchmark Whisper Turbo: {}", e);
                    results.push(BenchmarkResult {
                        model_name: "Whisper Turbo".to_string(),
                        audio_file: audio_file_path.display().to_string(),
                        audio_duration_seconds: 0.0,
                        processing_time_seconds: 0.0,
                        rtf: 0.0,
                        transcription: String::new(),
                        memory_usage_mb: None,
                        success: false,
                        error_message: Some(e.to_string()),
                    });
                }
            }
        } else {
            warn!("Whisper Turbo model not found in configuration");
        }

        Ok(results)
    }

    /// Benchmark a single Whisper model
    async fn benchmark_model(&self, model: &LanguageModel, audio_file_path: &Path) -> Result<BenchmarkResult> {
        if model.model_type != ModelType::Whisper {
            anyhow::bail!("Model is not a Whisper model: {:?}", model.model_type);
        }

        // Load and convert audio file
        info!("Loading audio file: {}", audio_file_path.display());
        let start_load = Instant::now();

        // For now, we'll estimate audio duration by file size (rough approximation)
        // In a real implementation, we'd decode the audio to get exact duration
        let file_metadata = std::fs::metadata(audio_file_path)?;
        let estimated_duration = estimate_audio_duration(file_metadata.len());

        info!("Estimated audio duration: {:.2} seconds", estimated_duration);

        // Create offline recognizer
        let start_setup = Instant::now();
        let mut recognizer = crate::asr::AsrService::try_create_offline_whisper_recognizer(&self.config.asr, model)?;
        let setup_time = start_setup.elapsed();
        info!("Model setup time: {:.2}s", setup_time.as_secs_f64());

        // Convert audio file to proper format
        let wav_path = self.converter.convert_to_wav(audio_file_path)?;
        info!("Converted audio to WAV: {}", wav_path.display());

        // Load converted audio samples
        let (samples, sample_rate) = load_wav_samples(&wav_path)?;
        let actual_duration = samples.len() as f64 / sample_rate as f64;
        info!("Actual audio duration: {:.2} seconds", actual_duration);

        // Benchmark processing time
        let start_processing = Instant::now();
        let transcription = recognizer.process_audio_chunk(&samples, sample_rate)?;
        let processing_time = start_processing.elapsed();

        // Calculate RTF
        let rtf = processing_time.as_secs_f64() / actual_duration;

        // Cleanup
        let _ = std::fs::remove_file(&wav_path);

        Ok(BenchmarkResult {
            model_name: model.name.clone(),
            audio_file: audio_file_path.display().to_string(),
            audio_duration_seconds: actual_duration,
            processing_time_seconds: processing_time.as_secs_f64(),
            rtf,
            transcription,
            memory_usage_mb: None, // Could implement memory monitoring
            success: true,
            error_message: None,
        })
    }

    /// Print comparison summary of all benchmark results
    pub fn print_comparison(&self, results: &[BenchmarkResult]) {
        println!("=== BENCHMARK COMPARISON ===");
        println!("{:<20} | {:>8} | {:>12} | {:>8} | {:>10}",
                 "Model", "RTF", "Proc Time", "Success", "Audio Dur");
        println!("{:-<70}", "");

        for result in results {
            let success_str = if result.success { "✓" } else { "✗" };
            println!("{:<20} | {:>8.3} | {:>9.2}s | {:>8} | {:>7.1}s",
                     result.model_name,
                     result.rtf,
                     result.processing_time_seconds,
                     success_str,
                     result.audio_duration_seconds);
        }

        // Find best performing model
        if let Some(best) = results.iter()
            .filter(|r| r.success)
            .min_by(|a, b| a.rtf.partial_cmp(&b.rtf).unwrap_or(std::cmp::Ordering::Equal)) {
            println!();
            println!("🏆 Best RTF: {} with RTF = {:.3}", best.model_name, best.rtf);
        }

        println!();
    }
}

/// Estimate audio duration based on file size (rough approximation)
fn estimate_audio_duration(file_size_bytes: u64) -> f64 {
    // Rough estimate for FLAC: ~100KB per second for typical speech
    file_size_bytes as f64 / 100_000.0
}

/// Load WAV file samples using hound
fn load_wav_samples(wav_path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(wav_path)?;
    let spec = reader.spec();

    let samples: Result<Vec<f32>, _> = match spec.sample_format {
        hound::SampleFormat::Float => {
            reader.samples::<f32>().collect()
        }
        hound::SampleFormat::Int => {
            match spec.bits_per_sample {
                16 => {
                    reader.samples::<i16>()
                        .map(|s| s.map(|s| s as f32 / 32768.0))
                        .collect()
                }
                32 => {
                    reader.samples::<i32>()
                        .map(|s| s.map(|s| s as f32 / 2147483648.0))
                        .collect()
                }
                _ => anyhow::bail!("Unsupported bit depth: {}", spec.bits_per_sample),
            }
        }
    };

    Ok((samples?, spec.sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_duration_estimation() {
        let duration = estimate_audio_duration(1_000_000); // 1MB
        assert!((duration - 10.0).abs() < 1.0); // Should be ~10 seconds
    }

    #[tokio::test]
    async fn test_benchmark_creation() {
        // This test may fail if configuration is not available
        if let Ok(benchmark) = WhisperBenchmark::new() {
            assert!(benchmark.config.asr.models.len() > 0);
        }
    }
}
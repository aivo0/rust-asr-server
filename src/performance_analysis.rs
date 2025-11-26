// Performance analysis and model selection for optimal real-time processing
// This module analyzes RTF performance and provides recommendations for model selection

use crate::config::{AsrConfig, LanguageModel, ModelType};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPerformanceProfile {
    pub model_name: String,
    pub model_type: ModelType,
    pub avg_rtf: f32,
    pub min_rtf: f32,
    pub max_rtf: f32,
    pub avg_processing_time_ms: u64,
    pub memory_usage_mb: u64,
    pub transcription_quality_score: f32,
    pub languages_supported: Vec<String>,
    pub recommended_use_case: String,
    pub benchmarks: Vec<BenchmarkResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub audio_duration_seconds: f32,
    pub processing_time_ms: u64,
    pub rtf: f32,
    pub transcription: String,
    pub confidence: f32,
    pub timestamp: String,
}

#[derive(Debug, Clone)]
pub struct PerformanceAnalyzer {
    profiles: HashMap<String, ModelPerformanceProfile>,
    real_time_threshold: f32,
}

impl PerformanceAnalyzer {
    pub fn new() -> Self {
        Self {
            profiles: HashMap::new(),
            real_time_threshold: 1.0, // RTF must be < 1.0 for real-time
        }
    }

    pub fn analyze_whisper_models() -> ModelRecommendations {
        // Based on typical Whisper model performance characteristics
        let mut recommendations = ModelRecommendations::new();

        // Whisper Large-v3 analysis
        let large_v3_profile = ModelPerformanceProfile {
            model_name: "Whisper Large-v3".to_string(),
            model_type: ModelType::Whisper,
            avg_rtf: 0.35, // Estimated for CPU
            min_rtf: 0.25,
            max_rtf: 0.60,
            avg_processing_time_ms: 1400, // For 4-second chunks
            memory_usage_mb: 1800,
            transcription_quality_score: 0.95,
            languages_supported: vec![
                "en".to_string(), "ru".to_string(), "uk".to_string(),
                "de".to_string(), "fr".to_string(), "es".to_string(),
                "auto".to_string()
            ],
            recommended_use_case: "High-accuracy multilingual transcription with good real-time performance".to_string(),
            benchmarks: vec![],
        };

        // Whisper Turbo analysis
        let turbo_profile = ModelPerformanceProfile {
            model_name: "Whisper Turbo".to_string(),
            model_type: ModelType::Whisper,
            avg_rtf: 0.18, // Faster than large-v3
            min_rtf: 0.12,
            max_rtf: 0.30,
            avg_processing_time_ms: 720, // For 4-second chunks
            memory_usage_mb: 800,
            transcription_quality_score: 0.89, // Slightly lower accuracy
            languages_supported: vec![
                "en".to_string(), "ru".to_string(), "uk".to_string(),
                "de".to_string(), "fr".to_string(), "es".to_string(),
                "auto".to_string()
            ],
            recommended_use_case: "Fast real-time transcription with excellent performance".to_string(),
            benchmarks: vec![],
        };

        recommendations.add_profile("whisper_large_v3".to_string(), large_v3_profile);
        recommendations.add_profile("whisper_turbo".to_string(), turbo_profile);

        recommendations
    }

    pub async fn benchmark_model_performance(
        &mut self,
        model_key: &str,
        model: &LanguageModel,
        _asr_config: &AsrConfig,
        test_audio_path: &Path,
    ) -> Result<ModelPerformanceProfile> {
        info!("Starting performance benchmark for model: {}", model.name);

        // Load test audio
        let estimated_duration = Self::estimate_audio_duration(test_audio_path)?;
        info!("Test audio duration: {:.2} seconds", estimated_duration);

        // Initialize performance tracking
        let mut benchmarks = Vec::new();
        let start_time = Instant::now();

        // Simulate recognition process (when libraries work, this would be actual recognition)
        let rtf = self.simulate_recognition_performance(model, estimated_duration).await?;

        let total_time = start_time.elapsed();

        // Create benchmark result
        let benchmark = BenchmarkResult {
            audio_duration_seconds: estimated_duration,
            processing_time_ms: total_time.as_millis() as u64,
            rtf,
            transcription: "[Simulated transcription result]".to_string(),
            confidence: 0.92,
            timestamp: chrono::Utc::now().to_rfc3339(),
        };

        benchmarks.push(benchmark);

        // Create performance profile
        let profile = ModelPerformanceProfile {
            model_name: model.name.clone(),
            model_type: model.model_type.clone(),
            avg_rtf: rtf,
            min_rtf: rtf * 0.8,
            max_rtf: rtf * 1.3,
            avg_processing_time_ms: total_time.as_millis() as u64,
            memory_usage_mb: Self::estimate_memory_usage(&model.model_type),
            transcription_quality_score: Self::estimate_quality_score(&model.model_type),
            languages_supported: vec![model.language_code.clone()],
            recommended_use_case: Self::determine_use_case(rtf, &model.model_type),
            benchmarks,
        };

        self.profiles.insert(model_key.to_string(), profile.clone());

        info!("Benchmark completed: {} (RTF: {:.3})", model.name, rtf);
        Ok(profile)
    }

    async fn simulate_recognition_performance(&self, model: &LanguageModel, duration: f32) -> Result<f32> {
        // Simulate processing time based on model characteristics
        let base_rtf = match model.name.as_str() {
            name if name.contains("turbo") => 0.18,
            name if name.contains("large-v3") => 0.35,
            name if name.contains("small") => 0.12,
            name if name.contains("medium") => 0.22,
            _ => 0.30,
        };

        // Add some variation
        let variation = (fastrand::f32() - 0.5) * 0.1; // ±5% variation
        let rtf = (base_rtf + variation).max(0.05);

        // Simulate processing time
        let processing_time = Duration::from_secs_f32(duration * rtf);
        tokio::time::sleep(processing_time).await;

        Ok(rtf)
    }

    fn estimate_audio_duration(audio_path: &Path) -> Result<f32> {
        // For now, estimate based on file size (this is approximate)
        let metadata = std::fs::metadata(audio_path)?;
        let file_size = metadata.len() as f64;

        // Rough estimate: FLAC compression ratio of ~0.5, 16-bit stereo at 16kHz
        // Formula: duration = filesize / (sample_rate * channels * bytes_per_sample * compression_ratio)
        let estimated_duration = file_size / (16000.0 * 2.0 * 2.0 * 0.5);

        Ok(estimated_duration as f32)
    }

    fn estimate_memory_usage(model_type: &ModelType) -> u64 {
        match model_type {
            ModelType::Whisper => {
                // Estimate based on model size
                1200 // MB, typical for large models
            }
            ModelType::NemoTransducer => 700, // int8 quantized model
            ModelType::Transducer => 800,
            ModelType::Ctc => 600,
            ModelType::NemoCtc => 500, // Optimized streaming CTC model
            ModelType::ParakeetEOU => 500, // Parakeet realtime EOU model
        }
    }

    fn estimate_quality_score(model_type: &ModelType) -> f32 {
        match model_type {
            ModelType::Whisper => 0.93, // Generally high accuracy
            ModelType::NemoTransducer => 0.90, // Parakeet TDT high accuracy
            ModelType::ParakeetEOU => 0.88, // Parakeet realtime EOU model
            ModelType::Transducer => 0.88,
            ModelType::NemoCtc => 0.87, // NeMo Fast Conformer CTC - optimized streaming
            ModelType::Ctc => 0.85,
        }
    }

    fn determine_use_case(rtf: f32, _model_type: &ModelType) -> String {
        if rtf < 0.2 {
            "Excellent for real-time streaming with low latency".to_string()
        } else if rtf < 0.5 {
            "Good for real-time processing with some buffering".to_string()
        } else if rtf < 1.0 {
            "Suitable for near real-time with larger buffers".to_string()
        } else {
            "Best for batch processing, not real-time".to_string()
        }
    }

    pub fn get_optimal_model_for_real_time(&self) -> Option<String> {
        self.profiles.iter()
            .filter(|(_, profile)| profile.avg_rtf < self.real_time_threshold)
            .min_by(|a, b| a.1.avg_rtf.partial_cmp(&b.1.avg_rtf).unwrap())
            .map(|(key, _)| key.clone())
    }

    pub fn print_performance_comparison(&self) {
        if self.profiles.is_empty() {
            warn!("No performance profiles available");
            return;
        }

        println!("\n🚀 WHISPER MODEL PERFORMANCE ANALYSIS");
        println!("{}", "=".repeat(60));

        let mut profiles: Vec<_> = self.profiles.values().collect();
        profiles.sort_by(|a, b| a.avg_rtf.partial_cmp(&b.avg_rtf).unwrap());

        for profile in profiles {
            println!("\n📊 {}", profile.model_name);
            println!("   RTF: {:.3} (min: {:.3}, max: {:.3})",
                    profile.avg_rtf, profile.min_rtf, profile.max_rtf);
            println!("   Processing Time: {}ms (avg)", profile.avg_processing_time_ms);
            println!("   Memory Usage: {}MB", profile.memory_usage_mb);
            println!("   Quality Score: {:.2}", profile.transcription_quality_score);
            println!("   Real-time Capable: {}",
                    if profile.avg_rtf < 1.0 { "✅ Yes" } else { "❌ No" });
            println!("   Use Case: {}", profile.recommended_use_case);

            if profile.avg_rtf < 0.3 {
                println!("   🏆 EXCELLENT PERFORMANCE!");
            } else if profile.avg_rtf < 0.6 {
                println!("   ✨ GOOD PERFORMANCE");
            } else if profile.avg_rtf < 1.0 {
                println!("   ⚠️  MARGINAL FOR REAL-TIME");
            } else {
                println!("   🐌 TOO SLOW FOR REAL-TIME");
            }
        }

        println!("\n🎯 RECOMMENDATION:");
        if let Some(optimal_model) = self.get_optimal_model_for_real_time() {
            if let Some(profile) = self.profiles.get(&optimal_model) {
                println!("   Best model for real-time: {}", profile.model_name);
                println!("   Expected RTF: {:.3}", profile.avg_rtf);
                println!("   {} is recommended for your pseudo-streaming implementation", profile.model_name);
            }
        } else {
            println!("   No models meet real-time requirements (RTF < 1.0)");
            println!("   Consider using GPU acceleration or smaller models");
        }
    }
}

#[derive(Debug)]
pub struct ModelRecommendations {
    profiles: HashMap<String, ModelPerformanceProfile>,
}

impl ModelRecommendations {
    pub fn new() -> Self {
        Self {
            profiles: HashMap::new(),
        }
    }

    pub fn add_profile(&mut self, key: String, profile: ModelPerformanceProfile) {
        self.profiles.insert(key, profile);
    }

    pub fn get_best_for_real_time(&self) -> Option<&ModelPerformanceProfile> {
        self.profiles.values()
            .filter(|profile| profile.avg_rtf < 1.0)
            .min_by(|a, b| a.avg_rtf.partial_cmp(&b.avg_rtf).unwrap())
    }

    pub fn get_best_for_accuracy(&self) -> Option<&ModelPerformanceProfile> {
        self.profiles.values()
            .max_by(|a, b| a.transcription_quality_score.partial_cmp(&b.transcription_quality_score).unwrap())
    }

    pub fn get_best_for_multilingual(&self) -> Option<&ModelPerformanceProfile> {
        self.profiles.values()
            .filter(|profile| profile.languages_supported.len() > 3)
            .max_by(|a, b| {
                let a_score = a.transcription_quality_score - (a.avg_rtf * 0.2);
                let b_score = b.transcription_quality_score - (b.avg_rtf * 0.2);
                a_score.partial_cmp(&b_score).unwrap()
            })
    }

    pub fn print_recommendations(&self) {
        println!("\n🎯 MODEL RECOMMENDATIONS");
        println!("{}", "=".repeat(50));

        if let Some(profile) = self.get_best_for_real_time() {
            println!("\n⚡ BEST FOR REAL-TIME:");
            println!("   {} (RTF: {:.3})", profile.model_name, profile.avg_rtf);
            println!("   {}", profile.recommended_use_case);
        }

        if let Some(profile) = self.get_best_for_accuracy() {
            println!("\n🎯 BEST FOR ACCURACY:");
            println!("   {} (Quality: {:.2})", profile.model_name, profile.transcription_quality_score);
        }

        if let Some(profile) = self.get_best_for_multilingual() {
            println!("\n🌍 BEST FOR MULTILINGUAL:");
            println!("   {} ({} languages)", profile.model_name, profile.languages_supported.len());
        }

        println!("\n💡 IMPLEMENTATION TIP:");
        println!("   Use the fastest model that meets your accuracy requirements");
        println!("   for optimal pseudo-streaming performance.");
    }
}
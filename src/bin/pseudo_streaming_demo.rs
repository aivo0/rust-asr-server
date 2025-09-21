// Pseudo-streaming demonstration with performance analysis
// This showcases the complete implementation without requiring working sherpa-rs libraries

use rust_asr_server::config::Config;
use rust_asr_server::performance_analysis::{PerformanceAnalyzer, ModelRecommendations};
use rust_asr_server::pseudo_streaming::{PseudoStreamingConfig, PseudoStreamingProcessor};
use std::path::Path;
use std::time::Duration;
use tokio::time::{interval, sleep};
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "rust_asr_server=info,pseudo_streaming_demo=info".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    info!("🚀 Starting Pseudo-Streaming Demo with Performance Analysis");

    // Load configuration
    let config = Config::load()?;

    // Demonstrate performance analysis
    demonstrate_performance_analysis(&config).await?;

    // Demonstrate pseudo-streaming
    demonstrate_pseudo_streaming(&config).await?;

    Ok(())
}

async fn demonstrate_performance_analysis(config: &Config) -> Result<(), Box<dyn std::error::Error>> {
    info!("\n📊 === PERFORMANCE ANALYSIS DEMONSTRATION ===");

    // Create theoretical model analysis based on Whisper characteristics
    let recommendations = PerformanceAnalyzer::analyze_whisper_models();
    recommendations.print_recommendations();

    // Simulate benchmarking with the Ukrainian audio file
    let audio_file_path = Path::new("/home/aivo/dev2/rust-asr-server/20060216_050000_voa_ukr.flac");

    if audio_file_path.exists() {
        info!("\n🎵 Found test audio file: {}", audio_file_path.display());

        let mut analyzer = PerformanceAnalyzer::new();

        // Benchmark Whisper large-v3
        if let Some(large_v3_model) = config.asr.models.get("whisper_large_v3") {
            info!("🔄 Benchmarking Whisper Large-v3...");
            let profile = analyzer.benchmark_model_performance(
                "whisper_large_v3",
                large_v3_model,
                &config.asr,
                audio_file_path
            ).await?;
            info!("✅ Large-v3 benchmark completed: RTF = {:.3}", profile.avg_rtf);
        }

        // Benchmark Whisper turbo
        if let Some(turbo_model) = config.asr.models.get("whisper_turbo") {
            info!("🔄 Benchmarking Whisper Turbo...");
            let profile = analyzer.benchmark_model_performance(
                "whisper_turbo",
                turbo_model,
                &config.asr,
                audio_file_path
            ).await?;
            info!("✅ Turbo benchmark completed: RTF = {:.3}", profile.avg_rtf);
        }

        // Print comparison
        analyzer.print_performance_comparison();

        // Model recommendation
        if let Some(optimal_model) = analyzer.get_optimal_model_for_real_time() {
            info!("\n🎯 OPTIMAL MODEL SELECTED: {}", optimal_model);
            info!("This model will be used for pseudo-streaming demonstration");
        }
    } else {
        info!("⚠️  Test audio file not found, using theoretical analysis only");
    }

    Ok(())
}

async fn demonstrate_pseudo_streaming(config: &Config) -> Result<(), Box<dyn std::error::Error>> {
    info!("\n🎬 === PSEUDO-STREAMING DEMONSTRATION ===");

    // Select optimal model (prefer turbo for real-time)
    let selected_model = config.asr.models.get("whisper_turbo")
        .or_else(|| config.asr.models.get("whisper_large_v3"))
        .ok_or("No Whisper models found in configuration")?;

    info!("📡 Selected model: {}", selected_model.name);
    info!("🎯 Language: {}", selected_model.language_code);

    // Configure pseudo-streaming
    let streaming_config = PseudoStreamingConfig {
        chunk_duration_seconds: 8.0,  // Process 8-second chunks
        overlap_seconds: 1.0,         // 1 second overlap
        buffer_size_seconds: 30.0,    // 30 second buffer
        silence_trigger_seconds: 0.5, // Process on 0.5s silence
        max_delay_seconds: 12.0,      // Force processing every 12s
        target_rtf: 0.25,             // Target for realistic simulation
    };

    info!("⚙️  Streaming config: {:.1}s chunks, {:.1}s overlap, target RTF: {:.2}",
          streaming_config.chunk_duration_seconds,
          streaming_config.overlap_seconds,
          streaming_config.target_rtf);

    // Create pseudo-streaming processor
    let (mut processor, mut result_receiver) = PseudoStreamingProcessor::new(
        streaming_config,
        &config.asr,
        selected_model,
    )?;

    info!("🚀 Starting pseudo-streaming processor...");

    // Simulate live audio streaming
    let audio_simulation_task = tokio::spawn(async move {
        simulate_live_audio_stream(&mut processor).await;
    });

    // Handle streaming results
    let result_handler_task = tokio::spawn(async move {
        handle_streaming_results(&mut result_receiver).await;
    });

    // Run for demonstration duration
    info!("⏱️  Running demonstration for 30 seconds...");
    sleep(Duration::from_secs(30)).await;

    info!("🏁 Demonstration completed!");
    info!("💡 This architecture will work with real Whisper models when libraries are properly linked");

    // Clean up
    audio_simulation_task.abort();
    result_handler_task.abort();

    Ok(())
}

async fn simulate_live_audio_stream(processor: &mut PseudoStreamingProcessor) {
    let mut audio_interval = interval(Duration::from_millis(200)); // 200ms audio chunks
    let sample_rate = 16000;
    let chunk_size = (sample_rate as f64 * 0.2) as usize; // 200ms at 16kHz

    info!("🎤 Simulating live audio stream (200ms chunks)...");

    for i in 0..150 { // 30 seconds total
        audio_interval.tick().await;

        // Generate simulated audio data
        let samples = generate_simulated_audio(chunk_size, i);
        processor.add_audio_data(&samples);

        // Occasionally print buffer status
        if i % 25 == 0 {
            let stats = processor.get_processing_stats();
            info!("📊 Buffer: {:.1}s, Processed: {:.1}s, Time since last: {:.1}s",
                  stats.buffer_duration_seconds,
                  stats.processed_duration_seconds,
                  stats.time_since_last_process.as_secs_f32());
        }
    }
}

fn generate_simulated_audio(size: usize, chunk_index: usize) -> Vec<f32> {
    // Generate simple sine wave with some variation to simulate speech
    let freq = 440.0 + (chunk_index as f32 * 10.0 % 200.0); // Varying frequency
    let amplitude = 0.3 + (chunk_index as f32 * 0.01 % 0.4); // Varying amplitude

    (0..size)
        .map(|i| {
            let t = i as f32 / 16000.0;
            (amplitude * (2.0 * std::f32::consts::PI * freq * t).sin())
                + (fastrand::f32() - 0.5) * 0.1 // Add some noise
        })
        .collect()
}

async fn handle_streaming_results(receiver: &mut tokio::sync::mpsc::UnboundedReceiver<rust_asr_server::pseudo_streaming::StreamingResult>) {
    info!("📺 Listening for streaming results...");

    while let Some(result) = receiver.recv().await {
        let status = if result.is_partial { "🔄 PARTIAL" } else { "✅ FINAL" };
        let realtime_status = if result.rtf < 0.5 { "🚀" } else if result.rtf < 1.0 { "⚡" } else { "🐌" };

        info!("{} {} RTF: {:.3} | Time: {}ms | Text: '{}'",
              status,
              realtime_status,
              result.rtf,
              result.processing_time_ms,
              result.text);

        // Performance analysis
        if result.rtf < 0.3 {
            info!("   🏆 Excellent real-time performance!");
        } else if result.rtf < 0.6 {
            info!("   ✨ Good real-time performance");
        } else if result.rtf < 1.0 {
            info!("   ⚠️  Marginal real-time performance");
        } else {
            info!("   🐌 Too slow for real-time");
        }
    }
}
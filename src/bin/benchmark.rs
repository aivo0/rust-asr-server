// Whisper model benchmarking binary
use rust_asr_server::benchmark::WhisperBenchmark;
use std::path::Path;
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "rust_asr_server=info,benchmark=info".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    // Get audio file path from command line or use default
    let audio_file_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/home/aivo/dev2/rust-asr-server/20060216_050000_voa_ukr.flac".to_string());

    let audio_path = Path::new(&audio_file_path);

    if !audio_path.exists() {
        eprintln!("Error: Audio file not found: {}", audio_file_path);
        eprintln!("Usage: cargo run --bin benchmark [audio_file_path]");
        std::process::exit(1);
    }

    info!("Starting Whisper benchmark with audio file: {}", audio_path.display());

    // Create benchmark
    let benchmark = WhisperBenchmark::new()?;

    // Run comprehensive benchmark
    let results = benchmark.run_comprehensive_benchmark(audio_path).await?;

    // Print final comparison
    benchmark.print_comparison(&results);

    // Print detailed results
    println!("=== DETAILED RESULTS ===");
    for result in &results {
        if result.success && !result.transcription.is_empty() {
            println!("Model: {}", result.model_name);
            println!("Transcription: {}", result.transcription);
            println!();
        }
    }

    // Determine recommendation
    if let Some(best) = results.iter()
        .filter(|r| r.success)
        .min_by(|a, b| a.rtf.partial_cmp(&b.rtf).unwrap_or(std::cmp::Ordering::Equal)) {

        println!("📊 RECOMMENDATION:");
        if best.rtf < 1.0 {
            println!("✅ {} is recommended for real-time processing (RTF = {:.3})", best.model_name, best.rtf);
        } else {
            println!("⚠️  {} is fastest but may not achieve real-time (RTF = {:.3})", best.model_name, best.rtf);
        }

        if best.rtf < 0.5 {
            println!("🚀 Excellent performance! This model can handle real-time processing with headroom.");
        } else if best.rtf < 1.0 {
            println!("✨ Good performance for real-time processing.");
        } else {
            println!("💡 Consider using smaller model variants or running on GPU for better performance.");
        }
    }

    Ok(())
}
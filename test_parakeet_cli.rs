use rust_asr_server::asr::AsrService;
use rust_asr_server::config::Config;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    println!("Loading config...");
    let config = Config::load()?;

    println!("Creating ASR service...");
    let asr_service = AsrService::new(&config).await?;

    println!("\nAvailable offline models:");
    for model in asr_service.get_available_offline_models() {
        println!("  - {}", model);
    }

    // Load test audio
    println!("\nLoading test audio...");
    let audio_path = "models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/test_wavs/en.wav";
    let mut reader = hound::WavReader::open(audio_path)?;
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect();

    println!("Audio loaded: {} samples", samples.len());

    // Transcribe with Parakeet
    println!("\nTranscribing with Parakeet...");
    let start = std::time::Instant::now();
    let text = asr_service.transcribe_offline(samples, "parakeet_tdt_v3", None).await?;
    let duration = start.elapsed();

    println!("\n=== RESULTS ===");
    println!("Transcription: {}", text);
    println!("Time taken: {:.2}s", duration.as_secs_f64());

    Ok(())
}

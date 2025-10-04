use rust_asr_server::asr::AsrService;
use rust_asr_server::config::Config;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    println!("Testing Whisper Turbo via Rust sherpa-rs bindings...");

    // Load config
    let config = Config::default();

    // Create ASR service
    let asr_service = AsrService::new(&config).await?;

    // Test getting available offline models
    let offline_models = asr_service.get_available_offline_models();
    println!("Available offline models: {:?}", offline_models);

    // Create some test audio samples (1 second of silence)
    let sample_rate = 16000;
    let samples = vec![0.0f32; sample_rate]; // 1 second of silence

    println!("Testing offline transcription with {} samples...", samples.len());

    // Test offline transcription
    match asr_service.transcribe_offline(samples, "whisper_turbo", None).await {
        Ok(text) => {
            println!("✅ Transcription successful!");
            println!("Result: '{}'", text);
        }
        Err(e) => {
            println!("❌ Transcription failed: {}", e);
            return Err(e);
        }
    }

    println!("Test completed successfully!");
    Ok(())
}
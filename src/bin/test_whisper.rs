// Simple test to verify Whisper model loading
use rust_asr_server::config::Config;
use rust_asr_server::asr::AsrService;
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "rust_asr_server=info".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    info!("Testing Whisper model creation...");

    // Load configuration
    let config = Config::load()?;

    // Try to create Whisper Large-v3 recognizer
    if let Some(model) = config.asr.models.get("whisper_large_v3") {
        info!("Found Whisper Large-v3 model: {}", model.name);
        info!("Model path: {:?}", model.model_path);
        info!("Encoder path: {:?}", model.encoder_path);
        info!("Decoder path: {:?}", model.decoder_path);
        info!("Tokens path: {:?}", model.tokens_path);

        // Check if files exist
        if let Some(encoder_path) = &model.encoder_path {
            if encoder_path.exists() {
                info!("✓ Encoder file exists: {}", encoder_path.display());
            } else {
                info!("✗ Encoder file missing: {}", encoder_path.display());
            }
        }

        if let Some(decoder_path) = &model.decoder_path {
            if decoder_path.exists() {
                info!("✓ Decoder file exists: {}", decoder_path.display());
            } else {
                info!("✗ Decoder file missing: {}", decoder_path.display());
            }
        }

        if let Some(tokens_path) = &model.tokens_path {
            if tokens_path.exists() {
                info!("✓ Tokens file exists: {}", tokens_path.display());
            } else {
                info!("✗ Tokens file missing: {}", tokens_path.display());
            }
        }

        // Try to create the recognizer
        info!("Attempting to create Whisper recognizer...");
        match AsrService::try_create_offline_whisper_recognizer(&config.asr, model) {
            Ok(_recognizer) => {
                info!("✅ Successfully created Whisper recognizer!");
            }
            Err(e) => {
                info!("❌ Failed to create Whisper recognizer: {}", e);
            }
        }
    } else {
        info!("❌ Whisper Large-v3 model not found in configuration");
    }

    info!("Test completed.");
    Ok(())
}
// Direct transcription of Opus file using sherpa-rs Whisper
use sherpa_rs::{
    read_audio_file,
    whisper::{WhisperConfig, WhisperRecognizer},
};
use std::fs;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let audio_path = "/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.wav";

    println!("🎵 Transcribing: {}", audio_path);

    // Read audio file
    let (samples, sample_rate) = read_audio_file(audio_path)?;
    println!("📊 Audio: {} samples at {} Hz ({:.1} seconds)",
             samples.len(), sample_rate, samples.len() as f32 / sample_rate as f32);

    assert_eq!(sample_rate, 16000, "Sample rate must be 16000");

    // Note: Whisper in sherpa-onnx only processes first 30 seconds
    println!("⚠️  Note: sherpa-onnx Whisper processes only first 30 seconds");

    // Test Whisper Large-v3
    transcribe_with_model(
        "Whisper Large-v3",
        "models/whisper-large-v3/large-v3-encoder.onnx",
        "models/whisper-large-v3/large-v3-decoder.onnx",
        "models/whisper-large-v3/large-v3-tokens.txt",
        &samples,
        sample_rate
    )?;

    // Test Whisper Turbo
    transcribe_with_model(
        "Whisper Turbo",
        "models/whisper-turbo/turbo-encoder.onnx",
        "models/whisper-turbo/turbo-decoder.onnx",
        "models/whisper-turbo/turbo-tokens.txt",
        &samples,
        sample_rate
    )?;

    Ok(())
}

fn transcribe_with_model(
    model_name: &str,
    encoder_path: &str,
    decoder_path: &str,
    tokens_path: &str,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n🔄 Testing {}...", model_name);

    // Check if files exist
    if !std::path::Path::new(encoder_path).exists() {
        println!("❌ Encoder not found: {}", encoder_path);
        return Ok(());
    }
    if !std::path::Path::new(decoder_path).exists() {
        println!("❌ Decoder not found: {}", decoder_path);
        return Ok(());
    }
    if !std::path::Path::new(tokens_path).exists() {
        println!("❌ Tokens not found: {}", tokens_path);
        return Ok(());
    }

    let config = WhisperConfig {
        encoder: encoder_path.into(),
        decoder: decoder_path.into(),
        tokens: tokens_path.into(),
        language: "en".into(),
        provider: Some("cpu".into()),
        num_threads: Some(4),
        bpe_vocab: None,
        ..Default::default()
    };

    println!("🔧 Creating {} recognizer...", model_name);
    let mut recognizer = match WhisperRecognizer::new(config) {
        Ok(r) => {
            println!("✅ Recognizer created successfully");
            r
        }
        Err(e) => {
            println!("❌ Failed to create recognizer: {}", e);
            return Ok(());
        }
    };

    println!("🎙️  Starting transcription...");
    let start_time = Instant::now();

    let result = recognizer.transcribe(sample_rate, samples);

    let processing_time = start_time.elapsed();
    let duration = (samples.len() as f32 / sample_rate as f32).min(30.0); // Max 30s processed
    let rtf = processing_time.as_secs_f32() / duration;

    println!("✅ Transcription completed!");
    println!("⚡ Processing time: {:.2}s", processing_time.as_secs_f32());
    println!("📊 RTF: {:.3} (for {:.1}s audio)", rtf, duration);
    println!("📝 Transcription: {}", result.text);

    // Save to file
    let output_filename = format!(
        "0NdjvN3COzg.en.OS_{}.txt",
        model_name.to_lowercase().replace(" ", "_").replace("-", "_")
    );

    let content = format!(
r#"# Transcription by {}
# Generated on: {}
# Audio file: /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.opus (converted to WAV)
# Processed duration: {:.1} seconds (first 30s only due to sherpa-onnx limitation)
# Processing time: {:.2}s
# RTF: {:.3}
# Model performance: {}

{}"#,
        model_name,
        chrono::Utc::now().format("%Y-%m-%d %H:%M:%S UTC"),
        duration,
        processing_time.as_secs_f32(),
        rtf,
        if rtf < 0.3 { "🚀 Excellent for real-time!" }
        else if rtf < 0.6 { "✅ Good for real-time" }
        else if rtf < 1.0 { "⚠️  Marginal for real-time" }
        else { "🐌 Too slow for real-time" },
        result.text
    );

    fs::write(&output_filename, content)?;
    println!("💾 Saved to: {}", output_filename);

    Ok(())
}
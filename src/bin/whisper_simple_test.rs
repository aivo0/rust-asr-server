// Simple Whisper test following sherpa-rs example pattern
use sherpa_rs::{
    read_audio_file,
    whisper::{WhisperConfig, WhisperRecognizer},
};
use std::fs;
use std::time::Instant;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let audio_file_path = "/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.wav";

    println!("🎵 Testing Whisper with: {}", audio_file_path);

    // Check if WAV file exists
    if !Path::new(audio_file_path).exists() {
        eprintln!("❌ WAV file not found. Please convert first:");
        eprintln!("ffmpeg -i \"/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.opus\" -ar 16000 -ac 1 \"/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.wav\"");
        return Err("WAV file not found".into());
    }

    // Try to read audio file using sherpa-rs built-in function
    println!("📖 Reading WAV file...");
    let (samples, sample_rate) = match read_audio_file(audio_file_path) {
        Ok((s, sr)) => {
            println!("✅ Audio loaded: {} samples at {} Hz", s.len(), sr);
            (s, sr)
        }
        Err(e) => {
            eprintln!("❌ Failed to read audio file: {}", e);
            return Err(e.into());
        }
    };

    // Ensure sample rate is 16000 as required
    if sample_rate != 16000 {
        eprintln!("❌ Sample rate must be 16000, got {}", sample_rate);
        return Err("Invalid sample rate".into());
    }

    let duration = samples.len() as f32 / sample_rate as f32;
    println!("⏱️  Audio duration: {:.2} seconds", duration);

    // Test with Whisper Large-v3
    test_whisper_model(
        "Whisper Large-v3",
        "models/whisper-large-v3/large-v3-encoder.onnx",
        "models/whisper-large-v3/large-v3-decoder.onnx",
        "models/whisper-large-v3/large-v3-tokens.txt",
        &samples,
        sample_rate,
        &audio_file_path
    )?;

    // Test with Whisper Turbo
    test_whisper_model(
        "Whisper Turbo",
        "models/whisper-turbo/turbo-encoder.onnx",
        "models/whisper-turbo/turbo-decoder.onnx",
        "models/whisper-turbo/turbo-tokens.txt",
        &samples,
        sample_rate,
        &audio_file_path
    )?;

    Ok(())
}

fn test_whisper_model(
    model_name: &str,
    encoder_path: &str,
    decoder_path: &str,
    tokens_path: &str,
    samples: &[f32],
    sample_rate: u32,
    audio_file_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n🔄 Testing {}...", model_name);

    // Check if model files exist
    if !std::path::Path::new(encoder_path).exists() {
        eprintln!("❌ Encoder not found: {}", encoder_path);
        return Err(format!("Encoder not found: {}", encoder_path).into());
    }
    if !std::path::Path::new(decoder_path).exists() {
        eprintln!("❌ Decoder not found: {}", decoder_path);
        return Err(format!("Decoder not found: {}", decoder_path).into());
    }
    if !std::path::Path::new(tokens_path).exists() {
        eprintln!("❌ Tokens not found: {}", tokens_path);
        return Err(format!("Tokens not found: {}", tokens_path).into());
    }

    println!("✅ Model files found");

    // Create Whisper config following the example pattern
    let config = WhisperConfig {
        encoder: encoder_path.into(),
        decoder: decoder_path.into(),
        tokens: tokens_path.into(),
        language: "en".into(),
        ..Default::default()
    };

    println!("🔧 Creating recognizer...");
    let mut recognizer = match WhisperRecognizer::new(config) {
        Ok(r) => {
            println!("✅ Recognizer created successfully");
            r
        }
        Err(e) => {
            eprintln!("❌ Failed to create recognizer: {}", e);
            return Err(e.into());
        }
    };

    println!("🎙️  Starting transcription...");
    let start_time = Instant::now();

    let result = recognizer.transcribe(sample_rate, samples);

    let processing_time = start_time.elapsed();
    let duration = samples.len() as f32 / sample_rate as f32;
    let rtf = processing_time.as_secs_f32() / duration;

    println!("✅ Transcription completed!");
    println!("⚡ Processing time: {:.2}s", processing_time.as_secs_f32());
    println!("📊 RTF: {:.3}", rtf);
    println!("📝 Transcription: {}", result.text);

    // Save transcription to file in same folder as audio
    let audio_path = std::path::Path::new(audio_file_path);
    let output_filename = format!(
        "{}_{}.txt",
        audio_path.file_stem().unwrap().to_str().unwrap(),
        model_name.to_lowercase().replace(" ", "_").replace("-", "_")
    );
    let output_path = audio_path.parent().unwrap().join(&output_filename);

    let content = format!(
r#"# Transcription by {}
# Generated on: {}
# Audio file: {}
# Processing time: {:.2}s
# RTF: {:.3}
# Duration: {:.2}s

{}
"#,
        model_name,
        chrono::Utc::now().format("%Y-%m-%d %H:%M:%S UTC"),
        audio_file_path,
        processing_time.as_secs_f32(),
        rtf,
        duration,
        result.text
    );

    fs::write(&output_path, content)?;
    println!("💾 Saved to: {}", output_path.display());

    Ok(())
}
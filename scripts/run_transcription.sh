#!/bin/bash

# Set library path
export LD_LIBRARY_PATH="/home/aivo/dev2/desktop-asr/dist/lib:$LD_LIBRARY_PATH"

# Go to sherpa-rs directory
cd /home/aivo/.cargo/git/checkouts/sherpa-rs-0b4bde173365fbd7/1f44a04

echo "🎵 Starting transcription of Opus file with both Whisper models..."
echo "📁 Audio file: /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.wav"
echo "⚠️  Note: sherpa-onnx processes only first 30 seconds for Whisper models"
echo ""

# Create a temporary whisper script for Large-v3
cat > examples/temp_large_v3.rs << 'EOF'
use sherpa_rs::{
    read_audio_file,
    whisper::{WhisperConfig, WhisperRecognizer},
};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = "/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.wav";
    let (samples, sample_rate) = read_audio_file(&path)?;
    assert_eq!(sample_rate, 16000, "The sample rate must be 16000.");

    let config = WhisperConfig {
        decoder: "/home/aivo/dev2/rust-asr-server/models/whisper-large-v3/large-v3-decoder.onnx".into(),
        encoder: "/home/aivo/dev2/rust-asr-server/models/whisper-large-v3/large-v3-encoder.onnx".into(),
        tokens: "/home/aivo/dev2/rust-asr-server/models/whisper-large-v3/large-v3-tokens.txt".into(),
        language: "en".into(),
        provider: Some("cpu".into()),
        num_threads: Some(4),
        bpe_vocab: None,
        ..Default::default()
    };

    let mut recognizer = WhisperRecognizer::new(config)?;

    let start_t = std::time::Instant::now();
    let result = recognizer.transcribe(sample_rate, &samples);
    let processing_time = start_t.elapsed();

    let duration = (samples.len() as f32 / sample_rate as f32).min(30.0);
    let rtf = processing_time.as_secs_f32() / duration;

    println!("✅ Whisper Large-v3 Text: {}", result.text);
    println!("⏱️  Processing time: {:.2}s", processing_time.as_secs_f32());
    println!("📊 RTF: {:.3}", rtf);

    let content = format!(
r#"# Transcription by Whisper Large-v3
# Generated on: {}
# Audio file: /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.opus (converted to WAV)
# Processed duration: {:.1} seconds (first 30s only due to sherpa-onnx limitation)
# Processing time: {:.2}s
# RTF: {:.3}
# Model performance: {}

{}"#,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        duration,
        processing_time.as_secs_f32(),
        rtf,
        if rtf < 0.3 { "🚀 Excellent for real-time!" }
        else if rtf < 0.6 { "✅ Good for real-time" }
        else if rtf < 1.0 { "⚠️  Marginal for real-time" }
        else { "🐌 Too slow for real-time" },
        result.text
    );

    fs::write("/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS_whisper_large_v3.txt", content)?;
    println!("💾 Saved to: /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS_whisper_large_v3.txt");

    Ok(())
}
EOF

# Create a temporary whisper script for Turbo
cat > examples/temp_turbo.rs << 'EOF'
use sherpa_rs::{
    read_audio_file,
    whisper::{WhisperConfig, WhisperRecognizer},
};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = "/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.wav";
    let (samples, sample_rate) = read_audio_file(&path)?;
    assert_eq!(sample_rate, 16000, "The sample rate must be 16000.");

    let config = WhisperConfig {
        decoder: "/home/aivo/dev2/rust-asr-server/models/whisper-turbo/turbo-decoder.onnx".into(),
        encoder: "/home/aivo/dev2/rust-asr-server/models/whisper-turbo/turbo-encoder.onnx".into(),
        tokens: "/home/aivo/dev2/rust-asr-server/models/whisper-turbo/turbo-tokens.txt".into(),
        language: "en".into(),
        provider: Some("cpu".into()),
        num_threads: Some(4),
        bpe_vocab: None,
        ..Default::default()
    };

    let mut recognizer = WhisperRecognizer::new(config)?;

    let start_t = std::time::Instant::now();
    let result = recognizer.transcribe(sample_rate, &samples);
    let processing_time = start_t.elapsed();

    let duration = (samples.len() as f32 / sample_rate as f32).min(30.0);
    let rtf = processing_time.as_secs_f32() / duration;

    println!("✅ Whisper Turbo Text: {}", result.text);
    println!("⏱️  Processing time: {:.2}s", processing_time.as_secs_f32());
    println!("📊 RTF: {:.3}", rtf);

    let content = format!(
r#"# Transcription by Whisper Turbo
# Generated on: {}
# Audio file: /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS.opus (converted to WAV)
# Processed duration: {:.1} seconds (first 30s only due to sherpa-onnx limitation)
# Processing time: {:.2}s
# RTF: {:.3}
# Model performance: {}

{}"#,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        duration,
        processing_time.as_secs_f32(),
        rtf,
        if rtf < 0.3 { "🚀 Excellent for real-time!" }
        else if rtf < 0.6 { "✅ Good for real-time" }
        else if rtf < 1.0 { "⚠️  Marginal for real-time" }
        else { "🐌 Too slow for real-time" },
        result.text
    );

    fs::write("/home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS_whisper_turbo.txt", content)?;
    println!("💾 Saved to: /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS_whisper_turbo.txt");

    Ok(())
}
EOF

# Add examples to Cargo.toml
if ! grep -q "temp_large_v3" crates/sherpa-rs/Cargo.toml; then
    echo "" >> crates/sherpa-rs/Cargo.toml
    echo "[[example]]" >> crates/sherpa-rs/Cargo.toml
    echo "name = \"temp_large_v3\"" >> crates/sherpa-rs/Cargo.toml
    echo "path = \"../../examples/temp_large_v3.rs\"" >> crates/sherpa-rs/Cargo.toml
fi

if ! grep -q "temp_turbo" crates/sherpa-rs/Cargo.toml; then
    echo "" >> crates/sherpa-rs/Cargo.toml
    echo "[[example]]" >> crates/sherpa-rs/Cargo.toml
    echo "name = \"temp_turbo\"" >> crates/sherpa-rs/Cargo.toml
    echo "path = \"../../examples/temp_turbo.rs\"" >> crates/sherpa-rs/Cargo.toml
fi

echo "🔄 Running Whisper Large-v3 transcription..."
cargo run --example temp_large_v3
echo ""

echo "🔄 Running Whisper Turbo transcription..."
cargo run --example temp_turbo
echo ""

echo "✅ Transcription completed! Check the output files:"
echo "📄 /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS_whisper_large_v3.txt"
echo "📄 /home/aivo/dev2/rust-asr-server/0NdjvN3COzg.en.OS_whisper_turbo.txt"

# Cleanup
rm examples/temp_large_v3.rs examples/temp_turbo.rs 2>/dev/null || true
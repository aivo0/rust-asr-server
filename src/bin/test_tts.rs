use anyhow::Result;
use sherpa_rs::tts::{VitsTts, VitsTtsConfig, CommonTtsConfig};
use sherpa_rs::OnnxConfig;
use std::fs;

fn main() -> Result<()> {
    // Read the text file
    let text_file = std::env::args().nth(1)
        .unwrap_or_else(|| "/home/aivo/dev2/data/data/et/ringvaade-2033-320571.et.OS_zipformer_int8_complete.txt".to_string());

    println!("Reading text from: {}", text_file);
    let text = fs::read_to_string(&text_file)?;

    // Take first paragraph for testing (full text would be very long)
    let text = text.lines()
        .take(3)
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string();

    println!("Text to synthesize ({} chars): {}", text.len(), &text[..text.len().min(200)]);

    // Create TTS config
    let model_path = std::env::var("TTS_MODEL")
        .unwrap_or_else(|_| "./models/tts/vits-coqui-et-cv/model.onnx".to_string());
    let tokens_path = std::env::var("TTS_TOKENS")
        .unwrap_or_else(|_| "./models/tts/vits-coqui-et-cv/tokens.txt".to_string());
    let lexicon_path = std::env::var("TTS_LEXICON")
        .unwrap_or_else(|_| String::new());
    let data_dir = std::env::var("TTS_DATA_DIR")
        .unwrap_or_else(|_| String::new());

    println!("Loading TTS model from: {}", model_path);

    // Match the example configuration exactly - use Default for everything except paths
    let vits_config = VitsTtsConfig {
        model: model_path.clone(),
        lexicon: lexicon_path.clone(),
        tokens: tokens_path.clone(),
        length_scale: 1.0,
        ..Default::default()
    };

    println!("Creating TTS instance...");
    let mut tts = VitsTts::new(vits_config);

    println!("Generating audio...");
    let start = std::time::Instant::now();
    let audio = tts.create(&text, 0, 1.0)
        .map_err(|e| anyhow::anyhow!("TTS generation failed: {}", e))?;
    let duration = start.elapsed();

    let samples = &audio.samples;
    let sample_rate = audio.sample_rate;

    // Debug: Check sample values
    let max_f32 = samples.iter().fold(0.0f32, |max, &val| max.max(val.abs()));
    println!("Generated {} samples at {}Hz in {:.2}s",
             samples.len(), sample_rate, duration.as_secs_f32());
    println!("Audio duration: {:.2}s", samples.len() as f32 / sample_rate as f32);
    println!("Max F32 sample value: {}", max_f32);
    println!("First 10 F32 samples: {:?}", &samples[..10.min(samples.len())]);

    // Save to WAV file
    let output_file = "output_tts.wav";
    println!("Saving to: {}", output_file);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut writer = hound::WavWriter::create(output_file, spec)?;

    // Use sherpa-onnx standard conversion factor (32768, not 32767)
    for &sample in samples {
        let sample_i16 = (sample.clamp(-1.0, 1.0) * 32768.0) as i16;
        writer.write_sample(sample_i16)?;
    }

    writer.finalize()?;

    println!("✓ Audio saved successfully!");
    println!("Play with: ffplay {}", output_file);

    Ok(())
}

// Offline diarization harness: run the full VAD -> embed -> cluster ->
// roster-match pipeline over a WAV file and print the result. Used to
// calibrate `clustering_distance_threshold` and verify roster matching on
// real recordings without driving the WebSocket server.
//
// Usage:
//   cargo run --release --bin diarize_wav -- audio.wav \
//     [--threshold 0.4] [--roster roster.json] [--model path.onnx] [--sweep]

use anyhow::{Context, Result};
use clap::Parser;
use std::collections::HashMap;
use std::path::PathBuf;

use rust_asr_server::asr::SileroVad;
use rust_asr_server::clustering::{cluster, relabel_stable, ClusterState, SegmentEmbedding};
use rust_asr_server::roster::{load_roster, match_speakers};
use rust_asr_server::speaker_embedding::SpeakerEmbeddingExtractor;

const SAMPLE_RATE: usize = 16000;
const MODEL_VERSION: &str = "redimnet2-b6-vb2-vox2-lm";

#[derive(Parser)]
struct Args {
    /// 16 kHz mono WAV file
    wav: PathBuf,
    #[arg(long, default_value = "./models/speaker/redimnet2-b6-vb2-vox2-lm.onnx")]
    model: PathBuf,
    #[arg(long, default_value = "./models/silero_vad.onnx")]
    vad_model: PathBuf,
    /// Optional roster.json for name suggestions
    #[arg(long)]
    roster: Option<PathBuf>,
    #[arg(long, default_value_t = 0.4)]
    threshold: f32,
    #[arg(long, default_value_t = 0.6)]
    match_threshold: f32,
    #[arg(long, default_value_t = 3.0)]
    window_target: f32,
    #[arg(long, default_value_t = 1.0)]
    window_min: f32,
    /// Sweep clustering thresholds 0.20..=0.70 and report cluster counts
    #[arg(long)]
    sweep: bool,
}

fn read_wav_16k_mono(path: &PathBuf) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).context("failed to open WAV")?;
    let spec = reader.spec();
    anyhow::ensure!(
        spec.sample_rate == SAMPLE_RATE as u32,
        "expected 16 kHz WAV, got {} Hz (convert first)",
        spec.sample_rate
    );
    let channels = spec.channels as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.unwrap() as f32 / max).collect()
        }
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap()).collect(),
    };
    if channels == 1 {
        Ok(samples)
    } else {
        Ok(samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect())
    }
}

fn split_windows(samples: &[f32], target_s: f32, min_s: f32) -> Vec<(usize, usize)> {
    let target = (target_s * SAMPLE_RATE as f32) as usize;
    let min = (min_s * SAMPLE_RATE as f32) as usize;
    let n = samples.len();
    if n <= target + min {
        return vec![(0, n)];
    }
    let mut wins = Vec::new();
    let mut pos = 0;
    while pos < n {
        let remaining = n - pos;
        let len = if remaining < target + min { remaining } else { target };
        wins.push((pos, len));
        pos += len;
    }
    wins
}

fn main() -> Result<()> {
    let args = Args::parse();
    let audio = read_wav_16k_mono(&args.wav)?;
    println!("audio: {:.1} s", audio.len() as f32 / SAMPLE_RATE as f32);

    let mut vad = SileroVad::new(
        &args.vad_model.to_string_lossy(),
        SAMPLE_RATE as i32,
        0.5,
        0.35,
        0.25,
        60.0,
    )?;
    let mut extractor = SpeakerEmbeddingExtractor::new(&args.model, 4)?;

    // VAD in streaming-sized chunks, then flush.
    let mut embeddings: Vec<SegmentEmbedding> = Vec::new();
    let mut next_id = 0u64;
    let mut pending: Vec<(usize, Vec<f32>)> = Vec::new();
    for chunk in audio.chunks(512) {
        vad.accept_waveform(chunk);
        while let Some(seg) = vad.pop_segment_with_start() {
            pending.push(seg);
        }
    }
    vad.flush();
    while let Some(seg) = vad.pop_segment_with_start() {
        pending.push(seg);
    }

    for (start_sample, samples) in pending {
        for (off, len) in split_windows(&samples, args.window_target, args.window_min) {
            let emb = extractor.embed(&samples[off..off + len])?;
            let start = (start_sample + off) as f32 / SAMPLE_RATE as f32;
            embeddings.push(SegmentEmbedding {
                segment_ids: vec![next_id],
                start,
                end: start + len as f32 / SAMPLE_RATE as f32,
                embedding: emb,
            });
            next_id += 1;
        }
    }
    println!("speech windows embedded: {}", embeddings.len());

    if args.sweep {
        println!("\nthreshold sweep:");
        for t in (20..=70).step_by(5) {
            let t = t as f32 / 100.0;
            let assign = cluster(&embeddings, t);
            let n = assign.iter().max().map_or(0, |m| m + 1);
            println!("  distance {:.2} -> {} clusters", t, n);
        }
        return Ok(());
    }

    let assignments = cluster(&embeddings, args.threshold);
    let mut next_label = 0u32;
    let state = relabel_stable(&ClusterState::default(), &embeddings, &assignments, &mut next_label);

    let matches = match &args.roster {
        Some(path) => {
            let roster = load_roster(path, MODEL_VERSION)?;
            let labeled: Vec<(String, Vec<f32>)> = state
                .labels
                .iter()
                .cloned()
                .zip(state.centroids.iter().cloned())
                .collect();
            match_speakers(&labeled, &roster, args.match_threshold)
        }
        None => HashMap::new(),
    };

    println!("\nclusters ({}):", state.labels.len());
    for label in &state.labels {
        match matches.get(label) {
            Some(m) => println!("  {} -> {} (similarity {:.3})", label, m.name, m.similarity),
            None => println!("  {} -> (unknown)", label),
        }
    }

    println!("\nsegments:");
    let mut segs: Vec<_> = embeddings.iter().collect();
    segs.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    for seg in segs {
        let cluster_idx = state.assignments[&seg.segment_ids[0]];
        let label = &state.labels[cluster_idx];
        let name = matches
            .get(label)
            .map(|m| format!(" ({})", m.name))
            .unwrap_or_default();
        println!("  {:6.2} - {:6.2}  {}{}", seg.start, seg.end, label, name);
    }
    Ok(())
}

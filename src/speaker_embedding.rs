// Speaker-embedding extraction via the exported ReDimNet2 ONNX model.
//
// The model takes a raw mono 16 kHz waveform `(1, num_samples)` and returns a
// raw embedding; the output is L2-normalized here so downstream cosine
// similarity is a plain dot product — the same convention as offline-asr's
// `_unit()` (see offline_asr/_linalg.py). Embeddings are only comparable
// across systems when both use the same exported model (`model_version`).

use anyhow::{Context, Result};
use ort::session::Session;
use std::path::Path;

pub struct SpeakerEmbeddingExtractor {
    session: Session,
    dim: usize,
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

impl SpeakerEmbeddingExtractor {
    pub fn new(model_path: &Path, num_threads: usize) -> Result<Self> {
        let session = Session::builder()
            .context("failed to create ORT session builder")?
            .with_intra_threads(num_threads)
            .context("failed to set intra-op threads")?
            .commit_from_file(model_path)
            .with_context(|| format!("failed to load speaker embedding model {:?}", model_path))?;

        let mut extractor = Self { session, dim: 0 };
        // Probe with 1 s of silence to learn the embedding dimension and fail
        // fast at startup if the model is unusable.
        let probe = extractor.embed(&vec![0.0f32; 16000])?;
        extractor.dim = probe.len();
        Ok(extractor)
    }

    /// Embed a mono 16 kHz waveform; returns a unit-normalized vector.
    pub fn embed(&mut self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        let input = ort::value::Tensor::from_array((
            [1usize, samples_16k.len()],
            samples_16k.to_vec(),
        ))
        .context("failed to build waveform tensor")?;

        let outputs = self
            .session
            .run(ort::inputs!["waveform" => input])
            .context("speaker embedding inference failed")?;

        let (_, data) = outputs["embedding"]
            .try_extract_tensor::<f32>()
            .context("failed to extract embedding tensor")?;

        let mut embedding = data.to_vec();
        if embedding.iter().any(|x| !x.is_finite()) {
            anyhow::bail!("speaker embedding contains non-finite values");
        }
        l2_normalize(&mut embedding);
        Ok(embedding)
    }

    pub fn dimension(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_unit_length() {
        let mut v = vec![3.0, 4.0];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn l2_normalize_zero_vector_unchanged() {
        let mut v = vec![0.0, 0.0];
        l2_normalize(&mut v);
        assert_eq!(v, vec![0.0, 0.0]);
    }

    /// Cross-language equivalence gate: the Rust extractor must reproduce the
    /// embedding computed by the Python export script (onnxruntime) for the
    /// deterministic fixture waveform. Run with:
    ///   cargo test --release embedding_matches_python_fixture -- --ignored
    #[test]
    #[ignore = "requires models/speaker/*.onnx + fixture json"]
    fn embedding_matches_python_fixture() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            waveform: Vec<f32>,
            expected_unit_embedding: Vec<f32>,
            min_cosine: f32,
        }

        let dir = Path::new("models/speaker");
        let fixture: Fixture = serde_json::from_str(
            &std::fs::read_to_string(dir.join("redimnet2-b6-vb2-vox2-lm.fixture.json"))
                .expect("fixture json missing — run offline-asr/scripts/export_redimnet2_onnx.py"),
        )
        .unwrap();

        let mut extractor =
            SpeakerEmbeddingExtractor::new(&dir.join("redimnet2-b6-vb2-vox2-lm.onnx"), 2).unwrap();
        let emb = extractor.embed(&fixture.waveform).unwrap();

        assert_eq!(emb.len(), fixture.expected_unit_embedding.len());
        let cosine: f32 = emb
            .iter()
            .zip(&fixture.expected_unit_embedding)
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            cosine > fixture.min_cosine,
            "Rust embedding diverges from Python fixture: cosine = {cosine}"
        );
    }
}

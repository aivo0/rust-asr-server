use anyhow::{Context, Result};
use parakeet_rs::ParakeetEOU;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tracing::{debug, info};

/// Parakeet EOU streaming recognizer wrapper
pub struct ParakeetRecognizer {
    inner: Mutex<ParakeetEOU>,
    chunk_size: usize,
}

impl std::fmt::Debug for ParakeetRecognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParakeetRecognizer")
            .field("chunk_size", &self.chunk_size)
            .finish()
    }
}

impl ParakeetRecognizer {
    /// Create a new Parakeet EOU recognizer
    pub fn new(model_dir: &Path) -> Result<Self> {
        info!("Initializing Parakeet EOU recognizer from {}", model_dir.display());

        let parakeet = ParakeetEOU::from_pretrained(
            model_dir.to_str().context("Invalid model path")?,
            None,
        ).context("Failed to load Parakeet EOU model")?;

        // 2560 samples = 160ms at 16kHz (recommended chunk size)
        const CHUNK_SIZE: usize = 2560;

        info!("Parakeet EOU recognizer initialized successfully");

        Ok(Self {
            inner: Mutex::new(parakeet),
            chunk_size: CHUNK_SIZE,
        })
    }

    /// Process audio chunk and return transcription
    pub fn transcribe_chunk(&self, audio: &[f32], is_final: bool) -> Result<String> {
        let mut parakeet = self.inner.lock().unwrap();

        debug!("Processing {} samples with Parakeet EOU (is_final={})", audio.len(), is_final);

        let text = parakeet.transcribe(audio, is_final)
            .context("Parakeet transcription failed")?;

        Ok(text)
    }

    /// Reset the recognizer state
    /// Note: ParakeetEOU doesn't have a reset method, but the recognizer maintains state per stream
    pub fn reset(&self) -> Result<()> {
        // No-op for now - ParakeetEOU handles state internally
        Ok(())
    }

    /// Get recommended chunk size for this recognizer
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }
}

/// Pool of Parakeet recognizers for concurrent processing
pub struct ParakeetPool {
    recognizers: Vec<Arc<ParakeetRecognizer>>,
    current_index: Mutex<usize>,
}

impl ParakeetPool {
    /// Create a new pool of Parakeet recognizers
    pub fn new(model_dir: &Path, pool_size: usize) -> Result<Self> {
        info!("Creating Parakeet recognizer pool with {} instances", pool_size);

        let mut recognizers = Vec::with_capacity(pool_size);

        for i in 0..pool_size {
            let recognizer = ParakeetRecognizer::new(model_dir)
                .with_context(|| format!("Failed to create Parakeet recognizer {}/{}", i + 1, pool_size))?;

            recognizers.push(Arc::new(recognizer));
            info!("Created Parakeet recognizer {} of {}", i + 1, pool_size);
        }

        Ok(Self {
            recognizers,
            current_index: Mutex::new(0),
        })
    }

    /// Get a recognizer from the pool (round-robin)
    pub fn get_recognizer(&self) -> Arc<ParakeetRecognizer> {
        let mut index = self.current_index.lock().unwrap();
        let recognizer = self.recognizers[*index].clone();
        *index = (*index + 1) % self.recognizers.len();
        recognizer
    }

    /// Get pool size
    pub fn size(&self) -> usize {
        self.recognizers.len()
    }
}

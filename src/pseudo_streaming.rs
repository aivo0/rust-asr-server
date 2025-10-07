// Pseudo-streaming implementation for Whisper models
// This creates the illusion of real-time processing by using sliding window buffers
// and processing chunks in near real-time while providing intermediate results

use crate::config::{AsrConfig, LanguageModel};
use crate::asr::OfflineRecognizer;
use anyhow::Result;
use std::collections::VecDeque;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::time::interval;
use tracing::{info, warn, debug};

#[derive(Debug)]
pub struct PseudoStreamingConfig {
    /// Size of audio chunks to process (in seconds)
    pub chunk_duration_seconds: f32,
    /// Overlap between chunks to avoid cutting words (in seconds)
    pub overlap_seconds: f32,
    /// Buffer size for storing audio data (in seconds)
    pub buffer_size_seconds: f32,
    /// Minimum silence duration to trigger processing (in seconds)
    pub silence_trigger_seconds: f32,
    /// Maximum delay before forcing processing (in seconds)
    pub max_delay_seconds: f32,
    /// Target RTF for real-time processing
    pub target_rtf: f32,
}

impl Default for PseudoStreamingConfig {
    fn default() -> Self {
        Self {
            chunk_duration_seconds: 10.0,  // Process 10-second chunks
            overlap_seconds: 1.0,          // 1 second overlap
            buffer_size_seconds: 30.0,     // 30 second buffer
            silence_trigger_seconds: 0.5,  // Process on 0.5s silence
            max_delay_seconds: 15.0,       // Force processing every 15s
            target_rtf: 0.3,               // Target RTF for real-time feel
        }
    }
}

#[derive(Debug, Clone)]
pub struct StreamingResult {
    pub text: String,
    pub is_partial: bool,
    pub confidence: f32,
    pub processing_time_ms: u64,
    pub chunk_duration_ms: u64,
    pub rtf: f32,
    pub timestamp: Instant,
}

pub struct PseudoStreamingProcessor {
    config: PseudoStreamingConfig,
    #[allow(dead_code)]
    recognizer: OfflineRecognizer,
    audio_buffer: VecDeque<f32>,
    sample_rate: u32,
    last_processing_time: Instant,
    processed_samples: usize,
    result_sender: mpsc::UnboundedSender<StreamingResult>,
    silence_detector: SilenceDetector,
}

struct SilenceDetector {
    threshold: f32,
    #[allow(dead_code)]
    window_size: usize,
    silence_samples: usize,
    required_silence_samples: usize,
}

impl SilenceDetector {
    fn new(sample_rate: u32, silence_threshold: f32, silence_duration: f32) -> Self {
        let required_silence_samples = (sample_rate as f32 * silence_duration) as usize;
        Self {
            threshold: silence_threshold,
            window_size: (sample_rate / 10) as usize, // 100ms windows
            silence_samples: 0,
            required_silence_samples,
        }
    }

    fn process_samples(&mut self, samples: &[f32]) -> bool {
        let avg_amplitude = samples.iter()
            .map(|&s| s.abs())
            .sum::<f32>() / samples.len() as f32;

        if avg_amplitude < self.threshold {
            self.silence_samples += samples.len();
        } else {
            self.silence_samples = 0;
        }

        self.silence_samples >= self.required_silence_samples
    }
}

impl PseudoStreamingProcessor {
    pub fn new(
        config: PseudoStreamingConfig,
        asr_config: &AsrConfig,
        model: &LanguageModel,
    ) -> Result<(Self, mpsc::UnboundedReceiver<StreamingResult>)> {
        let recognizer = crate::asr::AsrService::try_create_offline_whisper_recognizer(asr_config, model)?;
        let sample_rate = model.sample_rate.unwrap_or(asr_config.sample_rate);

        let (result_sender, result_receiver) = mpsc::unbounded_channel();

        let silence_detector = SilenceDetector::new(
            sample_rate,
            0.01, // Silence threshold
            config.silence_trigger_seconds,
        );

        let processor = Self {
            config,
            recognizer,
            audio_buffer: VecDeque::new(),
            sample_rate,
            last_processing_time: Instant::now(),
            processed_samples: 0,
            result_sender,
            silence_detector,
        };

        Ok((processor, result_receiver))
    }

    pub async fn start_processing(&mut self) -> Result<()> {
        let mut process_interval = interval(Duration::from_millis(100));

        info!("Started pseudo-streaming processor with config: {:?}", self.config);

        loop {
            process_interval.tick().await;

            if self.should_process_chunk() {
                if let Err(e) = self.process_current_chunk().await {
                    warn!("Error processing chunk: {}", e);
                }
            }

            // Clean old data from buffer
            self.clean_buffer();
        }
    }

    pub fn add_audio_data(&mut self, samples: &[f32]) {
        self.audio_buffer.extend(samples);

        // Detect silence for triggering processing
        if self.silence_detector.process_samples(samples) {
            debug!("Silence detected, triggering chunk processing");
        }
    }

    fn should_process_chunk(&self) -> bool {
        let buffer_duration = self.audio_buffer.len() as f32 / self.sample_rate as f32;
        let time_since_last_process = self.last_processing_time.elapsed().as_secs_f32();

        // Process if we have enough audio data
        if buffer_duration >= self.config.chunk_duration_seconds {
            return true;
        }

        // Force processing if too much time has passed
        if time_since_last_process >= self.config.max_delay_seconds {
            return true;
        }

        // Process on silence detection if we have minimum data
        if buffer_duration >= self.config.silence_trigger_seconds * 2.0
            && self.silence_detector.silence_samples > 0 {
            return true;
        }

        false
    }

    async fn process_current_chunk(&mut self) -> Result<()> {
        let chunk_samples = self.config.chunk_duration_seconds * self.sample_rate as f32;
        let overlap_samples = self.config.overlap_seconds * self.sample_rate as f32;

        // Calculate chunk size with overlap
        let actual_chunk_size = (chunk_samples as usize).min(self.audio_buffer.len());

        if actual_chunk_size == 0 {
            return Ok(());
        }

        // Extract chunk with overlap from previous processing
        let start_idx = if self.processed_samples > overlap_samples as usize {
            self.processed_samples - overlap_samples as usize
        } else {
            0
        };

        let end_idx = (start_idx + actual_chunk_size).min(self.audio_buffer.len());
        let chunk: Vec<f32> = self.audio_buffer.range(start_idx..end_idx).cloned().collect();

        debug!("Processing chunk: {} samples ({:.2}s)", chunk.len(), chunk.len() as f32 / self.sample_rate as f32);

        let process_start = Instant::now();

        // Process the chunk (this would call the recognizer when libraries work)
        let transcription = match self.process_chunk_with_recognizer(&chunk).await {
            Ok(text) => text,
            Err(e) => {
                warn!("Recognition failed: {}, using fallback", e);
                // Fallback simulation for testing without working libraries
                format!("[Simulated transcription for {:.1}s audio chunk]", chunk.len() as f32 / self.sample_rate as f32)
            }
        };

        let processing_time = process_start.elapsed();
        let chunk_duration_ms = (chunk.len() as f64 / self.sample_rate as f64 * 1000.0) as u64;
        let rtf = processing_time.as_secs_f32() / (chunk.len() as f32 / self.sample_rate as f32);

        // Create result
        let result = StreamingResult {
            text: transcription,
            is_partial: end_idx < self.audio_buffer.len(),
            confidence: 0.9, // Placeholder
            processing_time_ms: processing_time.as_millis() as u64,
            chunk_duration_ms,
            rtf,
            timestamp: Instant::now(),
        };

        // Send result
        if let Err(_) = self.result_sender.send(result.clone()) {
            warn!("No receivers for streaming results");
        }

        // Update processing state
        self.processed_samples = end_idx;
        self.last_processing_time = Instant::now();

        info!("Processed chunk: '{}' (RTF: {:.3}, {}ms)",
              result.text.chars().take(50).collect::<String>(), rtf, processing_time.as_millis());

        Ok(())
    }

    async fn process_chunk_with_recognizer(&mut self, chunk: &[f32]) -> Result<String> {
        // This is where the actual Whisper recognition would happen
        // For now, simulate the processing to test the architecture

        // Simulate processing time based on target RTF
        let chunk_duration = chunk.len() as f32 / self.sample_rate as f32;
        let simulated_processing_time = Duration::from_secs_f32(chunk_duration * self.config.target_rtf);
        tokio::time::sleep(simulated_processing_time).await;

        // When libraries work, this would be:
        // let result = self.recognizer.process_audio_chunk(chunk, self.sample_rate)?;
        // Ok(result)

        Ok(format!("Transcribed {:.1}s audio (simulated)", chunk_duration))
    }

    fn clean_buffer(&mut self) {
        let max_buffer_samples = (self.config.buffer_size_seconds * self.sample_rate as f32) as usize;

        if self.audio_buffer.len() > max_buffer_samples {
            let excess = self.audio_buffer.len() - max_buffer_samples;
            self.audio_buffer.drain(0..excess);
            self.processed_samples = self.processed_samples.saturating_sub(excess);
            debug!("Cleaned buffer, removed {} samples", excess);
        }
    }

    pub fn get_processing_stats(&self) -> ProcessingStats {
        ProcessingStats {
            buffer_duration_seconds: self.audio_buffer.len() as f32 / self.sample_rate as f32,
            processed_duration_seconds: self.processed_samples as f32 / self.sample_rate as f32,
            time_since_last_process: self.last_processing_time.elapsed(),
        }
    }
}

#[derive(Debug)]
pub struct ProcessingStats {
    pub buffer_duration_seconds: f32,
    pub processed_duration_seconds: f32,
    pub time_since_last_process: Duration,
}

// WebSocket handler for pseudo-streaming
pub async fn handle_pseudo_streaming_websocket(
    websocket: axum::extract::ws::WebSocket,
    asr_config: AsrConfig,
    model: LanguageModel,
) -> Result<()> {
    use axum::extract::ws::Message;
    use futures_util::{SinkExt, StreamExt};

    let config = PseudoStreamingConfig::default();
    let (mut processor, mut result_receiver) = PseudoStreamingProcessor::new(config, &asr_config, &model)?;

    let (mut sender, mut receiver) = websocket.split();

    // Start the processing task
    let processing_task = tokio::spawn(async move {
        if let Err(e) = processor.start_processing().await {
            warn!("Processing task failed: {}", e);
        }
    });

    // Handle incoming audio data and outgoing results
    let websocket_task = tokio::spawn(async move {
        loop {
            tokio::select! {
                // Handle incoming WebSocket messages (audio data)
                ws_msg = receiver.next() => {
                    match ws_msg {
                        Some(Ok(Message::Binary(data))) => {
                            // Convert binary data to f32 samples
                            // This would need proper audio format handling
                            info!("Received {} bytes of audio data", data.len());
                        }
                        Some(Ok(Message::Close(_))) => {
                            info!("WebSocket closed");
                            break;
                        }
                        Some(Err(e)) => {
                            warn!("WebSocket error: {}", e);
                            break;
                        }
                        None => break,
                        _ => {} // Ignore other message types
                    }
                }

                // Handle outgoing results
                result = result_receiver.recv() => {
                    match result {
                        Some(streaming_result) => {
                            let json_result = serde_json::json!({
                                "text": streaming_result.text,
                                "is_partial": streaming_result.is_partial,
                                "confidence": streaming_result.confidence,
                                "rtf": streaming_result.rtf,
                                "processing_time_ms": streaming_result.processing_time_ms
                            });

                            if let Err(e) = sender.send(Message::Text(json_result.to_string())).await {
                                warn!("Failed to send result: {}", e);
                                break;
                            }
                        }
                        None => break,
                    }
                }
            }
        }
    });

    // Wait for either task to complete
    tokio::select! {
        _ = processing_task => {}
        _ = websocket_task => {}
    }

    Ok(())
}
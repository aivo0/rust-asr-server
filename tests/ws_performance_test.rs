use anyhow::{Context, Result};
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tracing::{debug, error, info, warn};

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientMessage {
    #[serde(rename = "start")]
    Start {
        sample_rate: Option<u32>,
        format: Option<String>,
        language: Option<String>,
        mode: Option<String>,
    },
    #[serde(rename = "audio")]
    Audio { data: String },
    #[serde(rename = "stop")]
    Stop,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerMessage {
    #[serde(rename = "ready")]
    Ready {
        session_id: String,
        language: String,
        available_languages: Vec<String>,
        available_models: Vec<String>,
    },
    #[serde(rename = "transcript")]
    Transcript {
        session_id: String,
        text: String,
        is_final: bool,
        confidence: Option<f32>,
    },
    #[serde(rename = "error")]
    Error { message: String },
    #[serde(rename = "pong")]
    Pong,
    #[serde(rename = "session_ended")]
    SessionEnded { session_id: String },
}

#[derive(Debug, Clone)]
pub struct ConnectionStats {
    pub connection_id: usize,
    pub connection_time_ms: u64,
    pub total_chunks_sent: usize,
    pub total_transcripts_received: usize,
    pub final_transcripts_received: usize,
    pub errors: usize,
    pub total_duration_ms: u64,
    pub session_id: String,
    pub final_text: String,
}

impl ConnectionStats {
    fn new(connection_id: usize) -> Self {
        Self {
            connection_id,
            connection_time_ms: 0,
            total_chunks_sent: 0,
            total_transcripts_received: 0,
            final_transcripts_received: 0,
            errors: 0,
            total_duration_ms: 0,
            session_id: String::new(),
            final_text: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PerformanceTestConfig {
    pub ws_url: String,
    pub audio_file_path: String,
    pub num_connections: usize,
    pub chunk_size_ms: u64,
    pub language: Option<String>,
    pub sample_rate: u32,
}

impl Default for PerformanceTestConfig {
    fn default() -> Self {
        Self {
            ws_url: "ws://127.0.0.1:8081/ws".to_string(),
            audio_file_path: "/home/aivo/dev2/rust-asr-server/test_audio_30s.wav".to_string(),
            num_connections: 10,
            chunk_size_ms: 100,
            language: Some("et".to_string()),
            sample_rate: 16000,
        }
    }
}

impl PerformanceTestConfig {
    pub fn from_env() -> Self {
        let mut config = Self::default();

        if let Ok(url) = std::env::var("WS_URL") {
            config.ws_url = url;
        }
        if let Ok(path) = std::env::var("AUDIO_FILE") {
            config.audio_file_path = path;
        }
        if let Ok(n) = std::env::var("NUM_CONNECTIONS") {
            if let Ok(num) = n.parse() {
                config.num_connections = num;
            }
        }
        if let Ok(lang) = std::env::var("LANGUAGE") {
            config.language = Some(lang);
        }

        config
    }
}

pub struct PerformanceTest {
    config: PerformanceTestConfig,
}

impl PerformanceTest {
    pub fn new(config: PerformanceTestConfig) -> Self {
        Self { config }
    }

    /// Run the complete performance test
    pub async fn run(&self) -> Result<Vec<ConnectionStats>> {
        info!(
            "Starting WebSocket performance test with {} connections",
            self.config.num_connections
        );

        // Prepare audio chunks
        let audio_chunks = self.prepare_audio_chunks().await?;
        info!("Prepared {} audio chunks", audio_chunks.len());

        // Run connections in parallel
        let stats = self.run_parallel_connections(audio_chunks).await?;

        // Print summary
        self.print_summary(&stats);

        Ok(stats)
    }

    /// Prepare audio chunks from the source file
    async fn prepare_audio_chunks(&self) -> Result<Vec<Vec<u8>>> {
        info!(
            "Preparing audio from file: {}",
            self.config.audio_file_path
        );

        // Use ffmpeg to convert to 16kHz mono PCM
        let output = tokio::process::Command::new("ffmpeg")
            .arg("-i")
            .arg(&self.config.audio_file_path)
            .arg("-ar")
            .arg(self.config.sample_rate.to_string())
            .arg("-ac")
            .arg("1")
            .arg("-f")
            .arg("s16le")
            .arg("-")
            .output()
            .await
            .context("Failed to run ffmpeg")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("ffmpeg failed: {}", stderr);
        }

        let pcm_data = output.stdout;
        info!("Converted audio to PCM: {} bytes", pcm_data.len());

        // Calculate chunk size in bytes
        // chunk_size_ms * sample_rate / 1000 * 2 (bytes per sample)
        let samples_per_chunk =
            (self.config.chunk_size_ms * self.config.sample_rate as u64) / 1000;
        let bytes_per_chunk = (samples_per_chunk * 2) as usize;

        // Split into chunks
        let mut chunks = Vec::new();
        for chunk in pcm_data.chunks(bytes_per_chunk) {
            chunks.push(chunk.to_vec());
        }

        info!(
            "Split audio into {} chunks of ~{}ms each",
            chunks.len(),
            self.config.chunk_size_ms
        );

        Ok(chunks)
    }

    /// Run multiple WebSocket connections in parallel
    async fn run_parallel_connections(
        &self,
        audio_chunks: Vec<Vec<u8>>,
    ) -> Result<Vec<ConnectionStats>> {
        let audio_chunks = Arc::new(audio_chunks);
        let mut handles = Vec::new();

        for conn_id in 0..self.config.num_connections {
            let config = self.config.clone();
            let chunks = Arc::clone(&audio_chunks);

            let handle = tokio::spawn(async move {
                match Self::run_single_connection(conn_id, config, chunks).await {
                    Ok(stats) => stats,
                    Err(e) => {
                        error!("Connection {} failed: {}", conn_id, e);
                        let mut stats = ConnectionStats::new(conn_id);
                        stats.errors = 1;
                        stats
                    }
                }
            });

            handles.push(handle);
        }

        // Wait for all connections to complete
        let mut all_stats = Vec::new();
        for handle in handles {
            let stats = handle.await?;
            all_stats.push(stats);
        }

        Ok(all_stats)
    }

    /// Run a single WebSocket connection
    async fn run_single_connection(
        conn_id: usize,
        config: PerformanceTestConfig,
        audio_chunks: Arc<Vec<Vec<u8>>>,
    ) -> Result<ConnectionStats> {
        let start_time = Instant::now();
        let mut stats = ConnectionStats::new(conn_id);

        info!("Connection {}: Connecting to {}", conn_id, config.ws_url);

        // Connect to WebSocket
        let (ws_stream, _) = connect_async(&config.ws_url)
            .await
            .context("Failed to connect to WebSocket")?;

        stats.connection_time_ms = start_time.elapsed().as_millis() as u64;
        info!(
            "Connection {}: Connected in {}ms",
            conn_id, stats.connection_time_ms
        );

        let (mut write, mut read) = ws_stream.split();

        // Send start message
        let start_msg = ClientMessage::Start {
            sample_rate: Some(config.sample_rate),
            format: Some("pcm".to_string()),
            language: config.language.clone(),
            mode: Some("streaming".to_string()),
        };

        let start_json = serde_json::to_string(&start_msg)?;
        write.send(Message::Text(start_json)).await?;

        debug!("Connection {}: Sent start message", conn_id);

        // Create a channel for receiving transcripts
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        // Spawn a task to receive messages
        let conn_id_clone = conn_id;
        tokio::spawn(async move {
            while let Some(msg) = read.next().await {
                match msg {
                    Ok(Message::Text(text)) => {
                        if let Err(e) = tx.send(text) {
                            error!("Connection {}: Failed to send message: {}", conn_id_clone, e);
                            break;
                        }
                    }
                    Ok(Message::Close(_)) => {
                        debug!("Connection {}: Server closed connection", conn_id_clone);
                        break;
                    }
                    Err(e) => {
                        error!("Connection {}: WebSocket error: {}", conn_id_clone, e);
                        break;
                    }
                    _ => {}
                }
            }
        });

        // Wait for ready message
        let ready_timeout = tokio::time::timeout(Duration::from_secs(10), rx.recv()).await;
        match ready_timeout {
            Ok(Some(text)) => {
                if let Ok(ServerMessage::Ready { session_id, .. }) =
                    serde_json::from_str(&text)
                {
                    stats.session_id = session_id.clone();
                    info!("Connection {}: Session ready: {}", conn_id, session_id);
                } else {
                    warn!("Connection {}: Unexpected ready message: {}", conn_id, text);
                }
            }
            Ok(None) => anyhow::bail!("Connection {}: Channel closed", conn_id),
            Err(_) => anyhow::bail!("Connection {}: Timeout waiting for ready", conn_id),
        }

        // Send audio chunks
        for (i, chunk) in audio_chunks.iter().enumerate() {
            // Encode as base64
            let encoded = base64::engine::general_purpose::STANDARD.encode(chunk);
            let audio_msg = ClientMessage::Audio { data: encoded };
            let audio_json = serde_json::to_string(&audio_msg)?;

            write.send(Message::Text(audio_json)).await?;
            stats.total_chunks_sent += 1;

            if i % 10 == 0 {
                debug!(
                    "Connection {}: Sent chunk {}/{}",
                    conn_id,
                    i + 1,
                    audio_chunks.len()
                );
            }

            // Small delay between chunks to simulate real-time streaming
            tokio::time::sleep(Duration::from_millis(config.chunk_size_ms / 2)).await;

            // Process any received transcripts
            while let Ok(text) = rx.try_recv() {
                if let Ok(msg) = serde_json::from_str::<ServerMessage>(&text) {
                    match msg {
                        ServerMessage::Transcript {
                            text,
                            is_final,
                            ..
                        } => {
                            stats.total_transcripts_received += 1;
                            if is_final {
                                stats.final_transcripts_received += 1;
                                stats.final_text = text.clone();
                                info!(
                                    "Connection {}: Final transcript: '{}'",
                                    conn_id, text
                                );
                            } else {
                                debug!(
                                    "Connection {}: Partial transcript: '{}'",
                                    conn_id, text
                                );
                            }
                        }
                        ServerMessage::Error { message } => {
                            error!("Connection {}: Server error: {}", conn_id, message);
                            stats.errors += 1;
                        }
                        _ => {}
                    }
                }
            }
        }

        info!("Connection {}: Sent all {} chunks", conn_id, stats.total_chunks_sent);

        // Send stop message
        let stop_msg = ClientMessage::Stop;
        let stop_json = serde_json::to_string(&stop_msg)?;
        write.send(Message::Text(stop_json)).await?;

        // Wait for remaining transcripts with timeout
        let wait_start = Instant::now();
        let max_wait = Duration::from_secs(30);

        while wait_start.elapsed() < max_wait {
            match tokio::time::timeout(Duration::from_secs(1), rx.recv()).await {
                Ok(Some(text)) => {
                    if let Ok(msg) = serde_json::from_str::<ServerMessage>(&text) {
                        match msg {
                            ServerMessage::Transcript {
                                text,
                                is_final,
                                ..
                            } => {
                                stats.total_transcripts_received += 1;
                                if is_final {
                                    stats.final_transcripts_received += 1;
                                    stats.final_text = text.clone();
                                    info!(
                                        "Connection {}: Final transcript: '{}'",
                                        conn_id, text
                                    );
                                }
                            }
                            ServerMessage::SessionEnded { .. } => {
                                info!("Connection {}: Session ended", conn_id);
                                break;
                            }
                            ServerMessage::Error { message } => {
                                error!("Connection {}: Server error: {}", conn_id, message);
                                stats.errors += 1;
                            }
                            _ => {}
                        }
                    }
                }
                Ok(None) => break,
                Err(_) => {
                    debug!("Connection {}: Timeout waiting for transcript", conn_id);
                    break;
                }
            }
        }

        stats.total_duration_ms = start_time.elapsed().as_millis() as u64;

        info!(
            "Connection {}: Completed in {}ms - {} chunks sent, {} transcripts received ({} final)",
            conn_id,
            stats.total_duration_ms,
            stats.total_chunks_sent,
            stats.total_transcripts_received,
            stats.final_transcripts_received
        );

        Ok(stats)
    }

    /// Print summary of all connection statistics
    fn print_summary(&self, stats: &[ConnectionStats]) {
        println!("\n{}", "=".repeat(80));
        println!("PERFORMANCE TEST SUMMARY");
        println!("{}", "=".repeat(80));
        println!("Total Connections: {}", stats.len());

        let successful = stats.iter().filter(|s| s.errors == 0 && s.final_transcripts_received > 0).count();
        let failed = stats.len() - successful;

        println!("Successful: {} | Failed: {}", successful, failed);
        println!("{}", "-".repeat(80));

        let total_chunks: usize = stats.iter().map(|s| s.total_chunks_sent).sum();
        let total_transcripts: usize = stats.iter().map(|s| s.total_transcripts_received).sum();
        let total_final: usize = stats.iter().map(|s| s.final_transcripts_received).sum();

        println!("Total chunks sent: {}", total_chunks);
        println!("Total transcripts received: {}", total_transcripts);
        println!("Total final transcripts: {}", total_final);

        if !stats.is_empty() {
            let avg_duration: u64 = stats.iter().map(|s| s.total_duration_ms).sum::<u64>() / stats.len() as u64;
            let avg_connection: u64 = stats.iter().map(|s| s.connection_time_ms).sum::<u64>() / stats.len() as u64;

            println!("Average connection time: {}ms", avg_connection);
            println!("Average total duration: {}ms", avg_duration);
        }

        println!("{}", "-".repeat(80));
        println!("Individual Connection Results:");
        println!("{}", "-".repeat(80));

        for stat in stats {
            let status = if stat.errors == 0 && stat.final_transcripts_received > 0 {
                "✓ SUCCESS"
            } else if stat.errors > 0 {
                "✗ ERROR"
            } else {
                "⚠ NO FINAL"
            };

            println!(
                "[{}] Connection {:2} | Duration: {:5}ms | Chunks: {:3} | Transcripts: {:3} ({} final) | {}",
                status,
                stat.connection_id,
                stat.total_duration_ms,
                stat.total_chunks_sent,
                stat.total_transcripts_received,
                stat.final_transcripts_received,
                if !stat.final_text.is_empty() {
                    format!("Text: '{}'", stat.final_text.chars().take(50).collect::<String>())
                } else {
                    "No text".to_string()
                }
            );
        }

        println!("{}", "=".repeat(80));

        // Validation
        let all_received_text = stats.iter().all(|s| !s.final_text.is_empty());
        let all_successful = stats.iter().all(|s| s.errors == 0 && s.final_transcripts_received > 0);

        if all_successful && all_received_text {
            println!("✓ ALL TESTS PASSED: All connections received transcripts successfully!");
        } else {
            println!("✗ SOME TESTS FAILED: Check individual results above");
        }

        println!("{}", "=".repeat(80));
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize tracing
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_target(false)
        .init();

    let config = PerformanceTestConfig::from_env();

    info!(
        "Test configuration:\n  URL: {}\n  Audio file: {}\n  Connections: {}\n  Language: {:?}",
        config.ws_url, config.audio_file_path, config.num_connections, config.language
    );

    let test = PerformanceTest::new(config);
    let stats = test.run().await?;

    // Exit with error code if any tests failed
    let all_successful = stats.iter().all(|s| s.errors == 0 && s.final_transcripts_received > 0);
    if !all_successful {
        std::process::exit(1);
    }

    Ok(())
}
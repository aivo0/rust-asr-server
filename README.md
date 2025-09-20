# Rust Streaming ASR WebSocket Server

A high-performance WebSocket streaming ASR server built with Rust, implementing the ideal async I/O + parallel CPU architecture for speech recognition.

## Architecture

This server follows the optimal pattern for streaming ASR:

- **Async WebSocket Layer**: Uses Tokio and Axum to handle thousands of concurrent WebSocket connections efficiently
- **CPU-Bound ASR Processing**: Dedicated thread pool using Rayon for parallel speech recognition inference
- **Non-Blocking Design**: Audio processing is offloaded to `spawn_blocking` threads, keeping the async runtime free for I/O

## Features

- 🚀 **High Performance**: Async I/O for WebSocket handling + parallel threads for CPU-intensive ASR
- 🔧 **Configurable**: TOML-based configuration system
- 📡 **WebSocket Streaming**: Real-time audio streaming and transcription results
- 🎯 **Sherpa-ONNX Integration**: Real sherpa-onnx with Estonian-English streaming zipformer model
- 🛡️ **Safe & Fast**: Built with Rust for memory safety and performance
- 🌍 **Production Ready**: Successfully bypassed sherpa-rs build issues using git dependency

## Quick Start

1. **Start the server:**
   ```bash
   cargo run
   ```

2. **Connect via WebSocket:** The server runs on `ws://127.0.0.1:8080/ws`

## WebSocket Protocol

### Client Messages

1. **Start Session:**
   ```json
   {
     "type": "start",
     "sample_rate": 16000,
     "format": "pcm"
   }
   ```

2. **Send Audio:**
   ```json
   {
     "type": "audio",
     "data": "base64-encoded-audio-data"
   }
   ```

3. **Stop Session:**
   ```json
   {
     "type": "stop"
   }
   ```

4. **Ping:**
   ```json
   {
     "type": "ping"
   }
   ```

### Server Messages

1. **Ready:**
   ```json
   {
     "type": "ready",
     "session_id": "uuid-here"
   }
   ```

2. **Transcript:**
   ```json
   {
     "type": "transcript",
     "session_id": "uuid-here",
     "text": "transcribed text",
     "is_final": false,
     "confidence": 0.95
   }
   ```

3. **Error:**
   ```json
   {
     "type": "error",
     "message": "error description"
   }
   ```

## Model Setup

The server uses the Estonian-English streaming zipformer model from HuggingFace:

```bash
# Model is automatically downloaded to:
# ./models/streaming-zipformer-large.et-en/
```

## Configuration

Create a `config.toml` file or set `ASR_CONFIG` environment variable:

```toml
bind_address = "127.0.0.1:8080"

[asr]
model_path = "./models/streaming-zipformer-large.et-en/encoder.onnx"
tokens_path = "./models/streaming-zipformer-large.et-en/tokens.txt"
provider = "cpu"
num_threads = 4
sample_rate = 16000

[audio]
buffer_size = 8192
max_chunk_size = 4096
silence_threshold = 0.01
min_speech_duration_ms = 500

[processing]
max_concurrent_sessions = 100
processing_threads = 4
session_timeout_seconds = 300
```

## Project Structure

```
src/
├── main.rs          # Axum server setup and routing
├── lib.rs           # Library exports
├── config.rs        # Configuration management
├── asr.rs           # ASR service with thread pool
└── websocket.rs     # WebSocket message handling
```

## Sherpa-ONNX Integration

✅ **Real sherpa-onnx is now integrated!**

The server uses:
- **Model**: Estonian-English streaming zipformer from TalTechNLP
- **Dependency**: Git version of sherpa-rs (bypasses checksum issues)
- **Architecture**: Transducer model with encoder, decoder, and joiner
- **Languages**: Estonian and English speech recognition

### Troubleshooting sherpa-rs

If you encounter checksum errors with the published sherpa-rs crate:

```toml
# Use git dependency instead of crates.io version
sherpa-rs = { git = "https://github.com/thewh1teagle/sherpa-rs.git", features = ["download-binaries"] }
```

## Development

- `cargo check` - Type check
- `cargo test` - Run tests
- `cargo run` - Start server
- `RUST_LOG=debug cargo run` - Debug logging

## Testing

1. **Start the server**: `cargo run`
2. **Open the test client**: Open `client_test.html` in your browser
3. **Test the pipeline**:
   - Click "Connect" to establish WebSocket connection
   - Click "Start Session" to begin ASR session
   - Click "Send Test Audio Data" to test transcription
   - Watch real-time results in the output panel

## Performance Notes

- **Concurrent Connections**: Handles thousands of WebSocket connections
- **CPU Utilization**: Dedicated thread pool prevents blocking async runtime
- **Memory Efficient**: Rust's zero-cost abstractions and careful memory management
- **Model Size**: ~720MB Estonian-English model with high accuracy

## License

MIT License
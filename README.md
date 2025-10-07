# Rust Streaming ASR WebSocket Server

A high-performance WebSocket streaming ASR server built with Rust, implementing async I/O + parallel CPU architecture for speech recognition.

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
- 🎙️ **Whisper Support**: OpenAI Whisper Large-v3 and Turbo models for offline transcription
- 🎯 **Parakeet TDT Support**: NVIDIA Parakeet TDT 0.6B-v3 model for 25 European languages
- 🌍 **Multi-Language**: Estonian, English, Russian, Ukrainian, and 21 more European languages
- 🎵 **Multi-Format Audio**: Support for Opus, FLAC, WAV, MP3, and AAC audio formats
- 🛡️ **Safe & Fast**: Built with Rust for memory safety and performance
- 🌍 **Production Ready**: Successfully bypassed sherpa-rs build issues using git dependency

## Quick Start

### Prerequisites

1. **Install sherpa-onnx CLI tools** (required for Parakeet TDT model):
   ```bash
   # Download latest sherpa-onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.12.14/sherpa-onnx-v1.12.14-linux-x64-static.tar.bz2
   tar xf sherpa-onnx-v1.12.14-linux-x64-static.tar.bz2

   # Install to user bin (no sudo required)
   cp sherpa-onnx-v1.12.14-linux-x64-static/bin/sherpa-onnx-offline ~/.cargo/bin/

   # Or install system-wide (requires sudo)
   sudo cp sherpa-onnx-v1.12.14-linux-x64-static/bin/sherpa-onnx-offline /usr/local/bin/
   ```

   **Note:** The Parakeet TDT model (25 European languages) requires the `sherpa-onnx-offline` CLI binary. Estonian and English streaming models work without this.

### Running the Server

1. **Start the server:**
   ```bash
   cargo run
   ```

2. **Connect via WebSocket:** The server runs on `ws://127.0.0.1:8080/ws`

## Offline Transcription (Whisper)

For batch transcription of audio files using Whisper models:

1. **Convert audio to WAV format (if needed):**
   ```bash
   ffmpeg -i audio.opus -ar 16000 -ac 1 audio.wav
   ```

2. **Run transcription with both models:**
   ```bash
   # Ensure library path is set
   export LD_LIBRARY_PATH="/path/to/sherpa/lib:$LD_LIBRARY_PATH"

   # Run transcription binaries
   cargo run --bin whisper_simple_test
   cargo run --bin transcribe_with_working_models
   ```

3. **Example output files:**
   - `audio_whisper_large_v3.txt` - Large-v3 transcription
   - `audio_whisper_turbo.txt` - Turbo transcription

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

**IMPORTANT:** ASR models are NOT included in this repository and must be downloaded separately.

### Quick Setup

1. **Download TTS models** (included in Git LFS):
   ```bash
   git lfs install
   git lfs pull
   ```

2. **Download ASR models** (must be obtained separately):

   The following models are required but NOT included in the repository:

   #### Estonian-English Streaming Model
   ```bash
   # Download Estonian-English zipformer model
   # This model must be obtained from TalTechNLP or other sources
   # Place files in: models/streaming-zipformer-large.et-en/
   # Required files: encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt
   ```

   #### English Streaming Model
   ```bash
   # Download English zipformer model from sherpa-onnx releases
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
   tar xvf sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
   mv sherpa-onnx-streaming-zipformer-en-2023-06-26 models/streaming-zipformer-en-2023-06-26
   ```

   #### Parakeet TDT v3 (25 European Languages)
   ```bash
   # Download Parakeet TDT model
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2
   tar xvf sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2
   mv sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 models/
   ```

### Included Models (Git LFS)

The following models ARE included via Git LFS:

- **TTS Model**: Estonian TTS (`models/tts/vits-coqui-et-cv/model.onnx`)
- **VAD Model**: Silero VAD (`models/silero_vad.onnx`) - currently disabled

### Model Directory Structure

After setup, your models directory should look like:

```
models/
├── streaming-zipformer-large.et-en/          # Estonian-English (obtain separately)
│   ├── encoder.onnx
│   ├── decoder.onnx
│   ├── joiner.onnx
│   └── tokens.txt
├── streaming-zipformer-en-2023-06-26/        # English (download from sherpa-onnx)
│   ├── encoder-epoch-99-avg-1-chunk-16-left-128.onnx
│   ├── tokens.txt
│   └── bpe.model
├── sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/  # Parakeet (download from sherpa-onnx)
│   ├── encoder.int8.onnx
│   ├── decoder.int8.onnx
│   ├── joiner.int8.onnx
│   └── tokens.txt
├── tts/
│   └── vits-coqui-et-cv/                     # Estonian TTS (Git LFS)
│       ├── model.onnx
│       └── tokens.txt
└── silero_vad.onnx                           # VAD (Git LFS)
```

### Whisper Models (Offline Recognition)

For offline transcription with OpenAI Whisper models:

```bash
# Download Whisper Large-v3 model
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-large-v3.tar.bz2
tar xvf sherpa-onnx-whisper-large-v3.tar.bz2
mv sherpa-onnx-whisper-large-v3 models/whisper-large-v3

# Download Whisper Turbo model
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-turbo.tar.bz2
tar xvf sherpa-onnx-whisper-turbo.tar.bz2
mv sherpa-onnx-whisper-turbo models/whisper-turbo
```

**Note:** Whisper models in sherpa-onnx process only the first 30 seconds of audio due to architectural limitations.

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

### Library Linking Issues (sherpa-onnx)

If you encounter runtime errors like `libsherpa-onnx-c-api.so => not found` or `fatal runtime error: Rust cannot catch foreign exceptions`, this indicates that the sherpa-onnx C library is not found at runtime.

**Solution:**

1. **Locate the sherpa-onnx library:** Find where the library was installed. Common locations:
   ```bash
   # Check if you have a working installation (e.g., from desktop-asr project)
   find /home/$USER -name "libsherpa-onnx-c-api.so" 2>/dev/null
   ```

2. **Set library path before running:**
   ```bash
   export LD_LIBRARY_PATH="/path/to/sherpa/lib:$LD_LIBRARY_PATH"
   cargo run
   ```

3. **For permanent solution, copy to system location:**
   ```bash
   sudo cp /path/to/libsherpa-onnx-c-api.so /usr/local/lib/
   sudo ldconfig
   ```

4. **Example with working desktop-asr setup:**
   ```bash
   export LD_LIBRARY_PATH="/home/aivo/dev2/desktop-asr/dist/lib:$LD_LIBRARY_PATH"
   cargo run --bin transcribe_with_working_models
   ```

**Note:** This issue typically occurs after a `cargo clean` rebuild or when sherpa-rs downloads/builds new binaries but doesn't place them in the system library path.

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
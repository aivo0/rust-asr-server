# WebSocket Performance Testing Tool

## Overview

This is a comprehensive performance testing tool for the ASR WebSocket server. It can establish multiple concurrent connections and stream audio in parallel to validate the server's ability to handle high-load scenarios.

## Features

- **Parallel Connection Testing**: Establish multiple WebSocket connections simultaneously
- **Real Audio Streaming**: Uses actual audio files (Estonian by default) converted to PCM and streamed in chunks
- **Configurable Parameters**: Customize via environment variables
- **Detailed Metrics**: Connection times, chunk counts, transcript reception, and more
- **Validation**: Automatically validates that transcripts are received from all connections

## Usage

### Basic Usage

```bash
cargo run --bin ws_performance_test
```

This will run the test with default configuration:
- URL: `ws://127.0.0.1:8081/ws`
- Audio file: `test_audio_30s.wav` (30 seconds of Estonian audio)
- Number of connections: 10
- Language: Estonian (`et`)
- Chunk size: 100ms

### Custom Configuration

Use environment variables to customize the test:

```bash
# Test with different number of connections
NUM_CONNECTIONS=20 cargo run --bin ws_performance_test

# Use different audio file
AUDIO_FILE=/path/to/your/audio.mp3 cargo run --bin ws_performance_test

# Test different language
LANGUAGE=en cargo run --bin ws_performance_test

# Custom WebSocket URL
WS_URL=ws://localhost:9000/ws cargo run --bin ws_performance_test

# Combine multiple options
NUM_CONNECTIONS=5 LANGUAGE=en AUDIO_FILE=test.wav cargo run --bin ws_performance_test
```

## Test Audio Preparation

The tool automatically uses ffmpeg to convert audio to 16kHz mono PCM format. Supported input formats:
- MP3
- WAV
- FLAC
- OGG
- And more (any format supported by ffmpeg)

### Creating Test Audio

To create a 30-second test file from any audio source:

```bash
ffmpeg -i input.mp3 -t 30 -ar 16000 -ac 1 test_audio_30s.wav -y
```

## Output

The tool provides detailed output including:

### Summary Statistics
- Total connections (successful/failed)
- Total chunks sent
- Total transcripts received (partial and final)
- Average connection time
- Average test duration

### Per-Connection Results
For each connection, you'll see:
- Status (✓ SUCCESS, ✗ ERROR, ⚠ NO FINAL)
- Duration
- Chunks sent
- Transcripts received
- Sample of transcribed text

### Example Output

```
================================================================================
PERFORMANCE TEST SUMMARY
================================================================================
Total Connections: 10
Successful: 10 | Failed: 0
--------------------------------------------------------------------------------
Total chunks sent: 3000
Total transcripts received: 50
Total final transcripts: 10
Average connection time: 0ms
Average total duration: 15434ms
--------------------------------------------------------------------------------
Individual Connection Results:
--------------------------------------------------------------------------------
[✓ SUCCESS] Connection  0 | Duration: 15433ms | Chunks: 300 | Transcripts:   5 (1 final) | Text: '...'
[✓ SUCCESS] Connection  1 | Duration: 15433ms | Chunks: 300 | Transcripts:   5 (1 final) | Text: '...'
...
================================================================================
✓ ALL TESTS PASSED: All connections received transcripts successfully!
================================================================================
```

## Exit Codes

- `0`: All tests passed (all connections received transcripts)
- `1`: Some tests failed (errors or missing transcripts)

## Integration with CI/CD

The tool is designed to work in automated testing environments:

```bash
# Run test and check exit code
if cargo run --bin ws_performance_test; then
    echo "Performance test passed"
else
    echo "Performance test failed"
    exit 1
fi
```

## Performance Validation

The test validates:

1. **Connection Stability**: All connections establish successfully
2. **Parallel Processing**: Server handles multiple streams simultaneously
3. **Thread Pool Usage**: Server uses Rayon thread pool for parallel ASR
4. **Data Integrity**: All audio chunks are sent and acknowledged
5. **Response Quality**: Server sends back transcripts for processed audio

## Extending the Tool

The tool is designed to be extensible. To add new test scenarios:

1. Modify `PerformanceTestConfig` in `tests/ws_performance_test.rs`
2. Add new test parameters
3. Update the `from_env()` method to read new environment variables
4. Add validation logic in `PerformanceTest::run()`

## Troubleshooting

### No Transcripts Received

- **Check audio format**: Ensure audio is in a compatible format
- **Check language setting**: Make sure the language matches the audio content
- **Check server logs**: Look for ASR processing errors
- **Verify VAD settings**: Voice Activity Detection might filter out audio

### Connection Failures

- **Check server is running**: Ensure the ASR server is started
- **Verify URL**: Make sure the WebSocket URL is correct
- **Check firewall**: Ensure the port is accessible
- **Review server capacity**: Server might be at max connection limit

### Slow Performance

- **Check system resources**: Monitor CPU and memory usage
- **Adjust chunk size**: Try larger chunks for better throughput
- **Reduce connections**: Start with fewer connections and scale up
- **Check audio file size**: Very large files take longer to process

## Technical Details

### Audio Processing Flow

1. Audio file is loaded and converted to PCM using ffmpeg
2. PCM data is split into chunks (default 100ms)
3. Each chunk is base64-encoded for WebSocket transmission
4. Chunks are sent with a realistic delay to simulate streaming
5. Server processes chunks in real-time using ASR models
6. Transcripts are received asynchronously via WebSocket

### Concurrency Model

- Each connection runs in its own Tokio task
- Audio sending and transcript receiving happen concurrently
- All connections are launched in parallel
- The tool waits for all connections to complete before reporting results

### Metrics Collection

- Connection establishment time
- Total test duration per connection
- Chunk transmission count
- Transcript reception count (partial and final)
- Error tracking
- Final transcript text for validation
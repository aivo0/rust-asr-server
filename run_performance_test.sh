#!/bin/bash

# WebSocket Performance Test Runner
# This script runs the performance test with configurable parameters

set -e

# Default values
NUM_CONNECTIONS=${NUM_CONNECTIONS:-10}
AUDIO_FILE=${AUDIO_FILE:-"test_audio_30s.wav"}
LANGUAGE=${LANGUAGE:-"et"}
WS_URL=${WS_URL:-"ws://127.0.0.1:8081/ws"}

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "========================================="
echo "WebSocket Performance Test"
echo "========================================="
echo "Configuration:"
echo "  WebSocket URL: $WS_URL"
echo "  Audio File: $AUDIO_FILE"
echo "  Connections: $NUM_CONNECTIONS"
echo "  Language: $LANGUAGE"
echo "========================================="
echo ""

# Check if audio file exists
if [ ! -f "$AUDIO_FILE" ]; then
    echo -e "${RED}Error: Audio file not found: $AUDIO_FILE${NC}"
    echo ""
    echo "Available audio files:"
    ls -1 *.wav *.mp3 2>/dev/null || echo "No audio files found in current directory"
    exit 1
fi

# Check if server is running
if ! curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8081/ > /dev/null 2>&1; then
    echo -e "${YELLOW}Warning: Server might not be running on port 8081${NC}"
    echo "Start the server with: cargo run --bin rust-asr-server"
    echo ""
fi

# Run the test
echo -e "${GREEN}Starting performance test...${NC}"
echo ""

export NUM_CONNECTIONS
export AUDIO_FILE
export LANGUAGE
export WS_URL

if cargo run --bin ws_performance_test 2>&1; then
    echo ""
    echo -e "${GREEN}✓ Performance test completed successfully!${NC}"
    exit 0
else
    echo ""
    echo -e "${RED}✗ Performance test failed!${NC}"
    exit 1
fi
#!/bin/bash
set -e

INPUT_AUDIO="/home/aivo/dev2/data/data/et/ringvaade-2033-320571.et.OS.flac"
CHUNK_DIR="/tmp/audio_chunks_et"
CHUNK_DURATION=30

echo "=========================================="
echo "Recreating All Audio Chunks"
echo "=========================================="

# Clean and recreate chunk directory
rm -rf "$CHUNK_DIR"
mkdir -p "$CHUNK_DIR"

# Get total duration
TOTAL_DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$INPUT_AUDIO")
echo "Total duration: $TOTAL_DURATION seconds"

# Calculate number of chunks needed (ceiling division)
NUM_CHUNKS=$(echo "scale=0; ($TOTAL_DURATION / $CHUNK_DURATION)" | bc)
NUM_CHUNKS=$((NUM_CHUNKS + 1))
echo "Creating $NUM_CHUNKS chunks of ${CHUNK_DURATION}s each..."
echo ""

# Create all chunks
for ((i=0; i<NUM_CHUNKS; i++)); do
    START_TIME=$((i * CHUNK_DURATION))
    CHUNK_FILE=$(printf "%s/chunk_%04d.wav" "$CHUNK_DIR" "$i")

    printf "[%d/%d] Creating chunk_%04d.wav (start=%ds)... " $((i+1)) "$NUM_CHUNKS" "$i" "$START_TIME"

    ffmpeg -i "$INPUT_AUDIO" \
        -ss "$START_TIME" \
        -t "$CHUNK_DURATION" \
        -ar 16000 \
        -ac 1 \
        -y \
        "$CHUNK_FILE" 2>&1 | grep -q "time=" && echo "✓" || echo "✗"
done

# Verify all chunks were created
CREATED_CHUNKS=$(ls -1 "$CHUNK_DIR"/chunk_*.wav 2>/dev/null | wc -l)
echo ""
echo "=========================================="
echo "✓ Chunk Creation Complete!"
echo "=========================================="
echo "Expected: $NUM_CHUNKS chunks"
echo "Created:  $CREATED_CHUNKS chunks"

if [ "$CREATED_CHUNKS" -eq "$NUM_CHUNKS" ]; then
    echo "Status: SUCCESS - All chunks created"
    exit 0
else
    echo "Status: ERROR - Chunk count mismatch!"
    exit 1
fi

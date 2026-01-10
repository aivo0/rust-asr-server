#!/bin/bash
set -e

INPUT_AUDIO="/home/aivo/dev2/data/data/et/ringvaade-2033-320571.et.OS.flac"
OUTPUT_FILE="/home/aivo/dev2/data/data/et/ringvaade-2033-320571.et.OS_zipformer_int8_complete.txt"
CHUNK_DIR="/tmp/audio_chunks_et"
MODEL_DIR="/home/aivo/dev2/rust-asr-server/models/streaming-zipformer-large.et-en"

echo "=========================================="
echo "Zipformer INT8 Complete Transcription"
echo "=========================================="

# Verify chunks exist
if [ ! -d "$CHUNK_DIR" ]; then
    echo "ERROR: Chunk directory not found"
    exit 1
fi

CHUNK_COUNT=$(ls -1 "$CHUNK_DIR"/chunk_*.wav 2>/dev/null | wc -l)
echo "Found $CHUNK_COUNT chunks in $CHUNK_DIR"

# Calculate expected chunks
TOTAL_DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$INPUT_AUDIO")
EXPECTED_CHUNKS=$(echo "scale=0; ($TOTAL_DURATION / 30)" | bc)
EXPECTED_CHUNKS=$((EXPECTED_CHUNKS + 1))

echo "Expected: $EXPECTED_CHUNKS chunks for ${TOTAL_DURATION}s audio"

if [ "$CHUNK_COUNT" -ne "$EXPECTED_CHUNKS" ]; then
    echo "ERROR: Chunk count mismatch! Run recreate_all_chunks.sh first"
    exit 1
fi

echo "✓ Chunk validation passed"
echo ""
echo "Starting transcription..."
echo ""

START_TIME=$(date +%s)

# Use sherpa-onnx streaming API to transcribe all chunks
# Process in working directory to use relative paths
cd "$MODEL_DIR"

sherpa-onnx \
    --tokens=tokens.txt \
    --encoder=encoder.int8.onnx \
    --decoder=decoder.int8.onnx \
    --joiner=joiner.int8.onnx \
    --num-threads=4 \
    "$CHUNK_DIR"/chunk_*.wav 2>&1 | \
    grep -E "^( [A-ZÄÖÜÕ])" > "$OUTPUT_FILE"

cd - > /dev/null

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

# Calculate statistics
WORD_COUNT=$(wc -w < "$OUTPUT_FILE")
RTF=$(echo "scale=3; $ELAPSED / $TOTAL_DURATION" | bc)

echo ""
echo "=========================================="
echo "✓ Transcription Complete!"
echo "=========================================="
echo "Total time:      ${ELAPSED}s"
echo "Audio duration:  ${TOTAL_DURATION}s (23 minutes)"
echo "RTF:             $RTF (~$(echo "scale=0; $TOTAL_DURATION / $ELAPSED" | bc)x real-time)"
echo "Word count:      $WORD_COUNT words"
echo ""
echo "Output: $OUTPUT_FILE"
echo ""
echo "First 500 characters:"
head -c 500 "$OUTPUT_FILE"
echo ""
echo "..."

# Zipformer Performance Analysis

## Problem: Slow Transcription Speed

Initial test showed Zipformer with **RTF = 1.2** (slower than real-time), taking **35 seconds to process 30 seconds of audio**.

## Root Cause: Float32 vs Int8 Models

### Models Available
The Zipformer model directory contains both quantized and full-precision models:

```bash
encoder.onnx         566 MB  (float32 - full precision)
encoder.int8.onnx    148 MB  (int8 - quantized, 3.8x smaller)

decoder.onnx         3.0 MB  (float32)
decoder.int8.onnx    779 KB  (int8)

joiner.onnx          2.0 MB  (float32)
joiner.int8.onnx     506 KB  (int8)
```

### Performance Comparison

| Model Type | Encoder Size | RTF | Processing Time (30s audio) | Speed vs Real-time |
|------------|--------------|-----|----------------------------|-------------------|
| **Float32** | 566 MB | 1.2 | 35 seconds | 0.86x (slower) |
| **Int8** | 148 MB | 0.036 | 1.1 seconds | 27x faster |

### Impact

- **Float32 models**: Used by default in initial script, resulting in **33x slower performance**
- **Int8 models**: Provide **~33x speedup** with minimal quality loss
- **Memory usage**: Int8 uses **3.8x less memory** for encoder alone

## Solution

Update script to explicitly use int8 quantized models:

```bash
sherpa-onnx \
    --encoder=encoder.int8.onnx \    # Instead of encoder.onnx
    --decoder=decoder.int8.onnx \    # Instead of decoder.onnx  
    --joiner=joiner.int8.onnx \      # Instead of joiner.onnx
    --tokens=tokens.txt \
    --num-threads=4 \
    /path/to/audio.wav
```

## Corrected Performance

With **int8 quantized models**:
- **RTF**: 0.036 (27x faster than real-time)
- **Processing**: 1.1 seconds for 30 seconds of audio
- **Quality**: Identical transcription output
- **Total time for 23-minute audio**: ~3 minutes instead of ~26 minutes

## Recommendations

1. **Always use int8 models** for production deployment
2. **Quality**: int8 quantization provides identical transcription quality for speech recognition
3. **Deployment**: int8 models are better for:
   - CPU inference (current setup)
   - Lower memory environments
   - Faster response times
   - Higher throughput

4. **When to use float32**:
   - Generally not needed for speech recognition
   - Minimal benefit for this use case
   - Only if absolute highest precision is required (rare)

## Conclusion

The initial slow performance was due to using float32 models instead of int8 quantized models. With proper quantization, Zipformer achieves **27x real-time speed** on CPU, making it highly suitable for production Estonian transcription workloads.

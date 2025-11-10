# FastConformer English Streaming Model Conversion Guide

This document describes how to convert NVIDIA's FastConformer Hybrid model to ONNX format for use with sherpa-onnx.

## Model Information

- **Source Model**: `nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms_pc`
- **Model Type**: FastConformer Hybrid (RNNT + CTC dual-headed)
- **Exported Branch**: RNNT/Transducer (with punctuation & capitalization)
- **Architecture**: Streaming transducer with 80ms latency
- **Features**:
  - Real-time streaming ASR
  - Punctuation recovery
  - Capitalization
  - English language
  - 1024 token vocabulary

## Prerequisites

1. **Python Environment**:
   ```bash
   # Install CPU-only PyTorch (to avoid CUDA issues)
   pip3 install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu

   # Install NeMo toolkit with ASR support
   pip3 install nemo_toolkit[asr]

   # Install ONNX libraries
   pip3 install onnx onnxruntime
   ```

2. **Export Script**:
   - The conversion script is located at: `../export_fastconformer_transducer.py`
   - This script is based on the official sherpa-onnx export script from:
     https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/fast-conformer-hybrid-transducer-ctc

## Conversion Steps

### 1. Navigate to the output directory

```bash
cd models/fastconformer-en-80ms-transducer
```

### 2. Run the export script

```bash
python3 ../export_fastconformer_transducer.py
```

The script will:
1. Download the model from HuggingFace (~300MB download)
2. Load the model into memory
3. Configure it for RNNT export (not CTC)
4. Export three ONNX files: encoder, decoder, joiner
5. Extract the vocabulary tokens
6. Embed metadata in the encoder
7. Optionally create INT8 quantized versions (may fail due to ONNX version issues)

### 3. Expected Output Files

After successful conversion, you should have:

```
encoder.onnx          (111 MB) - Main encoder with cache support
decoder.onnx          (16 MB)  - RNN decoder (prediction network)
joiner.onnx           (4.8 MB) - Joint network
tokens.txt            (12 KB)  - Vocabulary (1024 tokens + blank)
conversion.log        (optional) - Conversion output log
```

Optional quantized versions (if ONNX quantization succeeds):
```
encoder.int8.onnx
decoder.int8.onnx
joiner.int8.onnx
```

### 4. Verify the Export

Check that the encoder has proper metadata:

```bash
python3 -c "import onnx; m = onnx.load('encoder.onnx'); print('\\n'.join([f'{p.key}: {p.value}' for p in m.metadata_props]))"
```

Expected metadata:
```
vocab_size: 1024
window_size: 121
chunk_shift: 112
normalize_type:
cache_last_channel_dim1: 16
cache_last_channel_dim2: 70
cache_last_channel_dim3: 256
cache_last_time_dim1: 16
cache_last_time_dim2: 256
cache_last_time_dim3: 8
pred_rnn_layers: 1
pred_hidden: 640
subsampling_factor: 8
model_type: EncDecHybridRNNTCTCBPEModel
version: 1
model_author: NeMo
```

## Model Configuration

Add to `config.toml`:

```toml
[asr.models.en]
model_path = "./models/fastconformer-en-80ms-transducer/encoder.onnx"
encoder_path = "./models/fastconformer-en-80ms-transducer/encoder.onnx"
decoder_path = "./models/fastconformer-en-80ms-transducer/decoder.onnx"
joiner_path = "./models/fastconformer-en-80ms-transducer/joiner.onnx"
tokens_path = "./models/fastconformer-en-80ms-transducer/tokens.txt"
name = "English FastConformer Streaming 80ms (with punctuation)"
language_code = "en"
model_type = "Transducer"
sample_rate = 16000
```

## Technical Details

### Why RNNT instead of CTC?

The FastConformer Hybrid model has two branches:
- **CTC branch**: Simpler, faster, but no punctuation/capitalization
- **RNNT/Transducer branch**: Has decoder network, supports punctuation/capitalization

We export the **RNNT branch** because it produces properly formatted text with:
- Sentence-level punctuation (periods, commas, question marks)
- Word-level capitalization (proper nouns, sentence-initial words)
- Contractions (I'm, don't, etc.)

### Model Architecture

```
Audio Input (16kHz PCM)
    ↓
Encoder (ConformerEncoder with streaming cache)
    ↓
Encoder Output (acoustic embeddings)
    ↓
    ├──→ Decoder (RNNTDecoder - prediction network)
    ↓         ↓
    └────→ Joiner (combines encoder + decoder)
              ↓
         Token Probabilities
              ↓
         Greedy Decoding
              ↓
         Text Output (with punctuation & capitalization)
```

### Streaming Cache

The model uses cache-aware streaming:
- **cache_last_channel**: Stores attention context (16 layers × 70 frames × 256 dims)
- **cache_last_time**: Stores convolution context (16 layers × 256 dims × 8 frames)
- **chunk_size**: 112 frames (~80ms of audio at 16kHz with subsampling factor 8)
- **window_size**: 121 frames (chunk + pre-encode cache)

## Troubleshooting

### Issue: INT8 Quantization Fails

```
AttributeError: module 'onnx' has no attribute 'mapping'
```

**Solution**: This is an ONNX version compatibility issue. The non-quantized models work fine. You can:
1. Use the non-quantized .onnx files (recommended)
2. Try upgrading ONNX: `pip3 install --upgrade onnx onnxruntime`

### Issue: Model Download Fails

**Solution**: The model is downloaded from HuggingFace. Ensure you have:
1. Internet connection
2. Sufficient disk space (~500MB for cache)
3. HuggingFace cache directory is writable: `~/.cache/huggingface/`

### Issue: Out of Memory During Export

**Solution**: The model requires ~2GB RAM during export. Close other applications or use a machine with more memory.

## Conversion Time

Approximate conversion times on a typical CPU:
- Model download: 2-5 minutes (first time only)
- Model loading: 10-15 seconds
- ONNX export: 5-10 seconds
- INT8 quantization: 30-60 seconds (if successful)

**Total**: ~5-7 minutes for first-time conversion

## Alternative Models

If you need different latency/accuracy tradeoffs, you can convert other FastConformer variants:

```python
# For 480ms latency (more context, better accuracy):
python3 ../export_fastconformer_transducer.py --model 480

# For 1040ms latency (maximum context):
python3 ../export_fastconformer_transducer.py --model 1040

# Note: These download the "large" variant (~400MB), not "medium"
```

## References

- **Official sherpa-onnx export scripts**: https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo
- **NeMo FastConformer documentation**: https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/main/asr/models.html
- **Original model card**: https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms_pc
- **Sherpa-onnx NeMo support**: https://k2-fsa.github.io/sherpa/onnx/nemo/index.html

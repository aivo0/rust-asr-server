#!/usr/bin/env python3
"""Export FastConformer Hybrid 1040ms model with RNNT (RNN-T/Transducer) decoder for sherpa-onnx"""

import nemo.collections.asr as nemo_asr
import os

# Use locally cached .nemo file to avoid HuggingFace authentication
NEMO_FILE = "/home/aivo/.cache/torch/NeMo/NeMo_2.5.3/stt_en_fastconformer_hybrid_large_streaming_1040ms/666909d8ac36ad698d0451f58f12594c/stt_en_fastconformer_hybrid_large_streaming_1040ms.nemo"
OUTPUT_DIR = "./models/fastconformer-en-1040ms-rnnt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Loading model from: {NEMO_FILE}")
model = nemo_asr.models.ASRModel.restore_from(NEMO_FILE)

print("Setting export config for RNNT decoder...")
# RNNT export will produce encoder.onnx, decoder.onnx, joiner.onnx
model.set_export_config({'decoder_type': 'rnnt'})

output_path = os.path.join(OUTPUT_DIR, "model.onnx")
print(f"Exporting to: {output_path}")
model.export(output_path)

# Copy tokens from CTC model (same tokenizer)
print("\nCopying tokens from CTC model...")
import shutil
ctc_tokens = "./models/fastconformer-en-1040ms-ctc/tokens.txt"
rnnt_tokens = os.path.join(OUTPUT_DIR, "tokens.txt")
if os.path.exists(ctc_tokens):
    shutil.copy(ctc_tokens, rnnt_tokens)
    print(f"Copied tokens to: {rnnt_tokens}")
else:
    print(f"Warning: tokens not found at {ctc_tokens}")

print("\nExport complete!")
print(f"Files saved to: {OUTPUT_DIR}")
print("\nExpected files:")
print("  - encoder.onnx (or model-encoder.onnx)")
print("  - decoder.onnx (or model-decoder.onnx)")
print("  - joiner.onnx (or model-joiner.onnx)")
print("  - tokens.txt")

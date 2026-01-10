#!/usr/bin/env python3
"""Export FastConformer Hybrid 1040ms model with CTC decoder for sherpa-onnx"""

import nemo.collections.asr as nemo_asr
import os

# Use locally cached .nemo file to avoid HuggingFace authentication
NEMO_FILE = "/home/aivo/.cache/torch/NeMo/NeMo_2.5.3/stt_en_fastconformer_hybrid_large_streaming_1040ms/666909d8ac36ad698d0451f58f12594c/stt_en_fastconformer_hybrid_large_streaming_1040ms.nemo"
OUTPUT_DIR = "./models/fastconformer-en-1040ms-ctc"

print(f"Loading model from: {NEMO_FILE}")
model = nemo_asr.models.ASRModel.restore_from(NEMO_FILE)

print("Setting export config for CTC decoder...")
model.set_export_config({'decoder_type': 'ctc'})

output_path = os.path.join(OUTPUT_DIR, "model.onnx")
print(f"Exporting to: {output_path}")
model.export(output_path)

# Also export tokens
print("Copying tokens...")
import shutil
tokens_src = None
for path in [
    "/home/aivo/.cache/torch/NeMo/NeMo_2.5.3/stt_en_fastconformer_hybrid_large_streaming_1040ms/666909d8ac36ad698d0451f58f12594c/",
    "/home/aivo/.cache/torch/NeMo/NeMo_2.0.0/stt_en_fastconformer_hybrid_large_streaming_1040ms/666909d8ac36ad698d0451f58f12594c/"
]:
    if os.path.exists(path):
        # Extract tokens from the nemo file
        import tarfile
        nemo_file = os.path.join(path, "stt_en_fastconformer_hybrid_large_streaming_1040ms.nemo")
        if os.path.exists(nemo_file):
            with tarfile.open(nemo_file, 'r') as tar:
                for member in tar.getnames():
                    if 'tokenizer' in member.lower() or 'vocab' in member.lower() or member.endswith('.txt'):
                        print(f"  Found: {member}")
            break

print("\nExport complete!")
print(f"Model saved to: {output_path}")
print("\nNext steps:")
print("1. Generate tokens.txt from the model's tokenizer")
print("2. Add metadata using sherpa-onnx's add-model-metadata.py")

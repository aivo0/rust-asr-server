#!/usr/bin/env python3
"""Export FastConformer Hybrid 80ms model with CTC decoder for sherpa-onnx"""

import nemo.collections.asr as nemo_asr
import onnx
import os

# Use locally cached .nemo file (downloaded from HuggingFace previously)
NEMO_FILE = "/home/aivo/.cache/huggingface/hub/models--nvidia--stt_en_fastconformer_hybrid_medium_streaming_80ms_pc/snapshots/915199e407dab61188ead46b7d8fd05596ea77f1/stt_en_fastconformer_hybrid_medium_streaming_80ms_pc.nemo"
OUTPUT_DIR = "./models/fastconformer-en-80ms-ctc"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Loading model from: {NEMO_FILE}")
model = nemo_asr.models.ASRModel.restore_from(NEMO_FILE)

print("Setting export config for CTC decoder...")
model.set_export_config({'decoder_type': 'ctc'})

output_path = os.path.join(OUTPUT_DIR, "model.onnx")
print(f"Exporting to: {output_path}")
model.export(output_path)

# Export tokens from tokenizer with sherpa-onnx format (token id)
tokens_path = os.path.join(OUTPUT_DIR, "tokens.txt")
vocab = model.tokenizer.vocab
with open(tokens_path, 'w') as f:
    for i, token in enumerate(vocab):
        f.write(f"{token} {i}\n")
    # Add blank token at the end (required by sherpa-onnx CTC)
    f.write(f"<blk> {len(vocab)}\n")

print(f"Tokens saved to: {tokens_path}")
print(f"Vocabulary size: {len(vocab)} + blank")

# Add metadata for sherpa-onnx (based on 80ms transducer encoder)
print("Adding sherpa-onnx metadata...")
onnx_model = onnx.load(output_path)
metadata = {
    'vocab_size': '1024',
    'window_size': '121',
    'chunk_shift': '112',
    'normalize_type': '',
    'cache_last_channel_dim1': '16',
    'cache_last_channel_dim2': '70',
    'cache_last_channel_dim3': '256',
    'cache_last_time_dim1': '16',
    'cache_last_time_dim2': '256',
    'cache_last_time_dim3': '8',
    'subsampling_factor': '8',
    'model_type': 'EncDecHybridRNNTCTCBPEModel',
    'version': '1',
    'model_author': 'NeMo',
    'url': 'https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms_pc',
    'comment': 'CTC branch - window_size=121, chunk_shift=112 (80ms latency)'
}

# Clear existing and add new metadata
while len(onnx_model.metadata_props) > 0:
    onnx_model.metadata_props.pop()
for key, value in metadata.items():
    onnx_model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
onnx.save(onnx_model, output_path)

print("Export complete!")

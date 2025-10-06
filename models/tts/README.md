# TTS Models

This directory contains text-to-speech models for the rust-asr-server.

## Estonian TTS Model (Coqui VITS)

The default Estonian TTS model is based on Coqui AI's VITS model trained on CommonVoice data.

### Download Instructions

1. Download the Estonian VITS model from Hugging Face:

```bash
cd models/tts/vits-coqui-et-cv

# Download model file (71 MB)
wget https://huggingface.co/csukuangfj/vits-coqui-et-cv/resolve/main/model.onnx

# Download tokens file
wget https://huggingface.co/csukuangfj/vits-coqui-et-cv/resolve/main/tokens.txt

# Download lexicon (if available)
wget https://huggingface.co/csukuangfj/vits-coqui-et-cv/resolve/main/lexicon.txt

# Download espeak-ng data (required for phonemization)
wget https://huggingface.co/csukuangfj/vits-coqui-et-cv/resolve/main/espeak-ng-data.tar.bz2
tar -xjf espeak-ng-data.tar.bz2
rm espeak-ng-data.tar.bz2
```

### Directory Structure

After downloading, your directory should look like:

```
models/tts/vits-coqui-et-cv/
├── model.onnx
├── tokens.txt
├── lexicon.txt (optional)
└── espeak-ng-data/ (directory)
```

## Additional Voice Models

### Piper Voices (Multi-language)

For other European languages, you can download Piper TTS models:

```bash
# Example: Download a Piper model for German
mkdir -p models/tts/piper-de
cd models/tts/piper-de

# Visit https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
# and download the desired vits-piper model
```

Available Piper languages include:
- German (de)
- French (fr)
- Spanish (es)
- Italian (it)
- Dutch (nl)
- Polish (pl)
- Russian (ru)
- Ukrainian (uk)
- Finnish (fi)
- Swedish (sv)
- And many more...

### MMS-TTS Models (1000+ languages)

Facebook's MMS-TTS models support over 1000 languages. However, Estonian is not currently available in the pre-converted models.

For other languages, you can download from:
https://github.com/willwade/mms-tts-multilingual-models-onnx

## Model Configuration

To add a new voice model, update your `config.toml`:

```toml
[tts]
default_voice = "et-cv"
provider = "cpu"
num_threads = 4
sample_rate = 22050

[tts.voices.et-cv]
model_path = "./models/tts/vits-coqui-et-cv/model.onnx"
tokens_path = "./models/tts/vits-coqui-et-cv/tokens.txt"
lexicon_path = "./models/tts/vits-coqui-et-cv/lexicon.txt"
data_dir = "./models/tts/vits-coqui-et-cv/espeak-ng-data"
name = "Estonian (CommonVoice)"
language_code = "et"
sample_rate = 22050
```

## Model Information

### Estonian VITS Model
- **Source**: https://huggingface.co/csukuangfj/vits-coqui-et-cv
- **Training Data**: CommonVoice Estonian dataset
- **Sample Rate**: 22050 Hz
- **Model Size**: ~71 MB
- **Quality**: Good for general Estonian text-to-speech
- **Format**: ONNX (compatible with sherpa-onnx)

## Testing Your Model

Once downloaded, you can test the TTS service by connecting to the WebSocket endpoint:

```javascript
const ws = new WebSocket('ws://localhost:8081/ws/tts');

ws.onopen = () => {
    // Start TTS session
    ws.send(JSON.stringify({
        type: 'start',
        voice: 'et-cv'
    }));
};

ws.onmessage = (event) => {
    const message = JSON.parse(event.data);

    if (message.type === 'ready') {
        // Synthesize text
        ws.send(JSON.stringify({
            type: 'synthesize',
            text: 'Tere! Kuidas läheb?'
        }));
    }

    if (message.type === 'audio') {
        // Decode base64 audio and play
        const audioData = atob(message.data);
        // ... play audio
    }
};
```

## Troubleshooting

### Missing espeak-ng-data

If you get an error about missing espeak-ng-data, ensure you've downloaded and extracted it properly:

```bash
cd models/tts/vits-coqui-et-cv
ls -la espeak-ng-data/
```

### Model Not Found

Ensure the model paths in your config match the actual file locations.

### Audio Quality Issues

The Estonian model is trained at 22050 Hz. Make sure your client expects this sample rate.

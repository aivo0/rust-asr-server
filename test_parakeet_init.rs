use sherpa_rs::sherpa_rs_sys;
use std::ffi::CString;
use std::ptr::null;

fn main() {
    println!("Testing Parakeet TDT initialization...");

    let encoder = CString::new("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx").unwrap();
    let decoder = CString::new("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/decoder.int8.onnx").unwrap();
    let joiner = CString::new("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/joiner.int8.onnx").unwrap();
    let tokens = CString::new("./models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/tokens.txt").unwrap();
    let provider = CString::new("cpu").unwrap();
    let model_type = CString::new("nemo_transducer").unwrap();
    let decoding_method = CString::new("greedy_search").unwrap();

    let transducer_config = sherpa_rs_sys::SherpaOnnxOfflineTransducerModelConfig {
        encoder: encoder.as_ptr(),
        decoder: decoder.as_ptr(),
        joiner: joiner.as_ptr(),
    };

    let model_config = sherpa_rs_sys::SherpaOnnxOfflineModelConfig {
        num_threads: 4,
        debug: 0,
        provider: provider.as_ptr(),
        transducer: transducer_config,
        tokens: tokens.as_ptr(),
        model_type: model_type.as_ptr(),
        bpe_vocab: null(),
        modeling_unit: null(),
        paraformer: sherpa_rs_sys::SherpaOnnxOfflineParaformerModelConfig { model: null() },
        tdnn: sherpa_rs_sys::SherpaOnnxOfflineTdnnModelConfig { model: null() },
        fire_red_asr: sherpa_rs_sys::SherpaOnnxOfflineFireRedAsrModelConfig {
            encoder: null(),
            decoder: null(),
        },
        telespeech_ctc: null(),
        nemo_ctc: sherpa_rs_sys::SherpaOnnxOfflineNemoEncDecCtcModelConfig { model: null() },
        whisper: sherpa_rs_sys::SherpaOnnxOfflineWhisperModelConfig {
            encoder: null(),
            decoder: null(),
            language: null(),
            task: null(),
            tail_paddings: 0,
        },
        sense_voice: sherpa_rs_sys::SherpaOnnxOfflineSenseVoiceModelConfig {
            language: null(),
            model: null(),
            use_itn: 0,
        },
        moonshine: sherpa_rs_sys::SherpaOnnxOfflineMoonshineModelConfig {
            preprocessor: null(),
            encoder: null(),
            uncached_decoder: null(),
            cached_decoder: null(),
        },
        dolphin: sherpa_rs_sys::SherpaOnnxOfflineDolphinModelConfig {
            model: null(),
        },
    };

    let recognizer_config = sherpa_rs_sys::SherpaOnnxOfflineRecognizerConfig {
        model_config,
        decoding_method: decoding_method.as_ptr(),
        blank_penalty: 0.0,
        feat_config: sherpa_rs_sys::SherpaOnnxFeatureConfig {
            sample_rate: 16000,
            feature_dim: 80,
        },
        hotwords_file: null(),
        hotwords_score: 0.0,
        lm_config: sherpa_rs_sys::SherpaOnnxOfflineLMConfig {
            model: null(),
            scale: 0.0,
        },
        max_active_paths: 4,
        rule_fars: null(),
        rule_fsts: null(),
        hr: sherpa_rs_sys::SherpaOnnxHomophoneReplacerConfig {
            dict_dir: null(),
            lexicon: null(),
            rule_fsts: null(),
        },
    };

    println!("Creating recognizer...");
    let recognizer_ptr = unsafe {
        sherpa_rs_sys::SherpaOnnxCreateOfflineRecognizer(&recognizer_config)
    };

    if recognizer_ptr.is_null() {
        println!("ERROR: Failed to create recognizer (got null pointer)");
    } else {
        println!("SUCCESS: Recognizer created successfully!");
        unsafe {
            sherpa_rs_sys::SherpaOnnxDestroyOfflineRecognizer(recognizer_ptr);
        }
        println!("Recognizer destroyed cleanly");
    }
}

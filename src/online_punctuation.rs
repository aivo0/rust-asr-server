//! Online punctuation using CNN-BiLSTM model (English-only)
//!
//! This wraps the sherpa-onnx Online punctuation API which supports
//! the English CNN-BiLSTM model (sherpa-onnx-online-punct-en-2024-08-06)

use std::ffi::{CStr, CString};
use anyhow::{Result, bail};
use sherpa_rs::sherpa_rs_sys;

pub struct OnlinePunctuationConfig {
    pub model_path: String,
    pub bpe_vocab_path: String,
    pub num_threads: i32,
    pub provider: String,
}

pub struct OnlinePunctuation {
    punctuation: *const sherpa_rs_sys::SherpaOnnxOnlinePunctuation,
}

unsafe impl Send for OnlinePunctuation {}
unsafe impl Sync for OnlinePunctuation {}

impl OnlinePunctuation {
    pub fn new(config: OnlinePunctuationConfig) -> Result<Self> {
        let model = CString::new(config.model_path)?;
        let bpe_vocab = CString::new(config.bpe_vocab_path)?;
        let provider = CString::new(config.provider)?;

        let sherpa_config = sherpa_rs_sys::SherpaOnnxOnlinePunctuationConfig {
            model: sherpa_rs_sys::SherpaOnnxOnlinePunctuationModelConfig {
                cnn_bilstm: model.as_ptr(),
                bpe_vocab: bpe_vocab.as_ptr(),
                num_threads: config.num_threads,
                debug: 0,
                provider: provider.as_ptr(),
            },
        };

        let punctuation = unsafe {
            sherpa_rs_sys::SherpaOnnxCreateOnlinePunctuation(&sherpa_config)
        };

        if punctuation.is_null() {
            bail!("Failed to create online punctuation model");
        }

        Ok(Self { punctuation })
    }

    pub fn add_punctuation(&self, text: &str) -> String {
        let text_cstr = match CString::new(text) {
            Ok(s) => s,
            Err(_) => return text.to_string(),
        };

        unsafe {
            let result_ptr = sherpa_rs_sys::SherpaOnnxOnlinePunctuationAddPunct(
                self.punctuation,
                text_cstr.as_ptr(),
            );

            if result_ptr.is_null() {
                return text.to_string();
            }

            let result = CStr::from_ptr(result_ptr)
                .to_string_lossy()
                .to_string();

            sherpa_rs_sys::SherpaOnnxOnlinePunctuationFreeText(result_ptr);

            result
        }
    }
}

impl Drop for OnlinePunctuation {
    fn drop(&mut self) {
        unsafe {
            sherpa_rs_sys::SherpaOnnxDestroyOnlinePunctuation(self.punctuation);
        }
    }
}

// Audio format conversion utilities for Whisper processing
use anyhow::{anyhow, Result};
use hound::{WavSpec, WavWriter};
use rubato::{Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction};
use std::ffi::CString;
use std::fs::File;
use std::path::{Path, PathBuf};
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use tempfile::NamedTempFile;

pub struct AudioConverter {
    target_sample_rate: u32,
}

impl AudioConverter {
    pub fn new(target_sample_rate: u32) -> Self {
        Self { target_sample_rate }
    }

    /// Convert any audio file (FLAC, MP3, WAV, etc.) to WAV format suitable for Whisper
    /// Returns the path to the temporary WAV file
    pub fn convert_to_wav(&self, input_path: &Path) -> Result<PathBuf> {
        // Load and decode the audio file
        let (samples, sample_rate, channels) = self.load_audio_file(input_path)?;

        // Convert to mono if needed
        let mono_samples = if channels == 1 {
            samples
        } else {
            self.convert_to_mono(samples, channels)?
        };

        // Resample if needed
        let resampled_samples = if sample_rate != self.target_sample_rate {
            self.resample_audio(mono_samples, sample_rate, self.target_sample_rate)?
        } else {
            mono_samples
        };

        // Write to temporary WAV file
        let temp_file = NamedTempFile::new()?;
        let wav_path = temp_file.path().with_extension("wav");

        // Keep the temp file alive by moving it
        let _temp_file = temp_file.persist(&wav_path)?;

        self.write_wav_file(&wav_path, &resampled_samples, self.target_sample_rate)?;

        Ok(wav_path)
    }

    /// Load audio file using Symphonia
    fn load_audio_file(&self, path: &Path) -> Result<(Vec<f32>, u32, u32)> {
        let file = File::open(path)?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());

        let mut hint = Hint::new();
        if let Some(extension) = path.extension() {
            if let Some(extension_str) = extension.to_str() {
                hint.with_extension(extension_str);
            }
        }

        let meta_opts = MetadataOptions::default();
        let fmt_opts = FormatOptions::default();

        let probed = symphonia::default::get_probe()
            .format(&hint, mss, &fmt_opts, &meta_opts)?;

        let mut format = probed.format;
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or_else(|| anyhow!("No supported audio tracks found"))?;

        let dec_opts = DecoderOptions::default();
        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &dec_opts)?;

        let track_id = track.id;
        let mut samples = Vec::new();
        let mut sample_rate = 0;
        let mut channels = 0;

        loop {
            let packet = match format.next_packet() {
                Ok(packet) => packet,
                Err(SymphoniaError::ResetRequired) => {
                    // Reset the decoder and continue
                    decoder.reset();
                    continue;
                }
                Err(SymphoniaError::IoError(_)) => break, // End of stream
                Err(err) => return Err(anyhow!("Error reading packet: {}", err)),
            };

            if packet.track_id() != track_id {
                continue;
            }

            match decoder.decode(&packet)? {
                AudioBufferRef::F32(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    // Convert planar format to interleaved
                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push(channel[frame_idx]);
                        }
                    }
                }
                AudioBufferRef::U8(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push((channel[frame_idx] as f32 - 128.0) / 128.0);
                        }
                    }
                }
                AudioBufferRef::U16(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push((channel[frame_idx] as f32 - 32768.0) / 32768.0);
                        }
                    }
                }
                AudioBufferRef::U24(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push((channel[frame_idx].inner() as f32 - 8388608.0) / 8388608.0);
                        }
                    }
                }
                AudioBufferRef::U32(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push((channel[frame_idx] as f32 - 2147483648.0) / 2147483648.0);
                        }
                    }
                }
                AudioBufferRef::S8(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push(channel[frame_idx] as f32 / 128.0);
                        }
                    }
                }
                AudioBufferRef::S16(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push(channel[frame_idx] as f32 / 32768.0);
                        }
                    }
                }
                AudioBufferRef::S24(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push(channel[frame_idx].inner() as f32 / 8388608.0);
                        }
                    }
                }
                AudioBufferRef::S32(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push(channel[frame_idx] as f32 / 2147483648.0);
                        }
                    }
                }
                AudioBufferRef::F64(buf) => {
                    if sample_rate == 0 {
                        sample_rate = buf.spec().rate;
                        channels = buf.spec().channels.count() as u32;
                    }

                    let channel_count = buf.spec().channels.count();
                    let frame_count = buf.frames();

                    for frame_idx in 0..frame_count {
                        for ch_idx in 0..channel_count {
                            let channel = buf.chan(ch_idx);
                            samples.push(channel[frame_idx] as f32);
                        }
                    }
                }
            }
        }

        Ok((samples, sample_rate, channels))
    }

    /// Convert stereo/multi-channel audio to mono by averaging channels
    fn convert_to_mono(&self, samples: Vec<f32>, channels: u32) -> Result<Vec<f32>> {
        if channels == 1 {
            return Ok(samples);
        }

        let frames = samples.len() / channels as usize;
        let mut mono_samples = Vec::with_capacity(frames);

        for frame_idx in 0..frames {
            let mut sum = 0.0;
            for ch in 0..channels {
                sum += samples[frame_idx * channels as usize + ch as usize];
            }
            mono_samples.push(sum / channels as f32);
        }

        Ok(mono_samples)
    }

    /// Resample audio to target sample rate using high-quality resampling
    fn resample_audio(&self, samples: Vec<f32>, input_rate: u32, output_rate: u32) -> Result<Vec<f32>> {
        if input_rate == output_rate {
            return Ok(samples);
        }

        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 256,
            window: WindowFunction::BlackmanHarris2,
        };

        let mut resampler = SincFixedIn::<f32>::new(
            output_rate as f64 / input_rate as f64,
            1.0,
            params,
            samples.len(),
            1, // mono
        )?;

        let waves_in = vec![samples];
        let waves_out = resampler.process(&waves_in, None)?;

        Ok(waves_out[0].clone())
    }

    /// Write samples to WAV file
    fn write_wav_file(&self, path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
        let spec = WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };

        let mut writer = WavWriter::create(path, spec)?;
        for &sample in samples {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;

        Ok(())
    }

    /// Create a C-compatible path string
    pub fn to_cstring(path: &Path) -> Result<CString> {
        let path_str = path.to_str()
            .ok_or_else(|| anyhow!("Invalid UTF-8 in path"))?;
        CString::new(path_str)
            .map_err(|e| anyhow!("Invalid null byte in path: {}", e))
    }

    /// Convert samples to C-compatible format for sherpa-onnx
    pub fn samples_to_c_format(samples: &[f32]) -> (*const f32, i32) {
        (samples.as_ptr(), samples.len() as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_audio_converter_creation() {
        let converter = AudioConverter::new(16000);
        assert_eq!(converter.target_sample_rate, 16000);
    }

    #[test]
    fn test_mono_conversion() {
        let converter = AudioConverter::new(16000);
        let stereo_samples = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]; // 3 frames, 2 channels
        let mono_samples = converter.convert_to_mono(stereo_samples, 2).unwrap();

        assert_eq!(mono_samples.len(), 3);
        assert_eq!(mono_samples[0], 0.15); // (0.1 + 0.2) / 2
        assert_eq!(mono_samples[1], 0.35); // (0.3 + 0.4) / 2
        assert_eq!(mono_samples[2], 0.55); // (0.5 + 0.6) / 2
    }
}
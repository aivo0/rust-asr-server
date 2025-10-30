use crate::tts::{TtsService, TtsResult, SynthesisRequest};
use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TtsClientMessage {
    #[serde(rename = "start")]
    Start {
        voice: Option<String>,
    },
    #[serde(rename = "synthesize")]
    Synthesize {
        text: String,
        voice: Option<String>,
    },
    #[serde(rename = "list_voices")]
    ListVoices,
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "ping")]
    Ping,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TtsServerMessage {
    #[serde(rename = "ready")]
    Ready {
        session_id: String,
        voice: String,
        available_voices: Vec<String>,
    },
    #[serde(rename = "audio")]
    Audio {
        session_id: String,
        data: String, // base64 encoded audio
        sample_rate: u32,
        is_final: bool,
    },
    #[serde(rename = "synthesis_complete")]
    SynthesisComplete {
        session_id: String,
        duration_ms: u64,
    },
    #[serde(rename = "voices")]
    Voices {
        voices: Vec<String>,
    },
    #[serde(rename = "error")]
    Error {
        message: String,
    },
    #[serde(rename = "pong")]
    Pong,
    #[serde(rename = "session_ended")]
    SessionEnded {
        session_id: String,
    },
}

pub async fn handle_tts_websocket(socket: WebSocket, tts_service: TtsService) {
    let (mut sender, mut receiver) = socket.split();
    let mut session_id: Option<Uuid> = None;
    let mut result_receiver: Option<tokio::sync::mpsc::UnboundedReceiver<TtsResult>> = None;

    info!("New TTS WebSocket connection established");

    loop {
        tokio::select! {
            // Handle incoming WebSocket messages
            msg = receiver.next() => {
                match msg {
                    Some(Ok(Message::Text(text))) => {
                        if let Err(e) = handle_tts_text_message(
                            &text,
                            &mut sender,
                            &tts_service,
                            &mut session_id,
                            &mut result_receiver,
                        ).await {
                            error!("Error handling TTS text message: {}", e);
                            let _ = send_tts_error_message(&mut sender, &format!("Error: {}", e)).await;
                        }
                    }
                    Some(Ok(Message::Close(_))) => {
                        info!("TTS WebSocket connection closed by client");
                        break;
                    }
                    Some(Ok(Message::Ping(data))) => {
                        debug!("Received ping, sending pong");
                        if let Err(e) = sender.send(Message::Pong(data)).await {
                            error!("Failed to send pong: {}", e);
                            break;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {
                        debug!("Received pong");
                    }
                    Some(Ok(Message::Binary(_))) => {
                        warn!("Received unexpected binary message on TTS WebSocket");
                    }
                    Some(Err(e)) => {
                        error!("TTS WebSocket error: {}", e);
                        break;
                    }
                    None => {
                        info!("TTS WebSocket stream ended");
                        break;
                    }
                }
            }

            // Handle TTS results
            result = async {
                match &mut result_receiver {
                    Some(rx) => rx.recv().await,
                    None => {
                        // If no receiver, wait indefinitely
                        tokio::time::sleep(Duration::from_secs(3600)).await;
                        None
                    }
                }
            } => {
                if let Some(tts_result) = result {
                    if let Err(e) = send_tts_audio_message(&mut sender, &tts_result).await {
                        error!("Failed to send TTS audio: {}", e);
                        break;
                    }
                }
            }
        }
    }

    // Cleanup session if it exists
    if let Some(sid) = session_id {
        if let Err(e) = tts_service.finalize_session(sid).await {
            error!("Error finalizing TTS session {}: {}", sid, e);
        }
        info!("TTS WebSocket connection closed, session {} finalized", sid);
    }
}

async fn handle_tts_text_message(
    text: &str,
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    tts_service: &TtsService,
    session_id: &mut Option<Uuid>,
    result_receiver: &mut Option<tokio::sync::mpsc::UnboundedReceiver<TtsResult>>,
) -> anyhow::Result<()> {
    let client_msg: TtsClientMessage = serde_json::from_str(text)
        .map_err(|e| anyhow::anyhow!("Invalid JSON message: {}", e))?;

    match client_msg {
        TtsClientMessage::Start { voice } => {
            if session_id.is_some() {
                warn!("TTS session already active, ignoring start request");
                return Ok(());
            }

            let selected_voice = voice.as_deref().unwrap_or(tts_service.get_default_voice());

            // Validate voice is available
            if !tts_service.is_voice_supported(selected_voice) {
                return Err(anyhow::anyhow!("Voice '{}' is not supported. Available voices: {:?}",
                    selected_voice, tts_service.get_available_voices()));
            }

            let (sid, rx) = tts_service.create_session_with_voice(selected_voice).await?;
            *session_id = Some(sid);
            *result_receiver = Some(rx);

            let ready_msg = TtsServerMessage::Ready {
                session_id: sid.to_string(),
                voice: selected_voice.to_string(),
                available_voices: tts_service.get_available_voices(),
            };

            send_tts_message(sender, &ready_msg).await?;
            info!("Started new TTS session: {}", sid);
        }

        TtsClientMessage::Synthesize { text, voice: _ } => {
            if session_id.is_none() {
                return Err(anyhow::anyhow!("No active TTS session"));
            }

            let _start_time = std::time::Instant::now();

            let request = SynthesisRequest {
                text: text.clone(),
                voice: None, // Use session voice
            };

            tts_service.synthesize(session_id.unwrap(), request).await?;

            info!("Synthesis started for text: {} characters", text.len());
        }

        TtsClientMessage::ListVoices => {
            let voices_msg = TtsServerMessage::Voices {
                voices: tts_service.get_available_voices(),
            };

            send_tts_message(sender, &voices_msg).await?;
            debug!("Sent list of available voices");
        }

        TtsClientMessage::Stop => {
            if let Some(sid) = session_id.take() {
                tts_service.finalize_session(sid).await?;
                *result_receiver = None;

                let session_ended_msg = TtsServerMessage::SessionEnded {
                    session_id: sid.to_string(),
                };

                send_tts_message(sender, &session_ended_msg).await?;
                info!("Stopped TTS session: {}", sid);
            }
        }

        TtsClientMessage::Ping => {
            let pong_msg = TtsServerMessage::Pong;
            send_tts_message(sender, &pong_msg).await?;
            debug!("Responded to ping with pong");
        }
    }

    Ok(())
}

async fn send_tts_message(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    message: &TtsServerMessage,
) -> anyhow::Result<()> {
    let json = serde_json::to_string(message)?;
    sender.send(Message::Text(json)).await
        .map_err(|e| anyhow::anyhow!("Failed to send message: {}", e))
}

async fn send_tts_audio_message(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    result: &TtsResult,
) -> anyhow::Result<()> {
    use base64::Engine;

    // Convert f32 samples to i16 PCM
    // Model outputs in ±1.0 range, map to ±32768 (sherpa-onnx standard)
    let pcm_samples: Vec<i16> = result.audio_data.iter()
        .map(|&sample| {
            let scaled = sample * 32768.0;
            scaled.clamp(-32768.0, 32767.0) as i16
        })
        .collect();

    // Debug: Log sample values for troubleshooting
    let max_pcm = pcm_samples.iter().fold(0i16, |max, &val| max.max(val.abs()));
    debug!("F32 first 10 samples: {:?}", &result.audio_data[..10.min(result.audio_data.len())]);
    debug!("I16 first 10 samples: {:?}", &pcm_samples[..10.min(pcm_samples.len())]);
    debug!("Converted to i16 PCM: {} samples, max_pcm: {}", pcm_samples.len(), max_pcm);

    // Convert to bytes
    let audio_bytes: Vec<u8> = pcm_samples.iter()
        .flat_map(|&sample| sample.to_le_bytes())
        .collect();

    // Encode to base64
    let audio_data = base64::engine::general_purpose::STANDARD.encode(&audio_bytes);

    let audio_msg = TtsServerMessage::Audio {
        session_id: result.session_id.to_string(),
        data: audio_data,
        sample_rate: result.sample_rate,
        is_final: result.is_final,
    };

    send_tts_message(sender, &audio_msg).await
}

async fn send_tts_error_message(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    error_message: &str,
) -> anyhow::Result<()> {
    let error_msg = TtsServerMessage::Error {
        message: error_message.to_string(),
    };

    send_tts_message(sender, &error_msg).await
}

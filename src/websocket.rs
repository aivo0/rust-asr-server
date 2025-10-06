use crate::asr::{AsrService, AsrResult, AudioChunk, bytes_to_f32_samples};
use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::time::Duration;
// use tokio::time::timeout; // Unused for now
use tracing::{debug, error, info, warn};
use uuid::Uuid;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientMessage {
    #[serde(rename = "start")]
    Start {
        sample_rate: Option<u32>,
        format: Option<String>,
        language: Option<String>,
        mode: Option<String>, // "streaming" or "offline"
    },
    #[serde(rename = "audio")]
    Audio {
        data: String, // base64 encoded audio data
    },
    #[serde(rename = "utterance_end")]
    UtteranceEnd,
    #[serde(rename = "transcribe")]
    Transcribe {
        data: String, // base64 encoded complete audio data for offline processing
        language: Option<String>,
        model: Option<String>, // Model identifier like "whisper_turbo" or "whisper_large_v3"
    },
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "ping")]
    Ping,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerMessage {
    #[serde(rename = "ready")]
    Ready {
        session_id: String,
        language: String,
        available_languages: Vec<String>,
        available_models: Vec<String>, // Available offline models
    },
    #[serde(rename = "transcript")]
    Transcript {
        session_id: String,
        text: String,
        is_final: bool,
        confidence: Option<f32>,
    },
    #[serde(rename = "transcription_result")]
    TranscriptionResult {
        text: String,
        model: String,
        language: String,
        processing_time_ms: u64,
        success: bool,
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

pub async fn handle_websocket(socket: WebSocket, asr_service: AsrService) {
    let (mut sender, mut receiver) = socket.split();
    let mut session_id: Option<Uuid> = None;
    let mut result_receiver: Option<tokio::sync::mpsc::UnboundedReceiver<AsrResult>> = None;

    info!("New WebSocket connection established");

    loop {
        tokio::select! {
            // Handle incoming WebSocket messages
            msg = receiver.next() => {
                match msg {
                    Some(Ok(Message::Text(text))) => {
                        if let Err(e) = handle_text_message(
                            &text,
                            &mut sender,
                            &asr_service,
                            &mut session_id,
                            &mut result_receiver,
                        ).await {
                            error!("Error handling text message: {}", e);
                            let _ = send_error_message(&mut sender, &format!("Error: {}", e)).await;
                        }
                    }
                    Some(Ok(Message::Binary(data))) => {
                        if let Some(sid) = session_id {
                            if let Err(e) = handle_binary_message(
                                &data,
                                &asr_service,
                                sid,
                            ).await {
                                error!("Error handling binary message: {}", e);
                                let _ = send_error_message(&mut sender, &format!("Error processing audio: {}", e)).await;
                            }
                        } else {
                            warn!("Received binary data without active session");
                            let _ = send_error_message(&mut sender, "No active session").await;
                        }
                    }
                    Some(Ok(Message::Close(_))) => {
                        info!("WebSocket connection closed by client");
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
                    Some(Err(e)) => {
                        error!("WebSocket error: {}", e);
                        break;
                    }
                    None => {
                        info!("WebSocket stream ended");
                        break;
                    }
                }
            }

            // Handle ASR results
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
                if let Some(asr_result) = result {
                    if let Err(e) = send_transcript_message(&mut sender, &asr_result).await {
                        error!("Failed to send transcript: {}", e);
                        break;
                    }
                }
            }
        }
    }

    // Cleanup session if it exists
    if let Some(sid) = session_id {
        if let Err(e) = asr_service.finalize_session(sid).await {
            error!("Error finalizing session {}: {}", sid, e);
        }
        info!("WebSocket connection closed, session {} finalized", sid);
    }
}

async fn handle_text_message(
    text: &str,
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    asr_service: &AsrService,
    session_id: &mut Option<Uuid>,
    result_receiver: &mut Option<tokio::sync::mpsc::UnboundedReceiver<AsrResult>>,
) -> anyhow::Result<()> {
    let client_msg: ClientMessage = serde_json::from_str(text)
        .map_err(|e| anyhow::anyhow!("Invalid JSON message: {}", e))?;

    match client_msg {
        ClientMessage::Start { sample_rate: _, format: _, language, mode: _ } => {
            if session_id.is_some() {
                warn!("Session already active, ignoring start request");
                return Ok(());
            }

            let selected_language = language.as_deref().unwrap_or(asr_service.get_default_language());

            // Validate language is available
            if !asr_service.is_language_supported(selected_language) {
                return Err(anyhow::anyhow!("Language '{}' is not supported. Available languages: {:?}",
                    selected_language, asr_service.get_available_languages()));
            }

            let (sid, rx) = asr_service.create_session_with_language(selected_language).await?;
            *session_id = Some(sid);
            *result_receiver = Some(rx);

            let ready_msg = ServerMessage::Ready {
                session_id: sid.to_string(),
                language: selected_language.to_string(),
                available_languages: asr_service.get_available_languages(),
                available_models: asr_service.get_available_offline_models(),
            };

            send_message(sender, &ready_msg).await?;
            info!("Started new ASR session: {}", sid);
        }

        ClientMessage::Audio { data } => {
            if session_id.is_none() {
                return Err(anyhow::anyhow!("No active session"));
            }

            // Decode base64 audio data
            use base64::Engine;
            let audio_bytes = base64::engine::general_purpose::STANDARD.decode(&data)
                .map_err(|e| anyhow::anyhow!("Invalid base64 audio data: {}", e))?;

            let samples = bytes_to_f32_samples(&audio_bytes);

            if !samples.is_empty() {
                let audio_chunk = AudioChunk {
                    data: samples,
                    sample_rate: 16000, // Default sample rate, could be made configurable
                };

                asr_service.process_audio(session_id.unwrap(), audio_chunk).await?;
            }
        }

        ClientMessage::Transcribe { data, language, model } => {
            // Handle offline transcription request
            let start_time = std::time::Instant::now();

            // Decode base64 audio data
            use base64::Engine;
            let audio_bytes = base64::engine::general_purpose::STANDARD.decode(&data)
                .map_err(|e| anyhow::anyhow!("Invalid base64 audio data: {}", e))?;

            let samples = bytes_to_f32_samples(&audio_bytes);

            if samples.is_empty() {
                let error_result = ServerMessage::TranscriptionResult {
                    text: "".to_string(),
                    model: model.unwrap_or("unknown".to_string()),
                    language: language.unwrap_or("auto".to_string()),
                    processing_time_ms: start_time.elapsed().as_millis() as u64,
                    success: false,
                };
                send_message(sender, &error_result).await?;
                return Ok(());
            }

            // Use specified model or default to whisper_turbo
            let model_name = model.as_deref().unwrap_or("whisper_turbo");

            // Process offline transcription
            match asr_service.transcribe_offline(samples, model_name, language.as_deref()).await {
                Ok(text) => {
                    let result = ServerMessage::TranscriptionResult {
                        text,
                        model: model_name.to_string(),
                        language: language.unwrap_or("auto".to_string()),
                        processing_time_ms: start_time.elapsed().as_millis() as u64,
                        success: true,
                    };
                    send_message(sender, &result).await?;
                    info!("Completed offline transcription using model '{}' in {}ms",
                          model_name, start_time.elapsed().as_millis());
                }
                Err(e) => {
                    let error_result = ServerMessage::TranscriptionResult {
                        text: "".to_string(),
                        model: model_name.to_string(),
                        language: language.unwrap_or("auto".to_string()),
                        processing_time_ms: start_time.elapsed().as_millis() as u64,
                        success: false,
                    };
                    send_message(sender, &error_result).await?;
                    error!("Offline transcription failed: {}", e);
                    return Err(anyhow::anyhow!("Transcription failed: {}", e));
                }
            }
        }

        ClientMessage::UtteranceEnd => {
            if let Some(sid) = session_id.take() {
                info!("Received utterance_end for session: {}", sid);
                // Note: finalize_utterance method not implemented, using finalize_session instead
                asr_service.finalize_session(sid).await?;
                // Don't set result_receiver = None here - let queued results be sent first
            } else {
                warn!("Received utterance_end but no active session");
            }
        }

        ClientMessage::Stop => {
            if let Some(sid) = session_id.take() {
                asr_service.finalize_session(sid).await?;
                // Don't set result_receiver = None here - let queued results be sent first
                // The receiver will be dropped naturally when the connection closes

                let session_ended_msg = ServerMessage::SessionEnded {
                    session_id: sid.to_string(),
                };

                send_message(sender, &session_ended_msg).await?;
                info!("Stopped ASR session: {}", sid);
            }
        }

        ClientMessage::Ping => {
            let pong_msg = ServerMessage::Pong;
            send_message(sender, &pong_msg).await?;
            debug!("Responded to ping with pong");
        }
    }

    Ok(())
}

async fn handle_binary_message(
    data: &[u8],
    asr_service: &AsrService,
    session_id: Uuid,
) -> anyhow::Result<()> {
    let samples = bytes_to_f32_samples(data);

    if !samples.is_empty() {
        let sample_count = samples.len();
        let audio_chunk = AudioChunk {
            data: samples,
            sample_rate: 16000, // Default sample rate
        };

        asr_service.process_audio(session_id, audio_chunk).await?;
        debug!("Processed {} audio samples for session {}", sample_count, session_id);
    }

    Ok(())
}

async fn send_message(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    message: &ServerMessage,
) -> anyhow::Result<()> {
    let json = serde_json::to_string(message)?;
    sender.send(Message::Text(json)).await
        .map_err(|e| anyhow::anyhow!("Failed to send message: {}", e))
}

async fn send_transcript_message(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    result: &AsrResult,
) -> anyhow::Result<()> {
    let transcript_msg = ServerMessage::Transcript {
        session_id: result.session_id.to_string(),
        text: result.text.clone(),
        is_final: result.is_final,
        confidence: result.confidence,
    };

    send_message(sender, &transcript_msg).await
}

async fn send_error_message(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    error_message: &str,
) -> anyhow::Result<()> {
    let error_msg = ServerMessage::Error {
        message: error_message.to_string(),
    };

    send_message(sender, &error_msg).await
}
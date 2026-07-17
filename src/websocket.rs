use crate::asr::{AsrService, AsrResult, AudioChunk, bytes_to_f32_samples};
use crate::diarization::{DiarizationEvent, DiarizationService};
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
        diarize: Option<bool>, // opt-in real-time speaker diarization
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
        /// Seconds of audio ingested into the session when this result was
        /// emitted; lets the UI align transcripts with speaker segments.
        #[serde(skip_serializing_if = "Option::is_none")]
        audio_time: Option<f32>,
        /// Start time (seconds since stream start) of each whitespace-separated
        /// word in `text`, from decoder token timestamps; lets the UI attribute
        /// words to diarized speaker segments exactly.
        #[serde(skip_serializing_if = "Option::is_none")]
        word_starts: Option<Vec<f32>>,
    },
    /// A new speech segment with a provisional speaker tag. `cluster` tags
    /// ("S1", "S2", ...) may be revised later by `speakers_updated`.
    #[serde(rename = "speaker_segment")]
    SpeakerSegment {
        session_id: String,
        segment_id: u64,
        start_time: f32,
        end_time: f32,
        cluster: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        name_confidence: Option<f32>,
    },
    /// Re-clustering changed speaker tags or suggested names: full snapshot
    /// of every announced segment's tag and every cluster's suggested name.
    #[serde(rename = "speakers_updated")]
    SpeakersUpdated {
        session_id: String,
        revision: u64,
        segments: Vec<SegmentLabelJson>,
        clusters: Vec<ClusterInfoJson>,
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

#[derive(Debug, Serialize, Deserialize)]
pub struct SegmentLabelJson {
    pub segment_id: u64,
    pub cluster: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ClusterInfoJson {
    pub cluster: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name_confidence: Option<f32>,
}

pub async fn handle_websocket(
    socket: WebSocket,
    asr_service: AsrService,
    diar_service: Option<DiarizationService>,
) {
    let (mut sender, mut receiver) = socket.split();
    let mut session_id: Option<Uuid> = None;
    let mut result_receiver: Option<tokio::sync::mpsc::UnboundedReceiver<AsrResult>> = None;
    let mut diar_receiver: Option<tokio::sync::mpsc::UnboundedReceiver<DiarizationEvent>> = None;
    let mut finalization_in_progress = false;  // Track if Stop/UtteranceEnd triggered finalization
    let mut client_closed = false;  // Track if client sent Close
    let mut ingested_samples: u64 = 0;  // Total audio samples received, for transcript audio_time

    info!("New WebSocket connection established");

    loop {
        tokio::select! {
            // Handle incoming WebSocket messages (only if client hasn't closed)
            msg = receiver.next(), if !client_closed => {
                match msg {
                    Some(Ok(Message::Text(text))) => {
                        if let Err(e) = handle_text_message(
                            &text,
                            &mut sender,
                            &asr_service,
                            diar_service.as_ref(),
                            &mut session_id,
                            &mut result_receiver,
                            &mut diar_receiver,
                            &mut finalization_in_progress,
                            &mut ingested_samples,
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
                                diar_active(&diar_service, &diar_receiver),
                                sid,
                                &mut ingested_samples,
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
                        info!("WebSocket Close received from client");
                        if finalization_in_progress {
                            // Don't break - keep sending results until processing completes
                            info!("Finalization in progress - continuing to send results");
                            client_closed = true;
                        } else {
                            info!("No finalization in progress - closing connection");
                            break;
                        }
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
                        // If no receiver, wait indefinitely (unless client closed)
                        if client_closed {
                            None  // Exit if client closed and no receiver
                        } else {
                            tokio::time::sleep(Duration::from_secs(3600)).await;
                            None
                        }
                    }
                }
            } => {
                match result {
                    Some(asr_result) => {
                        if let Err(e) = send_transcript_message(&mut sender, &asr_result, ingested_samples).await {
                            error!("Failed to send transcript: {}", e);
                            // Don't break immediately on send error during finalization
                            // The error might be recoverable or we should still try to process
                            if !finalization_in_progress {
                                break;
                            }
                        }
                    }
                    None => {
                        // Result channel closed - processing complete
                        if finalization_in_progress {
                            info!("Result channel closed - finalization complete");
                            break;
                        }
                    }
                }
            }

            // Handle diarization events (speaker segments + retroactive updates)
            event = async {
                match &mut diar_receiver {
                    Some(rx) => rx.recv().await,
                    None => {
                        tokio::time::sleep(Duration::from_secs(3600)).await;
                        None
                    }
                }
            }, if diar_receiver.is_some() => {
                match event {
                    Some(event) => {
                        if let Some(sid) = session_id {
                            if let Err(e) = send_diarization_event(&mut sender, sid, event).await {
                                error!("Failed to send diarization event: {}", e);
                                if !finalization_in_progress {
                                    break;
                                }
                            }
                        }
                    }
                    None => {
                        // Diarization worker finished; stop polling this channel.
                        diar_receiver = None;
                    }
                }
            }
        }
    }

    // Cleanup session if it exists
    if let Some(sid) = session_id {
        // Kick off diarization finalization early so its worker flushes and
        // re-clusters while ASR finalization drains below.
        if diar_receiver.is_some() {
            if let Some(ds) = &diar_service {
                ds.finalize_session(sid);
            }
        }

        // Keep sending results while finalization processes remaining audio
        // This is critical for slow models (e.g., 1040ms) that continue processing
        // after the client has sent all audio and closed the connection
        if let Some(mut rx) = result_receiver.take() {
            info!("WebSocket entering finalization - continuing to send transcripts for session {}", sid);

            // Start finalization in background so we can continue sending results
            let asr_clone = asr_service.clone();
            let mut finalize_handle = tokio::spawn(async move {
                asr_clone.finalize_session(sid).await
            });

            // Keep sending transcripts until finalization completes
            loop {
                tokio::select! {
                    // Send any pending results
                    result = rx.recv() => {
                        match result {
                            Some(asr_result) => {
                                if let Err(e) = send_transcript_message(&mut sender, &asr_result, ingested_samples).await {
                                    error!("Failed to send final transcript: {}", e);
                                    break;
                                }
                            }
                            None => {
                                // Channel closed, finalization complete
                                info!("Result channel closed for session {}", sid);
                                break;
                            }
                        }
                    }
                    // Also check if finalize completed (channel should close, but be safe)
                    result = &mut finalize_handle => {
                        match result {
                            Ok(Ok(())) => {
                                info!("Finalization completed for session {}", sid);
                            }
                            Ok(Err(e)) => {
                                error!("Error during finalization for session {}: {}", sid, e);
                            }
                            Err(e) => {
                                error!("Finalize task panicked for session {}: {}", sid, e);
                            }
                        }
                        // Drain any remaining results in the channel
                        while let Ok(asr_result) = rx.try_recv() {
                            let _ = send_transcript_message(&mut sender, &asr_result, ingested_samples).await;
                        }
                        break;
                    }
                }
            }
        } else {
            // No receiver, just finalize
            if let Err(e) = asr_service.finalize_session(sid).await {
                error!("Error finalizing session {}: {}", sid, e);
            }
        }

        // Drain remaining diarization events (final re-cluster + update);
        // the channel closes once the worker finishes its finalization.
        if let Some(mut rx) = diar_receiver.take() {
            loop {
                match tokio::time::timeout(Duration::from_secs(10), rx.recv()).await {
                    Ok(Some(event)) => {
                        if send_diarization_event(&mut sender, sid, event).await.is_err() {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(_) => {
                        warn!("Timed out draining diarization events for session {}", sid);
                        break;
                    }
                }
            }
        }
        info!("WebSocket connection closed, session {} finalized", sid);
    }
}

fn diar_active<'a>(
    diar_service: &'a Option<DiarizationService>,
    diar_receiver: &Option<tokio::sync::mpsc::UnboundedReceiver<DiarizationEvent>>,
) -> Option<&'a DiarizationService> {
    if diar_receiver.is_some() {
        diar_service.as_ref()
    } else {
        None
    }
}

async fn send_diarization_event(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    session_id: Uuid,
    event: DiarizationEvent,
) -> anyhow::Result<()> {
    let msg = match event {
        DiarizationEvent::Segment {
            segment_id,
            start_time,
            end_time,
            cluster,
            name,
            name_confidence,
        } => ServerMessage::SpeakerSegment {
            session_id: session_id.to_string(),
            segment_id,
            start_time,
            end_time,
            cluster,
            name,
            name_confidence,
        },
        DiarizationEvent::Update {
            revision,
            segments,
            clusters,
        } => ServerMessage::SpeakersUpdated {
            session_id: session_id.to_string(),
            revision,
            segments: segments
                .into_iter()
                .map(|s| SegmentLabelJson {
                    segment_id: s.segment_id,
                    cluster: s.cluster,
                })
                .collect(),
            clusters: clusters
                .into_iter()
                .map(|c| ClusterInfoJson {
                    cluster: c.cluster,
                    name: c.name,
                    name_confidence: c.name_confidence,
                })
                .collect(),
        },
    };
    send_message(sender, &msg).await
}

async fn handle_text_message(
    text: &str,
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    asr_service: &AsrService,
    diar_service: Option<&DiarizationService>,
    session_id: &mut Option<Uuid>,
    result_receiver: &mut Option<tokio::sync::mpsc::UnboundedReceiver<AsrResult>>,
    diar_receiver: &mut Option<tokio::sync::mpsc::UnboundedReceiver<DiarizationEvent>>,
    finalization_in_progress: &mut bool,
    ingested_samples: &mut u64,
) -> anyhow::Result<()> {
    let client_msg: ClientMessage = serde_json::from_str(text)
        .map_err(|e| anyhow::anyhow!("Invalid JSON message: {}", e))?;

    match client_msg {
        ClientMessage::Start { sample_rate: _, format: _, language, mode: _, diarize } => {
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

            if diarize == Some(true) {
                match diar_service {
                    Some(ds) => {
                        *diar_receiver = Some(ds.create_session(sid)?);
                        info!("Diarization enabled for session {}", sid);
                    }
                    None => {
                        return Err(anyhow::anyhow!(
                            "Diarization requested but not enabled on this server"
                        ));
                    }
                }
            }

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
                *ingested_samples += samples.len() as u64;
                if diar_receiver.is_some() {
                    if let Some(ds) = diar_service {
                        ds.process_audio(session_id.unwrap(), samples.clone());
                    }
                }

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
            if let Some(sid) = *session_id {
                info!("Received utterance_end for session: {} - spawning finalization in background", sid);
                *finalization_in_progress = true;  // Signal that we're finalizing
                if diar_receiver.is_some() {
                    if let Some(ds) = diar_service {
                        ds.finalize_session(sid);
                    }
                }
                // Spawn finalization in background so we can continue sending results
                let asr_clone = asr_service.clone();
                tokio::spawn(async move {
                    if let Err(e) = asr_clone.finalize_session(sid).await {
                        error!("Error finalizing session {}: {}", sid, e);
                    }
                    info!("Background finalization completed for session: {}", sid);
                });
                // Don't clear session_id - let results continue flowing
            } else {
                warn!("Received utterance_end but no active session");
            }
        }

        ClientMessage::Stop => {
            if let Some(sid) = *session_id {
                info!("Received Stop for session: {} - spawning finalization in background", sid);
                *finalization_in_progress = true;  // Signal that we're finalizing
                if diar_receiver.is_some() {
                    if let Some(ds) = diar_service {
                        ds.finalize_session(sid);
                    }
                }
                // Spawn finalization in background so we can continue sending results
                // The main loop will keep processing results while finalization happens
                let asr_clone = asr_service.clone();
                tokio::spawn(async move {
                    if let Err(e) = asr_clone.finalize_session(sid).await {
                        error!("Error finalizing session {}: {}", sid, e);
                    }
                    info!("Background finalization completed for session: {}", sid);
                });
                // Don't clear session_id yet - let results continue flowing
                // Session will be cleaned up when loop exits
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
    diar_service: Option<&DiarizationService>,
    session_id: Uuid,
    ingested_samples: &mut u64,
) -> anyhow::Result<()> {
    let samples = bytes_to_f32_samples(data);

    if !samples.is_empty() {
        *ingested_samples += samples.len() as u64;
        if let Some(ds) = diar_service {
            ds.process_audio(session_id, samples.clone());
        }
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
    ingested_samples: u64,
) -> anyhow::Result<()> {
    let transcript_msg = ServerMessage::Transcript {
        session_id: result.session_id.to_string(),
        text: result.text.clone(),
        is_final: result.is_final,
        confidence: result.confidence,
        audio_time: Some(ingested_samples as f32 / 16000.0),
        word_starts: result.word_starts.clone(),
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
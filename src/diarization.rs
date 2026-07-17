// Real-time speaker diarization + speaker identification.
//
// Per session: an independent Silero VAD segments the incoming audio, each
// speech window is embedded with the shared ReDimNet2 ONNX model, and a
// periodic full re-cluster (agglomerative, cosine) revises speaker tags
// retroactively. Cluster centroids are matched against the offline-asr
// roster to auto-suggest names. Clients receive provisional `Segment` events
// immediately and snapshot `Update` events whenever a re-cluster changes any
// tag or suggested name.

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::asr::SileroVad;
use crate::clustering::{
    cluster, compact, nearest_centroid, relabel_stable, ClusterState, SegmentEmbedding,
};
use crate::config::{DiarizationConfig, SpeakerIdConfig, VadConfig};
use crate::roster::{match_speakers, Roster, RosterWatcher, SpeakerMatch};
use crate::speaker_embedding::SpeakerEmbeddingExtractor;

const SAMPLE_RATE: usize = 16000;

#[derive(Debug, Clone, PartialEq)]
pub struct SegmentLabel {
    pub segment_id: u64,
    pub cluster: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClusterInfo {
    pub cluster: String,
    pub name: Option<String>,
    pub name_confidence: Option<f32>,
}

#[derive(Debug, Clone)]
pub enum DiarizationEvent {
    /// A new speech segment was embedded and provisionally labeled.
    Segment {
        segment_id: u64,
        start_time: f32,
        end_time: f32,
        cluster: String,
        name: Option<String>,
        name_confidence: Option<f32>,
    },
    /// Re-clustering changed tags or names: full snapshot of the session.
    Update {
        revision: u64,
        segments: Vec<SegmentLabel>,
        clusters: Vec<ClusterInfo>,
    },
}

enum WorkerMsg {
    Audio(Vec<f32>),
    Finalize,
}

#[derive(Clone)]
pub struct DiarizationService {
    cfg: Arc<DiarizationConfig>,
    speaker_id_cfg: Arc<SpeakerIdConfig>,
    vad_model_path: String,
    extractor: Arc<Mutex<SpeakerEmbeddingExtractor>>,
    roster: Option<Arc<RosterWatcher>>,
    sessions: Arc<RwLock<HashMap<Uuid, mpsc::UnboundedSender<WorkerMsg>>>>,
}

impl DiarizationService {
    /// Returns Ok(None) when diarization is disabled in config.
    pub fn new(
        cfg: &DiarizationConfig,
        speaker_id_cfg: &SpeakerIdConfig,
        vad_cfg: &VadConfig,
    ) -> Result<Option<Self>> {
        if !cfg.enabled {
            info!("Diarization is disabled in configuration");
            return Ok(None);
        }

        let extractor = SpeakerEmbeddingExtractor::new(&cfg.model_path, cfg.num_threads)
            .context("failed to initialize speaker embedding extractor")?;
        info!(
            "Speaker embedding extractor ready: {:?} (dim {})",
            cfg.model_path,
            extractor.dimension()
        );

        let roster = match &speaker_id_cfg.roster_path {
            Some(path) => {
                let watcher = RosterWatcher::new(path.clone(), &cfg.model_version)
                    .context("failed to load speaker roster")?;
                info!(
                    "Speaker roster loaded: {} speakers from {:?}",
                    watcher.current().speakers.len(),
                    path
                );
                Some(Arc::new(watcher))
            }
            None => {
                info!("No speaker roster configured; diarization will not suggest names");
                None
            }
        };

        Ok(Some(Self {
            cfg: Arc::new(cfg.clone()),
            speaker_id_cfg: Arc::new(speaker_id_cfg.clone()),
            vad_model_path: vad_cfg.model_path.to_string_lossy().to_string(),
            extractor: Arc::new(Mutex::new(extractor)),
            roster,
            sessions: Arc::new(RwLock::new(HashMap::new())),
        }))
    }

    pub fn create_session(&self, session_id: Uuid) -> Result<mpsc::UnboundedReceiver<DiarizationEvent>> {
        let vad = SileroVad::new(
            &self.vad_model_path,
            SAMPLE_RATE as i32,
            self.cfg.vad_threshold,
            self.cfg.vad_min_silence_duration,
            self.cfg.vad_min_speech_duration,
            60.0,
        )
        .context("failed to create diarization VAD")?;

        let (msg_tx, msg_rx) = mpsc::unbounded_channel();
        let (event_tx, event_rx) = mpsc::unbounded_channel();

        self.sessions.write().unwrap().insert(session_id, msg_tx);

        let worker = SessionWorker {
            session_id,
            cfg: self.cfg.clone(),
            match_threshold: self.speaker_id_cfg.match_threshold,
            extractor: self.extractor.clone(),
            roster: self.roster.as_ref().map(|w| w.current()),
            vad,
            events: event_tx,
            embeddings: Vec::new(),
            state: ClusterState::default(),
            matches: HashMap::new(),
            next_label_no: 0,
            next_segment_id: 0,
            revision: 0,
            dirty: false,
            last_snapshot: None,
        };
        let sessions = self.sessions.clone();
        tokio::spawn(async move {
            worker.run(msg_rx).await;
            sessions.write().unwrap().remove(&session_id);
            debug!("Diarization worker for session {} finished", session_id);
        });

        info!("Diarization session created: {}", session_id);
        Ok(event_rx)
    }

    /// Non-blocking; silently ignores unknown sessions.
    pub fn process_audio(&self, session_id: Uuid, samples: Vec<f32>) {
        if let Some(tx) = self.sessions.read().unwrap().get(&session_id) {
            let _ = tx.send(WorkerMsg::Audio(samples));
        }
    }

    pub fn finalize_session(&self, session_id: Uuid) {
        if let Some(tx) = self.sessions.read().unwrap().get(&session_id) {
            let _ = tx.send(WorkerMsg::Finalize);
        }
    }
}

struct SessionWorker {
    session_id: Uuid,
    cfg: Arc<DiarizationConfig>,
    match_threshold: f32,
    extractor: Arc<Mutex<SpeakerEmbeddingExtractor>>,
    roster: Option<Arc<Roster>>,
    vad: SileroVad,
    events: mpsc::UnboundedSender<DiarizationEvent>,
    embeddings: Vec<SegmentEmbedding>,
    state: ClusterState,
    matches: HashMap<String, SpeakerMatch>,
    next_label_no: u32,
    next_segment_id: u64,
    revision: u64,
    dirty: bool,
    last_snapshot: Option<(Vec<SegmentLabel>, Vec<ClusterInfo>)>,
}

impl SessionWorker {
    async fn run(mut self, mut rx: mpsc::UnboundedReceiver<WorkerMsg>) {
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs_f32(
            self.cfg.clustering_interval_seconds.max(0.5),
        ));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                msg = rx.recv() => match msg {
                    Some(WorkerMsg::Audio(samples)) => {
                        self.vad.accept_waveform(&samples);
                        if self.drain_vad_segments().await.is_err() {
                            break; // client gone
                        }
                    }
                    Some(WorkerMsg::Finalize) | None => {
                        self.vad.flush();
                        let _ = self.drain_vad_segments().await;
                        self.recluster_and_publish();
                        break;
                    }
                },
                _ = ticker.tick() => {
                    if self.dirty {
                        self.dirty = false;
                        self.recluster_and_publish();
                    }
                }
            }
        }
    }

    /// Pop all pending VAD speech segments, window them, embed, provisionally
    /// label, announce. Errors only when the event receiver is gone.
    async fn drain_vad_segments(&mut self) -> Result<(), ()> {
        while let Some((start_sample, samples)) = self.vad.pop_segment_with_start() {
            for (win_start, window) in split_windows(
                start_sample,
                samples,
                self.cfg.window_target_seconds,
                self.cfg.window_min_seconds,
            ) {
                let window_len = window.len();
                let embedding = {
                    let extractor = self.extractor.clone();
                    match tokio::task::spawn_blocking(move || {
                        extractor.lock().unwrap().embed(&window)
                    })
                    .await
                    {
                        Ok(Ok(emb)) => emb,
                        Ok(Err(e)) => {
                            warn!("Speaker embedding failed (segment skipped): {}", e);
                            continue;
                        }
                        Err(e) => {
                            error!("Embedding task panicked: {}", e);
                            continue;
                        }
                    }
                };

                let segment_id = self.next_segment_id;
                self.next_segment_id += 1;
                let start_time = win_start as f32 / SAMPLE_RATE as f32;
                let end_time = start_time + window_len as f32 / SAMPLE_RATE as f32;

                let cluster_idx = match nearest_centroid(
                    &self.state.centroids,
                    &embedding,
                    self.cfg.clustering_distance_threshold,
                ) {
                    Some(idx) => idx,
                    None => {
                        self.next_label_no += 1;
                        self.state.centroids.push(embedding.clone());
                        self.state.labels.push(format!("S{}", self.next_label_no));
                        self.state.labels.len() - 1
                    }
                };
                self.state.assignments.insert(segment_id, cluster_idx);
                let label = self.state.labels[cluster_idx].clone();

                self.embeddings.push(SegmentEmbedding {
                    segment_ids: vec![segment_id],
                    start: start_time,
                    end: end_time,
                    embedding,
                });
                self.dirty = true;

                let named = self.matches.get(&label);
                let event = DiarizationEvent::Segment {
                    segment_id,
                    start_time,
                    end_time,
                    cluster: label,
                    name: named.map(|m| m.name.clone()),
                    name_confidence: named.map(|m| m.similarity),
                };
                if self.events.send(event).is_err() {
                    return Err(());
                }
            }
        }
        Ok(())
    }

    fn recluster_and_publish(&mut self) {
        if self.embeddings.is_empty() {
            return;
        }

        let assignments = cluster(&self.embeddings, self.cfg.clustering_distance_threshold);
        let new_state = relabel_stable(
            &self.state,
            &self.embeddings,
            &assignments,
            &mut self.next_label_no,
        );

        let labeled_centroids: Vec<(String, Vec<f32>)> = new_state
            .labels
            .iter()
            .cloned()
            .zip(new_state.centroids.iter().cloned())
            .collect();
        let matches = match &self.roster {
            Some(roster) => match_speakers(&labeled_centroids, roster, self.match_threshold),
            None => HashMap::new(),
        };

        let mut segments: Vec<SegmentLabel> = new_state
            .assignments
            .iter()
            .map(|(&segment_id, &c)| SegmentLabel {
                segment_id,
                cluster: new_state.labels[c].clone(),
            })
            .collect();
        segments.sort_by_key(|s| s.segment_id);

        let mut clusters: Vec<ClusterInfo> = new_state
            .labels
            .iter()
            .map(|label| {
                let m = matches.get(label);
                ClusterInfo {
                    cluster: label.clone(),
                    name: m.map(|m| m.name.clone()),
                    name_confidence: m.map(|m| m.similarity),
                }
            })
            .collect();
        clusters.sort_by(|a, b| a.cluster.cmp(&b.cluster));

        let snapshot = (segments, clusters);
        let changed = self.last_snapshot.as_ref() != Some(&snapshot);

        compact(&mut self.embeddings, &assignments, self.cfg.max_segments);
        self.state = new_state;
        self.matches = matches;

        if changed {
            self.revision += 1;
            let event = DiarizationEvent::Update {
                revision: self.revision,
                segments: snapshot.0.clone(),
                clusters: snapshot.1.clone(),
            };
            self.last_snapshot = Some(snapshot);
            if self.events.send(event).is_err() {
                debug!(
                    "Diarization event receiver dropped for session {}",
                    self.session_id
                );
            }
        } else {
            self.last_snapshot = Some(snapshot);
        }
    }
}

/// Split a VAD speech segment into embedding windows of roughly
/// `target_seconds`. Segments shorter than `min_seconds` are embedded as-is —
/// never merged with a neighbouring segment, which could straddle a speaker
/// turn. A trailing remainder shorter than `min_seconds` is folded into the
/// previous window.
fn split_windows(
    start_sample: usize,
    samples: Vec<f32>,
    target_seconds: f32,
    min_seconds: f32,
) -> Vec<(usize, Vec<f32>)> {
    let target = (target_seconds * SAMPLE_RATE as f32) as usize;
    let min = (min_seconds * SAMPLE_RATE as f32) as usize;
    let n = samples.len();

    if n <= target + min {
        return vec![(start_sample, samples)];
    }

    let mut windows = Vec::new();
    let mut pos = 0;
    while pos < n {
        let remaining = n - pos;
        let len = if remaining < target + min { remaining } else { target };
        windows.push((start_sample + pos, samples[pos..pos + len].to_vec()));
        pos += len;
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_segment_single_window() {
        let wins = split_windows(100, vec![0.0; 16000], 3.0, 1.0);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].0, 100);
        assert_eq!(wins[0].1.len(), 16000);
    }

    #[test]
    fn long_segment_splits_at_target() {
        // 7 s -> 3 s + 3 s + 1 s (trailing window >= min stays separate)
        let wins = split_windows(0, vec![0.0; 7 * 16000], 3.0, 1.0);
        assert_eq!(wins.len(), 3);
        assert_eq!(wins[0].1.len(), 3 * 16000);
        assert_eq!(wins[1].0, 3 * 16000);
        assert_eq!(wins[1].1.len(), 3 * 16000);
        assert_eq!(wins[2].1.len(), 16000);

        // 6.5 s -> 3 s + 3.5 s (remainder below min folds into the last window)
        let wins = split_windows(0, vec![0.0; 104000], 3.0, 1.0);
        assert_eq!(wins.len(), 2);
        assert_eq!(wins[1].1.len(), 56000);
    }

    #[test]
    fn no_window_shorter_than_min() {
        for total_s in [4, 5, 6, 7, 8, 10, 13] {
            let wins = split_windows(0, vec![0.0; total_s * 16000], 3.0, 1.0);
            let sum: usize = wins.iter().map(|w| w.1.len()).sum();
            assert_eq!(sum, total_s * 16000);
            for w in &wins {
                assert!(w.1.len() >= 16000, "window below min for total {total_s}s");
                assert!(w.1.len() <= 4 * 16000 + 16000);
            }
        }
    }
}

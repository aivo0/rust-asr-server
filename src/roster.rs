// Known-speaker roster: read-only consumer of offline-asr's roster.json
// (produced by `offline-asr enroll`). Matching is a direct port of
// offline_asr/speakers.py::match_speakers — unit-normalized centroids,
// cosine = dot product, greedy conflict-free assignment, hard threshold.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::SystemTime;
use tracing::{info, warn};

use crate::clustering::dot;
use crate::speaker_embedding::l2_normalize;

#[derive(Debug, Clone)]
pub struct Roster {
    pub model_version: String,
    pub dimension: usize,
    /// (name, unit-normalized embedding)
    pub speakers: Vec<(String, Vec<f32>)>,
}

#[derive(Debug, Clone)]
pub struct SpeakerMatch {
    pub name: String,
    pub similarity: f32,
}

#[derive(Deserialize)]
struct RosterFile {
    model_version: String,
    #[serde(default)]
    dimension: Option<usize>,
    speakers: HashMap<String, RosterEntry>,
}

#[derive(Deserialize)]
struct RosterEntry {
    embedding: Vec<f32>,
}

pub fn load_roster(path: &Path, expected_model_version: &str) -> Result<Roster> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read roster {:?}", path))?;
    let file: RosterFile =
        serde_json::from_str(&content).with_context(|| format!("invalid roster json {:?}", path))?;

    if file.model_version != expected_model_version {
        anyhow::bail!(
            "roster model_version {:?} does not match configured {:?}; embeddings are not comparable — re-enroll with the matching model",
            file.model_version,
            expected_model_version
        );
    }

    let mut speakers: Vec<(String, Vec<f32>)> = file
        .speakers
        .into_iter()
        .map(|(name, entry)| {
            let mut emb = entry.embedding;
            l2_normalize(&mut emb);
            (name, emb)
        })
        .collect();
    speakers.sort_by(|a, b| a.0.cmp(&b.0));

    let dimension = file
        .dimension
        .or_else(|| speakers.first().map(|(_, e)| e.len()))
        .unwrap_or(0);
    for (name, emb) in &speakers {
        if emb.len() != dimension {
            anyhow::bail!("roster speaker {:?} has dimension {} (expected {})", name, emb.len(), dimension);
        }
    }

    Ok(Roster {
        model_version: file.model_version,
        dimension,
        speakers,
    })
}

/// Watches roster.json and reloads it when the file's mtime changes, so
/// speakers enrolled through offline-asr's registry API are picked up by the
/// next session without a server restart. offline-asr writes the roster with
/// tmp+rename, so a reload never observes a torn file.
pub struct RosterWatcher {
    path: PathBuf,
    expected_model_version: String,
    cache: RwLock<(Option<SystemTime>, Arc<Roster>)>,
}

impl RosterWatcher {
    /// Initial load is fail-fast, same as the previous startup behavior.
    pub fn new(path: PathBuf, expected_model_version: &str) -> Result<Self> {
        let roster = load_roster(&path, expected_model_version)?;
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        Ok(Self {
            path,
            expected_model_version: expected_model_version.to_string(),
            cache: RwLock::new((mtime, Arc::new(roster))),
        })
    }

    /// Current roster, reloading first if the file changed on disk. A failed
    /// reload keeps the previous roster and leaves the cached mtime untouched
    /// so the next call retries.
    pub fn current(&self) -> Arc<Roster> {
        let mtime = match std::fs::metadata(&self.path).and_then(|m| m.modified()) {
            Ok(t) => Some(t),
            Err(e) => {
                warn!("failed to stat roster {:?}: {e}; keeping previous roster", self.path);
                return self.cache.read().unwrap().1.clone();
            }
        };

        {
            let cache = self.cache.read().unwrap();
            if cache.0 == mtime {
                return cache.1.clone();
            }
        }

        let mut cache = self.cache.write().unwrap();
        if cache.0 == mtime {
            return cache.1.clone(); // another thread reloaded while we waited
        }
        match load_roster(&self.path, &self.expected_model_version) {
            Ok(roster) => {
                info!("Speaker roster reloaded: {} speakers from {:?}", roster.speakers.len(), self.path);
                *cache = (mtime, Arc::new(roster));
            }
            Err(e) => {
                warn!("roster reload failed, keeping previous roster: {e:#}");
            }
        }
        cache.1.clone()
    }
}

/// Greedy conflict-free matching of cluster centroids against the roster:
/// all (similarity, cluster, name) pairs sorted descending; each cluster and
/// each name assigned at most once; pairs below `threshold` rejected.
/// Returns cluster label -> match.
pub fn match_speakers(
    clusters: &[(String, Vec<f32>)],
    roster: &Roster,
    threshold: f32,
) -> HashMap<String, SpeakerMatch> {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (ci, (_, centroid)) in clusters.iter().enumerate() {
        for (ri, (_, emb)) in roster.speakers.iter().enumerate() {
            pairs.push((dot(centroid, emb), ci, ri));
        }
    }
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut cluster_used = vec![false; clusters.len()];
    let mut name_used = vec![false; roster.speakers.len()];
    let mut matches = HashMap::new();
    for (sim, ci, ri) in pairs {
        if sim < threshold {
            break;
        }
        if cluster_used[ci] || name_used[ri] {
            continue;
        }
        cluster_used[ci] = true;
        name_used[ri] = true;
        matches.insert(
            clusters[ci].0.clone(),
            SpeakerMatch {
                name: roster.speakers[ri].0.clone(),
                similarity: sim,
            },
        );
    }
    matches
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(v: Vec<f32>) -> Vec<f32> {
        let mut v = v;
        l2_normalize(&mut v);
        v
    }

    fn test_roster() -> Roster {
        Roster {
            model_version: "redimnet2-b6-vb2-vox2-lm".to_string(),
            dimension: 3,
            speakers: vec![
                ("juku".to_string(), unit(vec![0.0, 1.0, 0.0])),
                ("mari".to_string(), unit(vec![1.0, 0.0, 0.0])),
            ],
        }
    }

    #[test]
    fn matches_above_threshold() {
        let clusters = vec![("S1".to_string(), unit(vec![0.95, 0.05, 0.0]))];
        let m = match_speakers(&clusters, &test_roster(), 0.6);
        assert_eq!(m["S1"].name, "mari");
        assert!(m["S1"].similarity > 0.9);
    }

    #[test]
    fn rejects_below_threshold() {
        let clusters = vec![("S1".to_string(), unit(vec![0.0, 0.0, 1.0]))];
        let m = match_speakers(&clusters, &test_roster(), 0.6);
        assert!(m.is_empty());
    }

    #[test]
    fn greedy_no_double_assignment() {
        // Both clusters closest to "mari"; the weaker one must fall back to
        // its next-best available name.
        let clusters = vec![
            ("S1".to_string(), unit(vec![0.99, 0.1, 0.0])),
            ("S2".to_string(), unit(vec![0.8, 0.6, 0.0])),
        ];
        let m = match_speakers(&clusters, &test_roster(), 0.5);
        assert_eq!(m["S1"].name, "mari");
        assert_eq!(m["S2"].name, "juku");
    }

    #[test]
    fn version_mismatch_is_error() {
        let dir = std::env::temp_dir();
        let path = dir.join("roster_version_mismatch_test.json");
        std::fs::write(
            &path,
            r#"{"model_version": "other-model", "speakers": {"x": {"embedding": [1.0, 0.0]}}}"#,
        )
        .unwrap();
        let err = load_roster(&path, "redimnet2-b6-vb2-vox2-lm").unwrap_err();
        assert!(err.to_string().contains("model_version"));
        let _ = std::fs::remove_file(&path);
    }

    fn write_roster(path: &Path, names: &[&str]) {
        let speakers: Vec<String> = names
            .iter()
            .map(|n| format!(r#""{n}": {{"embedding": [1.0, 0.0]}}"#))
            .collect();
        std::fs::write(
            path,
            format!(r#"{{"model_version": "v1", "dimension": 2, "speakers": {{{}}}}}"#, speakers.join(",")),
        )
        .unwrap();
    }

    /// Filesystem mtime granularity can be coarser than test execution; force
    /// a visibly newer mtime instead of sleeping.
    fn bump_mtime(path: &Path) {
        let later = SystemTime::now() + std::time::Duration::from_secs(2);
        let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        f.set_times(std::fs::FileTimes::new().set_modified(later)).unwrap();
    }

    #[test]
    fn watcher_reloads_on_mtime_change() {
        let path = std::env::temp_dir().join("roster_watcher_reload_test.json");
        write_roster(&path, &["a"]);
        let watcher = RosterWatcher::new(path.clone(), "v1").unwrap();
        assert_eq!(watcher.current().speakers.len(), 1);

        write_roster(&path, &["a", "b"]);
        bump_mtime(&path);
        assert_eq!(watcher.current().speakers.len(), 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn watcher_keeps_old_roster_on_invalid_rewrite() {
        let path = std::env::temp_dir().join("roster_watcher_invalid_test.json");
        write_roster(&path, &["a"]);
        let watcher = RosterWatcher::new(path.clone(), "v1").unwrap();

        std::fs::write(&path, "{not json").unwrap();
        bump_mtime(&path);
        assert_eq!(watcher.current().speakers.len(), 1);

        // Recovery: a valid rewrite is picked up on the next call.
        write_roster(&path, &["a", "b"]);
        bump_mtime(&path);
        assert_eq!(watcher.current().speakers.len(), 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn watcher_survives_missing_file() {
        let path = std::env::temp_dir().join("roster_watcher_missing_test.json");
        write_roster(&path, &["a"]);
        let watcher = RosterWatcher::new(path.clone(), "v1").unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(watcher.current().speakers.len(), 1);
    }

    #[test]
    fn load_normalizes_embeddings() {
        let dir = std::env::temp_dir();
        let path = dir.join("roster_load_test.json");
        std::fs::write(
            &path,
            r#"{"model_version": "v1", "dimension": 2, "speakers": {"a": {"embedding": [3.0, 4.0], "num_clips": 1}}}"#,
        )
        .unwrap();
        let roster = load_roster(&path, "v1").unwrap();
        assert_eq!(roster.speakers.len(), 1);
        assert!((roster.speakers[0].1[0] - 0.6).abs() < 1e-6);
        let _ = std::fs::remove_file(&path);
    }
}

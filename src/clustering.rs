// Online speaker clustering: agglomerative (average linkage, cosine distance)
// over the session's accumulated segment embeddings, re-run periodically.
// Cluster labels ("S1", "S2", ...) are kept stable across re-clusters by
// matching new clusters to previous ones via shared segments.

use std::collections::HashMap;

/// One embedded speech window. After compaction a single entry can represent
/// several original announced segments (`segment_ids`), so retroactive
/// relabeling never loses a segment the client already knows about.
#[derive(Debug, Clone)]
pub struct SegmentEmbedding {
    pub segment_ids: Vec<u64>,
    pub start: f32,
    pub end: f32,
    /// Unit-normalized.
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct ClusterState {
    /// segment_id -> index into `labels`/`centroids`.
    pub assignments: HashMap<u64, usize>,
    /// Unit-normalized cluster centroids.
    pub centroids: Vec<Vec<f32>>,
    /// Stable display labels, parallel to `centroids`.
    pub labels: Vec<String>,
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Cosine distance between unit vectors.
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    1.0 - dot(a, b)
}

fn centroid_of(embs: &[SegmentEmbedding], members: &[usize]) -> Vec<f32> {
    let dim = embs[members[0]].embedding.len();
    let mut c = vec![0.0f32; dim];
    for &i in members {
        for (acc, x) in c.iter_mut().zip(&embs[i].embedding) {
            *acc += x;
        }
    }
    crate::speaker_embedding::l2_normalize(&mut c);
    c
}

/// Full agglomerative clustering; returns a cluster index per embedding.
/// Cluster indices are compacted in order of first appearance.
pub fn cluster(embs: &[SegmentEmbedding], distance_threshold: f32) -> Vec<usize> {
    let n = embs.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    // Condensed pairwise distance matrix (upper triangle, row-major).
    let mut condensed = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n - 1 {
        for j in i + 1..n {
            condensed.push(cosine_distance(&embs[i].embedding, &embs[j].embedding));
        }
    }

    let dendrogram = kodama::linkage(&mut condensed, n, kodama::Method::Average);

    // Cut the dendrogram: replay merge steps below the threshold via union-find.
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for (step_idx, step) in dendrogram.steps().iter().enumerate() {
        if step.dissimilarity <= distance_threshold {
            let merged = n + step_idx;
            let a = find(&mut parent, step.cluster1);
            let b = find(&mut parent, step.cluster2);
            parent[a] = merged;
            parent[b] = merged;
        }
    }

    let mut root_to_cluster: HashMap<usize, usize> = HashMap::new();
    let mut assignment = Vec::with_capacity(n);
    for i in 0..n {
        let root = find(&mut parent, i);
        let next = root_to_cluster.len();
        assignment.push(*root_to_cluster.entry(root).or_insert(next));
    }
    assignment
}

/// Build the next ClusterState from a fresh clustering result, reusing
/// previous labels wherever a new cluster shares announced segments with an
/// old one (greedy on shared-segment count, tie-broken by centroid cosine).
pub fn relabel_stable(
    prev: &ClusterState,
    embs: &[SegmentEmbedding],
    new_assignments: &[usize],
    next_label_no: &mut u32,
) -> ClusterState {
    let num_clusters = new_assignments.iter().copied().max().map_or(0, |m| m + 1);

    // Members (embedding indices) per new cluster.
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); num_clusters];
    for (i, &c) in new_assignments.iter().enumerate() {
        members[c].push(i);
    }
    let centroids: Vec<Vec<f32>> = members.iter().map(|m| centroid_of(embs, m)).collect();

    // Overlap counts: (new cluster, prev label) -> shared announced segments.
    let mut overlap: HashMap<(usize, usize), usize> = HashMap::new();
    let mut prev_label_index: HashMap<&str, usize> = HashMap::new();
    for (i, label) in prev.labels.iter().enumerate() {
        prev_label_index.insert(label.as_str(), i);
    }
    for (emb_idx, &c) in new_assignments.iter().enumerate() {
        for sid in &embs[emb_idx].segment_ids {
            if let Some(&prev_cluster) = prev.assignments.get(sid) {
                *overlap.entry((c, prev_cluster)).or_insert(0) += 1;
            }
        }
    }

    // Greedy: highest overlap first; break ties on centroid similarity.
    let mut pairs: Vec<((usize, usize), usize)> = overlap.into_iter().collect();
    pairs.sort_by(|a, b| {
        b.1.cmp(&a.1).then_with(|| {
            let sa = dot(&centroids[a.0 .0], &prev.centroids[a.0 .1]);
            let sb = dot(&centroids[b.0 .0], &prev.centroids[b.0 .1]);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let mut labels: Vec<Option<String>> = vec![None; num_clusters];
    let mut prev_used = vec![false; prev.labels.len()];
    for ((new_c, prev_c), _count) in pairs {
        if labels[new_c].is_none() && !prev_used[prev_c] {
            labels[new_c] = Some(prev.labels[prev_c].clone());
            prev_used[prev_c] = true;
        }
    }
    let labels: Vec<String> = labels
        .into_iter()
        .map(|l| {
            l.unwrap_or_else(|| {
                *next_label_no += 1;
                format!("S{}", next_label_no)
            })
        })
        .collect();

    let mut assignments = HashMap::new();
    for (emb_idx, &c) in new_assignments.iter().enumerate() {
        for &sid in &embs[emb_idx].segment_ids {
            assignments.insert(sid, c);
        }
    }

    ClusterState {
        assignments,
        centroids,
        labels,
    }
}

/// Nearest-centroid lookup for provisional assignment of a fresh segment
/// before the next full re-cluster. Returns None when no centroid is within
/// `max_distance`.
pub fn nearest_centroid(centroids: &[Vec<f32>], embedding: &[f32], max_distance: f32) -> Option<usize> {
    centroids
        .iter()
        .enumerate()
        .map(|(i, c)| (i, cosine_distance(c, embedding)))
        .filter(|(_, d)| *d <= max_distance)
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
}

/// Bound memory/cost for long sessions: while over `max`, merge the oldest
/// adjacent pair belonging to the same cluster into one averaged embedding
/// (keeping all represented segment ids).
pub fn compact(embs: &mut Vec<SegmentEmbedding>, assignments: &[usize], max: usize) -> bool {
    if embs.len() <= max {
        return false;
    }
    let mut assign: Vec<usize> = assignments.to_vec();
    let mut merged_any = false;
    while embs.len() > max {
        let mut merge_at: Option<usize> = None;
        for i in 0..embs.len() - 1 {
            if assign[i] == assign[i + 1] {
                merge_at = Some(i);
                break;
            }
        }
        let Some(i) = merge_at else { break };
        let removed = embs.remove(i + 1);
        assign.remove(i + 1);
        let keep = &mut embs[i];
        for (acc, x) in keep.embedding.iter_mut().zip(&removed.embedding) {
            *acc += x;
        }
        crate::speaker_embedding::l2_normalize(&mut keep.embedding);
        keep.end = removed.end;
        keep.segment_ids.extend(removed.segment_ids);
        merged_any = true;
    }
    merged_any
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(id: u64, start: f32, emb: Vec<f32>) -> SegmentEmbedding {
        let mut embedding = emb;
        crate::speaker_embedding::l2_normalize(&mut embedding);
        SegmentEmbedding {
            segment_ids: vec![id],
            start,
            end: start + 3.0,
            embedding,
        }
    }

    /// Noisy point near a base direction in 8-d space, deterministic.
    fn noisy(base: usize, salt: u64) -> Vec<f32> {
        let mut v = vec![0.0f32; 8];
        v[base] = 1.0;
        for (i, x) in v.iter_mut().enumerate() {
            // cheap deterministic jitter in [-0.1, 0.1]
            let h = (salt.wrapping_mul(6364136223846793005).wrapping_add(i as u64 * 1442695040888963407)) >> 33;
            *x += ((h % 2000) as f32 / 1000.0 - 1.0) * 0.1;
        }
        v
    }

    #[test]
    fn recovers_three_separated_clusters() {
        let mut embs = Vec::new();
        for i in 0..5u64 {
            embs.push(seg(i, i as f32, noisy(0, i)));
            embs.push(seg(100 + i, i as f32, noisy(3, 50 + i)));
            embs.push(seg(200 + i, i as f32, noisy(6, 90 + i)));
        }
        let assign = cluster(&embs, 0.5);
        let n_clusters = assign.iter().max().unwrap() + 1;
        assert_eq!(n_clusters, 3);
        // Embeddings are interleaved: index k*3+g belongs to ground-truth group g.
        for k in 0..5 {
            assert_eq!(assign[k * 3], assign[0]);
            assert_eq!(assign[k * 3 + 1], assign[1]);
            assert_eq!(assign[k * 3 + 2], assign[2]);
        }
    }

    #[test]
    fn single_speaker_single_cluster() {
        let embs: Vec<_> = (0..6u64).map(|i| seg(i, i as f32, noisy(2, i))).collect();
        let assign = cluster(&embs, 0.5);
        assert!(assign.iter().all(|&c| c == 0));
    }

    #[test]
    fn empty_and_singleton() {
        assert!(cluster(&[], 0.5).is_empty());
        let embs = vec![seg(0, 0.0, noisy(1, 7))];
        assert_eq!(cluster(&embs, 0.5), vec![0]);
    }

    #[test]
    fn labels_stay_stable_across_recluster() {
        let mut next = 0u32;
        let mut embs: Vec<_> = (0..4u64).map(|i| seg(i, i as f32, noisy(0, i))).collect();
        let assign = cluster(&embs, 0.5);
        let state1 = relabel_stable(&ClusterState::default(), &embs, &assign, &mut next);
        assert_eq!(state1.labels, vec!["S1"]);

        // A second speaker appears; first speaker must keep label S1.
        for i in 0..4u64 {
            embs.push(seg(100 + i, 10.0 + i as f32, noisy(5, 60 + i)));
        }
        let assign = cluster(&embs, 0.5);
        let state2 = relabel_stable(&state1, &embs, &assign, &mut next);
        assert_eq!(state2.labels.len(), 2);
        assert_eq!(state2.assignments[&0], state2.assignments[&3]);
        assert_eq!(state2.labels[state2.assignments[&0]], "S1");
        assert_eq!(state2.labels[state2.assignments[&100]], "S2");
    }

    #[test]
    fn compact_merges_same_cluster_neighbors() {
        let mut embs: Vec<_> = (0..6u64).map(|i| seg(i, i as f32, noisy(0, i))).collect();
        let assignments = vec![0; 6];
        assert!(compact(&mut embs, &assignments, 3));
        assert_eq!(embs.len(), 3);
        let all_ids: Vec<u64> = embs.iter().flat_map(|e| e.segment_ids.clone()).collect();
        assert_eq!(all_ids.len(), 6, "no announced segment id may be lost");
        // merged embeddings remain unit length
        for e in &embs {
            let n: f32 = e.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn nearest_centroid_respects_threshold() {
        let mut a = vec![1.0, 0.0];
        let mut b = vec![0.0, 1.0];
        crate::speaker_embedding::l2_normalize(&mut a);
        crate::speaker_embedding::l2_normalize(&mut b);
        let centroids = vec![a, b];
        let probe = {
            let mut p = vec![0.9, 0.1];
            crate::speaker_embedding::l2_normalize(&mut p);
            p
        };
        assert_eq!(nearest_centroid(&centroids, &probe, 0.5), Some(0));
        assert_eq!(nearest_centroid(&centroids, &probe, 0.001), None);
    }
}

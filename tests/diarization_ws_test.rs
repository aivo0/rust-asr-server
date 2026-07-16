// End-to-end diarization test over the WebSocket protocol.
//
// Requires a running server with diarization enabled and the fixture roster:
//   ASR_CONFIG=<config with [diarization] enabled=true,
//               [speaker_id] roster_path="./tests/fixtures/roster.json">
//   cargo run --release
// then:
//   cargo test --release --test diarization_ws_test -- --ignored
//
// The fixture (tests/fixtures/two_speakers_16k.wav, ground truth in
// two_speakers_16k.turns.json) is a conversation between "fangjun" and
// "leijun" (both enrolled in the fixture roster) plus one turn from
// "liudehua" (not enrolled).

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::time::Duration;
use tokio_tungstenite::{connect_async, tungstenite::Message};

const WS_URL: &str = "ws://127.0.0.1:8081/ws";
const FIXTURE: &str = "tests/fixtures/two_speakers_16k.wav";

fn read_fixture_i16_bytes() -> Vec<u8> {
    let mut reader = hound::WavReader::open(FIXTURE).expect("fixture wav missing");
    assert_eq!(reader.spec().sample_rate, 16000);
    let samples: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

#[tokio::test]
#[ignore = "requires a running server with diarization enabled (see file header)"]
async fn diarization_over_websocket() {
    let (ws, _) = connect_async(WS_URL).await.expect("server not running?");
    let (mut tx, mut rx) = ws.split();

    tx.send(Message::Text(
        json!({"type": "start", "diarize": true}).to_string(),
    ))
    .await
    .unwrap();

    // Wait for ready
    loop {
        let msg = rx.next().await.expect("connection closed").unwrap();
        if let Message::Text(text) = msg {
            let v: Value = serde_json::from_str(&text).unwrap();
            if v["type"] == "ready" {
                break;
            }
            if v["type"] == "error" {
                panic!("server error on start: {}", v["message"]);
            }
        }
    }

    // Stream audio in ~100 ms binary chunks (real-time-ish pacing so the
    // periodic re-cluster ticks fire during the session).
    let audio = read_fixture_i16_bytes();
    let chunk_bytes = 2 * 1600; // 100 ms of 16 kHz i16
    let stream_task = async {
        for chunk in audio.chunks(chunk_bytes) {
            tx.send(Message::Binary(chunk.to_vec())).await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await; // 5x real-time
        }
        tx.send(Message::Text(json!({"type": "stop"}).to_string()))
            .await
            .unwrap();
    };

    // Collect messages until the channel closes or times out.
    let mut segments: Vec<Value> = Vec::new();
    let mut updates: Vec<Value> = Vec::new();
    let collect_task = async {
        while let Some(Ok(msg)) = rx.next().await {
            if let Message::Text(text) = msg {
                let v: Value = serde_json::from_str(&text).unwrap();
                match v["type"].as_str() {
                    Some("speaker_segment") => segments.push(v),
                    Some("speakers_updated") => updates.push(v),
                    _ => {}
                }
            }
        }
        (segments, updates)
    };

    let (_, (segments, updates)) = tokio::join!(stream_task, async {
        tokio::time::timeout(Duration::from_secs(60), collect_task)
            .await
            .expect("timed out collecting diarization events")
    });

    println!("segments: {}", serde_json::to_string_pretty(&segments).unwrap());
    println!("updates: {}", serde_json::to_string_pretty(&updates).unwrap());

    assert!(
        segments.len() >= 4,
        "expected at least one speaker_segment per turn, got {}",
        segments.len()
    );
    assert!(!updates.is_empty(), "expected at least one speakers_updated");

    // Revisions strictly increase.
    let revisions: Vec<u64> = updates.iter().map(|u| u["revision"].as_u64().unwrap()).collect();
    assert!(
        revisions.windows(2).all(|w| w[0] < w[1]),
        "revisions not strictly increasing: {:?}",
        revisions
    );

    // The final update is authoritative: expect exactly 3 clusters, with the
    // two enrolled speakers named and the third unknown.
    let last = updates.last().unwrap();
    let clusters = last["clusters"].as_array().unwrap();
    assert_eq!(clusters.len(), 3, "expected 3 clusters: {:?}", clusters);
    let names: HashSet<&str> = clusters
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    assert_eq!(
        names,
        HashSet::from(["fangjun", "leijun"]),
        "expected the two enrolled speakers to be named"
    );

    // Every announced segment appears in the final snapshot.
    let announced: HashSet<u64> = segments
        .iter()
        .map(|s| s["segment_id"].as_u64().unwrap())
        .collect();
    let snapshot: HashSet<u64> = last["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["segment_id"].as_u64().unwrap())
        .collect();
    assert_eq!(announced, snapshot, "final snapshot must cover all announced segments");

    // Segment labels agree with ground-truth turns: segments within one turn
    // share a cluster, and turns by the same speaker share a cluster.
    let turns: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/two_speakers_16k.turns.json").unwrap(),
    )
    .unwrap();
    let cluster_of: HashMap<u64, &str> = last["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| (s["segment_id"].as_u64().unwrap(), s["cluster"].as_str().unwrap()))
        .collect();
    let mut speaker_to_cluster: HashMap<String, &str> = HashMap::new();
    for seg in &segments {
        let id = seg["segment_id"].as_u64().unwrap();
        let mid = (seg["start_time"].as_f64().unwrap() + seg["end_time"].as_f64().unwrap()) / 2.0;
        let turn = turns
            .iter()
            .find(|t| mid >= t["start"].as_f64().unwrap() - 0.3 && mid <= t["end"].as_f64().unwrap() + 0.3)
            .unwrap_or_else(|| panic!("segment at {mid:.2}s outside all turns"));
        let speaker = turn["speaker"].as_str().unwrap().to_string();
        let cluster = cluster_of[&id];
        if let Some(prev) = speaker_to_cluster.insert(speaker.clone(), cluster) {
            assert_eq!(prev, cluster, "speaker {speaker} split across clusters");
        }
    }
    assert_eq!(speaker_to_cluster.len(), 3, "expected all 3 speakers observed");
}

use axum::{
    extract::WebSocketUpgrade,
    response::Response,
    routing::get,
    Router,
};
// use std::net::SocketAddr; // Not needed currently
use std::sync::Arc;
use tower::ServiceBuilder;
use tower_http::{cors::CorsLayer, trace::TraceLayer};
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

pub mod config;
pub mod asr;
pub mod tts;
pub mod websocket;
pub mod tts_websocket;
pub mod vad;
pub mod audio_utils;
pub mod benchmark;
pub mod pseudo_streaming;
pub mod performance_analysis;

use config::Config;
use websocket::handle_websocket;
use tts_websocket::handle_tts_websocket;

#[derive(Clone)]
struct AppState {
    asr_service: asr::AsrService,
    tts_service: tts::TtsService,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "rust_asr_server=debug,tower_http=debug".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    let config = Config::load()?;
    info!("Starting ASR/TTS WebSocket server on {}", config.bind_address);

    let asr_service = asr::AsrService::new(&config).await?;

    // Start background timeout monitor for pseudo-streaming sessions
    Arc::new(asr_service.clone()).start_timeout_monitor();

    // Get the shared processing pool from ASR service for TTS
    let processing_pool = asr_service.get_processing_pool();
    let tts_service = tts::TtsService::new(&config, processing_pool).await?;

    let app_state = AppState {
        asr_service,
        tts_service,
    };

    let app = Router::new()
        .route("/ws", get(asr_websocket_handler))
        .route("/asr/v2", get(asr_websocket_handler))
        .route("/asr/v2/tts", get(tts_websocket_handler))
        .layer(
            ServiceBuilder::new()
                .layer(TraceLayer::new_for_http())
                .layer(CorsLayer::permissive()),
        )
        .with_state(app_state);

    let listener = tokio::net::TcpListener::bind(&config.bind_address).await?;
    info!("Server listening on {}", config.bind_address);

    axum::serve(listener, app).await?;

    Ok(())
}

async fn asr_websocket_handler(
    ws: WebSocketUpgrade,
    axum::extract::State(app_state): axum::extract::State<AppState>,
) -> Response {
    ws.on_upgrade(move |socket| handle_websocket(socket, app_state.asr_service))
}

async fn tts_websocket_handler(
    ws: WebSocketUpgrade,
    axum::extract::State(app_state): axum::extract::State<AppState>,
) -> Response {
    ws.on_upgrade(move |socket| handle_tts_websocket(socket, app_state.tts_service))
}

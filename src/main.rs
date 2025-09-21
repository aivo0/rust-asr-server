use axum::{
    extract::WebSocketUpgrade,
    response::Response,
    routing::get,
    Router,
};
// use std::net::SocketAddr; // Not needed currently
use tower::ServiceBuilder;
use tower_http::{cors::CorsLayer, trace::TraceLayer};
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

pub mod config;
pub mod asr;
pub mod websocket;
pub mod vad;
pub mod sherpa_ffi_extended;
pub mod audio_utils;
pub mod benchmark;
pub mod pseudo_streaming;
pub mod performance_analysis;

use config::Config;
use websocket::handle_websocket;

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
    info!("Starting ASR WebSocket server on {}", config.bind_address);

    let asr_service = asr::AsrService::new(&config).await?;

    let app = Router::new()
        .route("/ws", get(websocket_handler))
        .layer(
            ServiceBuilder::new()
                .layer(TraceLayer::new_for_http())
                .layer(CorsLayer::permissive()),
        )
        .with_state(asr_service);

    let listener = tokio::net::TcpListener::bind(&config.bind_address).await?;
    info!("Server listening on {}", config.bind_address);

    axum::serve(listener, app).await?;

    Ok(())
}

async fn websocket_handler(
    ws: WebSocketUpgrade,
    axum::extract::State(asr_service): axum::extract::State<asr::AsrService>,
) -> Response {
    ws.on_upgrade(move |socket| handle_websocket(socket, asr_service))
}

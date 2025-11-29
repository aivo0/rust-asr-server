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

use rust_asr_server::{Config, asr};
use rust_asr_server::websocket::handle_websocket;

#[derive(Clone)]
struct AppState {
    asr_service: asr::AsrService,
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
    info!("Starting ASR WebSocket server on {}", config.bind_address);

    let asr_service = asr::AsrService::new(&config).await?;

    // Start background timeout monitor for pseudo-streaming sessions
    Arc::new(asr_service.clone()).start_timeout_monitor();

    let app_state = AppState {
        asr_service,
    };

    let app = Router::new()
        .route("/ws", get(asr_websocket_handler))
        .route("/asr/v2", get(asr_websocket_handler))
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

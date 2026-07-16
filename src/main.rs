use axum::{
    extract::{Request, State, WebSocketUpgrade},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::Response,
    routing::get,
    Router,
};
// use std::net::SocketAddr; // Not needed currently
use std::sync::Arc;
use tower::ServiceBuilder;
use tower_http::{cors::CorsLayer, trace::TraceLayer};
use tracing::{info, warn};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use rust_asr_server::{Config, asr};
use rust_asr_server::diarization::DiarizationService;
use rust_asr_server::websocket::handle_websocket;

#[derive(Clone)]
struct AppState {
    asr_service: asr::AsrService,
    diar_service: Option<DiarizationService>,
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

    // Optional real-time speaker diarization ([diarization] enabled = true)
    let diar_service = DiarizationService::new(&config.diarization, &config.speaker_id, &config.vad)?;

    let app_state = AppState {
        asr_service,
        diar_service,
    };

    // Optional static API key. When ASR_API_KEY is set, every WebSocket handshake must present it
    // as "Authorization: Bearer <key>" or "X-API-Key: <key>"; when unset, the server is open.
    let api_key = Arc::new(std::env::var("ASR_API_KEY").ok().filter(|k| !k.is_empty()));
    if api_key.is_some() {
        info!("API key authentication is ENABLED");
    } else {
        warn!("ASR_API_KEY not set — the server accepts UNAUTHENTICATED connections");
    }

    let app = Router::new()
        .route("/ws", get(asr_websocket_handler))
        .route("/asr/v2", get(asr_websocket_handler))
        .layer(
            ServiceBuilder::new()
                .layer(TraceLayer::new_for_http())
                .layer(CorsLayer::permissive()),
        )
        // Auth runs outermost (added last) so unauthenticated handshakes are rejected first.
        .layer(middleware::from_fn_with_state(api_key.clone(), require_api_key))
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
    ws.on_upgrade(move |socket| {
        handle_websocket(socket, app_state.asr_service, app_state.diar_service)
    })
}

/// Rejects a request unless it presents the configured key (when one is configured). Accepts either
/// `Authorization: Bearer <key>` or `X-API-Key: <key>`.
async fn require_api_key(
    State(expected): State<Arc<Option<String>>>,
    request: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    if let Some(key) = expected.as_ref() {
        let provided = request
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .or_else(|| {
                request
                    .headers()
                    .get("x-api-key")
                    .and_then(|v| v.to_str().ok())
            });
        match provided {
            Some(p) if constant_time_eq(p.as_bytes(), key.as_bytes()) => {}
            _ => return Err(StatusCode::UNAUTHORIZED),
        }
    }
    Ok(next.run(request).await)
}

/// Length-checked constant-time byte comparison, so key checks don't leak length/content by timing.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

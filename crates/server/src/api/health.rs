//! Worker health and explicit model unloading.

use super::*;

pub(super) async fn health(State(app): State<Arc<App>>) -> (StatusCode, Json<Value>) {
    let stopped = app.stopped.load(Ordering::Acquire);
    let code = if stopped {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    (
        code,
        Json(json!({
            "status": if stopped { "stopped" } else { "ok" },
            "loaded": !stopped && app.loaded.load(Ordering::Relaxed),
            "pending": app.metrics.pending.load(Ordering::Relaxed),
        })),
    )
}

/// Wait for the worker to finish earlier requests and release the model. The next chat reloads it.
pub(super) async fn unload(
    State(app): State<Arc<App>>,
    Extension(slot): Extension<Admission>,
) -> Result<Json<Value>, ApiError> {
    if app.stopped.load(Ordering::Acquire) {
        return Err(Failure::Unavailable("the engine has stopped".into()).into());
    }
    let (done, released) = tokio::sync::oneshot::channel();
    app.jobs
        .send(Command::Unload { done, _slot: slot })
        .map_err(|_| {
            app.stopped.store(true, Ordering::Release);
            Failure::Unavailable("the engine thread is gone".into())
        })?;
    match app.unload_timeout {
        Some(limit) => tokio::time::timeout(limit, released)
            .await
            .map_err(|_| ApiError {
                status: StatusCode::GATEWAY_TIMEOUT,
                kind: "timeout_error",
                msg: "timed out waiting for unload".into(),
            })?,
        None => released.await,
    }
    .map_err(|_| Failure::Unavailable("the engine did not confirm unload".into()))?;
    Ok(Json(json!({"ok": true})))
}

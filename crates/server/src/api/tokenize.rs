use super::*;

pub(super) async fn tokenize(
    State(app): State<Arc<App>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let req = parse(&body)?;
    let text = req
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad("\"content\" must be a string"))?;
    let special = req.get("parse_special").and_then(Value::as_bool) != Some(false);
    let ids = app.tok.encode(text, special);
    if req.get("with_pieces").and_then(Value::as_bool) == Some(true) {
        let v: Vec<Value> = ids
            .iter()
            .map(|&id| {
                let b = app.tok.token_bytes(id);
                match String::from_utf8(b) {
                    Ok(s) => json!({"id": id, "piece": s}),
                    Err(e) => json!({"id": id, "piece": e.into_bytes()}),
                }
            })
            .collect();
        return Ok(Json(json!({"tokens": v})));
    }
    Ok(Json(json!({"tokens": ids})))
}

pub(super) async fn detokenize(
    State(app): State<Arc<App>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let req = parse(&body)?;
    let n = app.tok.tokens.len() as u64;
    let ids = req
        .get("tokens")
        .and_then(Value::as_array)
        .and_then(|a| {
            a.iter()
                .map(|t| t.as_u64().filter(|&t| t < n).map(|t| t as u32))
                .collect::<Option<Vec<u32>>>()
        })
        .ok_or_else(|| ApiError::bad("\"tokens\" must be an array of token ids"))?;
    Ok(Json(
        json!({"content": String::from_utf8_lossy(&app.tok.decode(&ids))}),
    ))
}

pub(super) async fn apply_template(
    State(app): State<Arc<App>>,
    Extension(slot): Extension<Admission>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        render(&app, body)
    })
    .await
    .map_err(|e| ApiError::from(Failure::Internal(e.to_string())))?
}
fn render(app: &App, body: Bytes) -> Result<Json<Value>, ApiError> {
    let req = parse(&body)?;
    let (prompt, image_tokens) = render_prompt(app, &req)?;
    let mut result = json!({"prompt": prompt});
    if image_tokens > 0 {
        result["image_tokens"] = json!(image_tokens);
    }
    Ok(Json(result))
}

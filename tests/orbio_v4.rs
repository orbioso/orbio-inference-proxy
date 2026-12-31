//! Orbio on E2EE v4: the output guard (`X-Orbio-Max-Tokens`) and the
//! default-mode Ed25519 path the gateway uses, with the guard on as in
//! production. v1-v3 and plaintext requests must not need the header.

mod common;

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{HeaderValue, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use tower::ServiceExt;

use vllm_proxy_rs::encryption::v4::{
    decrypt_response_payload_for_client, encrypt_request_envelope_for_client, FrameKind,
};
use vllm_proxy_rs::encryption::{EncryptionAlgo, Endpoint};
use vllm_proxy_rs::signing::Ed25519Context;

const MODEL: &str = "test-model";

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

/// A backend that records every body it is sent and answers an SSE stream.
/// The proxy asks the engine for a stream even for a non-streaming request
/// and reassembles it, as upstream always has.
async fn backend() -> (String, Arc<Mutex<Vec<Value>>>) {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_ref = seen.clone();
    let seen_text = seen.clone();
    let router = Router::new()
        .route(
            "/v1/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen_text.clone();
                async move {
                    seen.lock().await.push(body);
                    let sse = concat!(
                        "data: {\"id\":\"cmpl-orbio\",\"object\":\"text_completion\",\"created\":1,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"text\":\"Hello\",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        StatusCode::OK,
                        [(
                            axum::http::header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream"),
                        )],
                        sse,
                    )
                        .into_response()
                }
            }),
        )
        .route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_ref.clone();
            async move {
                seen.lock().await.push(body);
                let sse = concat!(
                    "data: {\"id\":\"chatcmpl-orbio\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n",
                    "data: {\"id\":\"chatcmpl-orbio\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"total_tokens\":6}}\n\n",
                    "data: [DONE]\n\n"
                );
                (
                    StatusCode::OK,
                    [(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    )],
                    sse,
                )
                    .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (format!("http://{addr}"), seen)
}

fn app(url: &str, guard: bool) -> Router {
    common::build_test_app(url, options(guard))
}

fn options(guard: bool) -> common::TestAppOptions {
    common::TestAppOptions {
        orbio: Some(vllm_proxy_rs::orbio::Settings {
            v4_output_guard: guard,
            ..Default::default()
        }),
        ..Default::default()
    }
}

struct Client {
    key: Ed25519Context,
    server_pub: Vec<u8>,
}

impl Client {
    fn new(seed: u8) -> Self {
        Self {
            key: Ed25519Context::from_key_bytes(&[seed; 32]).unwrap(),
            server_pub: hex::decode(&common::test_signing_pair().ed25519.signing_public_key)
                .unwrap(),
        }
    }

    fn public(&self) -> Vec<u8> {
        hex::decode(&self.key.signing_public_key).unwrap()
    }

    /// The outer v4 chat body and the request's shared secret.
    fn seal(&self, inner: &Value, stream: bool, nonce: [u8; 16]) -> (Vec<u8>, [u8; 32]) {
        self.seal_for(Endpoint::ChatCompletions, inner, stream, nonce)
    }

    fn seal_for(
        &self,
        endpoint: Endpoint,
        inner: &Value,
        stream: bool,
        nonce: [u8; 16],
    ) -> (Vec<u8>, [u8; 32]) {
        let (envelope, secret) = encrypt_request_envelope_for_client(
            inner,
            endpoint,
            MODEL,
            stream,
            EncryptionAlgo::Ed25519,
            &self.server_pub,
            &self.public(),
            now(),
            nonce,
        )
        .unwrap();
        let body = serde_json::to_vec(&json!({
            "model": MODEL,
            "stream": stream,
            "encrypted_request": envelope,
        }))
        .unwrap();
        (body, secret)
    }

    fn request(&self, body: Vec<u8>, max_tokens: Option<&str>) -> Request<Body> {
        self.request_to("/v1/chat/completions", body, max_tokens)
    }

    fn request_to(&self, uri: &str, body: Vec<u8>, max_tokens: Option<&str>) -> Request<Body> {
        let mut request = Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .header("x-signing-algo", "ed25519")
            .header("x-client-pub-key", &self.key.signing_public_key)
            .header("x-model-pub-key", hex::encode(&self.server_pub))
            .header("x-encryption-version", "4");
        if let Some(value) = max_tokens {
            request = request.header("x-orbio-max-tokens", value);
        }
        request.body(Body::from(body)).unwrap()
    }
}

async fn send(app: &Router, request: Request<Body>) -> (StatusCode, Vec<u8>) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap()
        .to_vec();
    (status, body)
}

/// The receipt for `id`, checked as the TS client's `verifyNearSignature`
/// checks it: `signature_kind` is `provider_tee`, `signing_algo` is
/// `ed25519`, `signing_address` is the model key in hex, the signature is
/// 128 hex characters and verifies. Returns the signed text.
async fn signed_text(app: &Router, id: &str) -> String {
    let (status, body) = send(
        app,
        Request::builder()
            .uri(format!(
                "/v1/signature/{id}?model={MODEL}&signing_algo=ed25519"
            ))
            .header("authorization", "Bearer test-token")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "no receipt under {id}");
    let receipt: Value = serde_json::from_slice(&body).unwrap();
    let pair = common::test_signing_pair();
    assert_eq!(receipt["signature_kind"], "provider_tee");
    assert_eq!(receipt["signing_algo"], "ed25519");
    assert_eq!(receipt["signing_address"], pair.ed25519.signing_public_key);
    let signature_hex = receipt["signature"].as_str().unwrap();
    assert_eq!(signature_hex.len(), 128);
    assert!(signature_hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let key = ed25519_dalek::VerifyingKey::from_bytes(
        pair.ed25519
            .signing_address_bytes
            .as_slice()
            .try_into()
            .unwrap(),
    )
    .unwrap();
    let signature = ed25519_dalek::Signature::from_slice(
        &hex::decode(receipt["signature"].as_str().unwrap()).unwrap(),
    )
    .unwrap();
    let text = receipt["text"].as_str().unwrap().to_owned();
    key.verify_strict(text.as_bytes(), &signature).unwrap();
    text
}

/// An engine that streams three chunks (two of content, one of usage) with
/// the given ids, then `[DONE]`.
async fn engine_with_ids(ids: [&'static str; 3]) -> String {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(_body): Json<Value>| async move {
            let chunks = [
                json!({"id": ids[0], "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}, "finish_reason": null}]}),
                json!({"id": ids[1], "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                    "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]}),
                json!({"id": ids[2], "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                    "choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}),
            ];
            let mut sse = String::new();
            for chunk in chunks {
                sse.push_str(&format!("data: {chunk}\n\n"));
            }
            sse.push_str("data: [DONE]\n\n");
            (
                StatusCode::OK,
                [(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                )],
                sse,
            )
                .into_response()
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    format!("http://{addr}")
}

/// Opens every frame of a v4 chat stream. Returns, per event frame, the
/// outer frame and the sealed payload, and the end frame's outer frame.
fn open_stream(
    client: &Client,
    secret: &[u8; 32],
    nonce: &[u8; 16],
    body: &[u8],
) -> (Vec<(Value, Value)>, Value) {
    let (frames, done) = sse_events(body);
    assert!(done);
    let mut events = Vec::new();
    let mut end_id = None;
    for frame in frames {
        let seq = events.len() as u64;
        let open = |cipher: &Value, kind, last| {
            decrypt_response_payload_for_client(
                cipher.as_str().unwrap(),
                EncryptionAlgo::Ed25519,
                secret,
                &client.public(),
                nonce,
                Endpoint::ChatCompletions,
                true,
                kind,
                seq,
                last,
            )
            .unwrap()
            .0
        };
        if frame.get("encrypted_event").is_some() {
            let payload = open(&frame["encrypted_event"], FrameKind::StreamEvent, false);
            events.push((frame.clone(), payload));
        } else {
            let end = open(&frame["encrypted_end"], FrameKind::StreamEnd, true);
            assert_eq!(end["chunk_count"], seq);
            end_id = Some(frame.clone());
        }
    }
    (events, end_id.expect("an end frame"))
}

/// An engine that streams as SGLang does (nightly e96e9675, the box's): a
/// role chunk and a finish chunk with `"usage": null`, running usage on each
/// content delta only when `stream_options.continuous_usage_stats` is set,
/// and a usage-only chunk at the end only when `include_usage` is. With
/// `--enable-cache-report` (on the box) usage carries `cached_tokens`.
/// Records the bodies it is sent.
async fn sglang_like_engine() -> (String, Arc<Mutex<Vec<Value>>>) {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_ref = seen.clone();
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_ref.clone();
            async move {
                let options = body["stream_options"].clone();
                seen.lock().await.push(body);
                let continuous = options["continuous_usage_stats"] == true;
                let include = options["include_usage"] == true;
                let usage = |completion: u64| {
                    json!({"prompt_tokens": 12, "completion_tokens": completion,
                        "total_tokens": 12 + completion,
                        "prompt_tokens_details": {"cached_tokens": 8}})
                };
                let running = |completion| {
                    if continuous {
                        usage(completion)
                    } else {
                        Value::Null
                    }
                };
                let chunk = |delta: Value, finish: Value, usage: Value| {
                    json!({"id": "chatcmpl-sg", "object": "chat.completion.chunk", "created": 1,
                        "model": MODEL, "choices": [{"index": 0, "delta": delta,
                        "logprobs": null, "finish_reason": finish}], "usage": usage})
                };
                let mut chunks = vec![
                    chunk(
                        json!({"role": "assistant", "content": ""}),
                        Value::Null,
                        Value::Null,
                    ),
                    chunk(json!({"content": "Hel"}), Value::Null, running(1)),
                    chunk(json!({"content": "lo"}), Value::Null, running(2)),
                    chunk(json!({}), json!("stop"), Value::Null),
                ];
                if include {
                    chunks.push(
                        json!({"id": "chatcmpl-sg", "object": "chat.completion.chunk",
                        "created": 1, "model": MODEL, "choices": [], "usage": usage(2)}),
                    );
                }
                let mut sse = String::new();
                for chunk in chunks {
                    sse.push_str(&format!("data: {chunk}\n\n"));
                }
                sse.push_str("data: [DONE]\n\n");
                (
                    StatusCode::OK,
                    [(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    )],
                    sse,
                )
                    .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (format!("http://{addr}"), seen)
}

fn sse_events(body: &[u8]) -> (Vec<Value>, bool) {
    let mut events = Vec::new();
    let mut done = false;
    for event in std::str::from_utf8(body).unwrap().split("\n\n") {
        let Some(data) = event.trim().strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            done = true;
            break;
        }
        events.push(serde_json::from_str(data).unwrap());
    }
    (events, done)
}

#[tokio::test]
async fn v4_json_with_the_header_sets_max_tokens_and_signs_the_exact_bodies() {
    let (url, seen) = backend().await;
    let app = app(&url, true);
    let client = Client::new(41);
    let nonce = [0x41; 16];
    let inner = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    let (body, secret) = client.seal(&inner, false, nonce);
    let request_hash = sha256_hex(&body);

    let (status, response) = send(&app, client.request(body, Some("256"))).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&response)
    );

    let forwarded = seen.lock().await[0].clone();
    assert_eq!(forwarded["max_tokens"], 256);
    assert!(forwarded.get("n").is_none());

    let outer: Value = serde_json::from_slice(&response).unwrap();
    assert_eq!(outer["usage"]["completion_tokens"], 2, "{outer}");
    assert!(outer.get("choices").is_none());
    let (answer, _) = decrypt_response_payload_for_client(
        outer["encrypted_response"].as_str().unwrap(),
        EncryptionAlgo::Ed25519,
        &secret,
        &client.public(),
        &nonce,
        Endpoint::ChatCompletions,
        false,
        FrameKind::Response,
        0,
        true,
    )
    .unwrap();
    assert_eq!(answer["choices"][0]["message"]["content"], "Hello");

    assert_eq!(
        signed_text(&app, "chatcmpl-orbio").await,
        format!("{MODEL}:{request_hash}:{}", sha256_hex(&response))
    );
}

#[tokio::test]
async fn v4_stream_with_the_header_ends_with_a_verified_end_frame_and_signature() {
    let (url, seen) = backend().await;
    let app = app(&url, true);
    let client = Client::new(42);
    let nonce = [0x42; 16];
    let inner = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "max_tokens": 64
    });
    let (body, secret) = client.seal(&inner, true, nonce);
    let request_hash = sha256_hex(&body);

    let (status, response) = send(&app, client.request(body, Some("64"))).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&response)
    );
    assert_eq!(seen.lock().await[0]["max_tokens"], 64);

    let (events, done) = sse_events(&response);
    assert!(done);
    assert_eq!(events.len(), 3);
    let open = |frame: &str, kind: FrameKind, seq: u64, last: bool| {
        decrypt_response_payload_for_client(
            frame,
            EncryptionAlgo::Ed25519,
            &secret,
            &client.public(),
            &nonce,
            Endpoint::ChatCompletions,
            true,
            kind,
            seq,
            last,
        )
        .unwrap()
        .0
    };
    let first = open(
        events[0]["encrypted_event"].as_str().unwrap(),
        FrameKind::StreamEvent,
        0,
        false,
    );
    let second = open(
        events[1]["encrypted_event"].as_str().unwrap(),
        FrameKind::StreamEvent,
        1,
        false,
    );
    let end = open(
        events[2]["encrypted_end"].as_str().unwrap(),
        FrameKind::StreamEnd,
        2,
        true,
    );
    assert_eq!(first["choices"][0]["delta"]["content"], "Hel");
    assert_eq!(second["choices"][0]["delta"]["content"], "lo");
    assert_eq!(end, json!({"chunk_count": 2}));
    assert_eq!(events[1]["usage"]["completion_tokens"], 2);

    assert_eq!(
        signed_text(&app, "chatcmpl-orbio").await,
        format!("{MODEL}:{request_hash}:{}", sha256_hex(&response))
    );
}

#[tokio::test]
async fn v4_receipts_are_provider_tee_under_the_id_inside_the_sealed_answer() {
    // The browser takes the receipt id from the authenticated payload and
    // the gateway, which cannot open it, from the outer frame: both must
    // name the receipt the proxy stored.
    const ID: &str = "chatcmpl-engine-7f3a";
    let app = app(&engine_with_ids([ID, ID, ID]).await, true);
    let client = Client::new(49);
    let inner = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});

    // Buffered.
    let nonce = [0xA1; 16];
    let (body, secret) = client.seal(&inner, false, nonce);
    let request_hash = sha256_hex(&body);
    let (status, response) = send(&app, client.request(body, Some("64"))).await;
    assert_eq!(status, StatusCode::OK);
    let outer: Value = serde_json::from_slice(&response).unwrap();
    let (answer, _) = decrypt_response_payload_for_client(
        outer["encrypted_response"].as_str().unwrap(),
        EncryptionAlgo::Ed25519,
        &secret,
        &client.public(),
        &nonce,
        Endpoint::ChatCompletions,
        false,
        FrameKind::Response,
        0,
        true,
    )
    .unwrap();
    assert_eq!(answer["id"], ID);
    assert_eq!(outer["id"], ID);
    assert_eq!(
        signed_text(&app, ID).await,
        format!("{MODEL}:{request_hash}:{}", sha256_hex(&response))
    );

    // Streamed: every event carries the same id, sealed and outer, and the
    // receipt under it covers the exact SSE bytes.
    let nonce = [0xA2; 16];
    let mut streamed = inner.clone();
    streamed["stream"] = json!(true);
    let (body, secret) = client.seal(&streamed, true, nonce);
    let request_hash = sha256_hex(&body);
    let (status, response) = send(&app, client.request(body, Some("64"))).await;
    assert_eq!(status, StatusCode::OK);
    let (events, end_id) = open_stream(&client, &secret, &nonce, &response);
    assert_eq!(events.len(), 3);
    for (outer, payload) in &events {
        assert_eq!(payload["id"], ID);
        assert_eq!(outer["id"], ID);
    }
    assert_eq!(end_id["id"], ID);
    assert_eq!(
        signed_text(&app, ID).await,
        format!("{MODEL}:{request_hash}:{}", sha256_hex(&response))
    );
}

#[tokio::test]
async fn v4_stream_receipt_is_under_the_first_id_the_engine_assigns() {
    // Upstream drops a blank id from the frame and the sealed payload alike,
    // so a client takes the first event that carries one.
    let app = app(
        &engine_with_ids(["", "chatcmpl-late", "chatcmpl-late"]).await,
        true,
    );
    let client = Client::new(50);
    let nonce = [0xA3; 16];
    let inner = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true
    });
    let (body, secret) = client.seal(&inner, true, nonce);
    let request_hash = sha256_hex(&body);
    let (status, response) = send(&app, client.request(body, Some("64"))).await;
    assert_eq!(status, StatusCode::OK);
    let (events, end_id) = open_stream(&client, &secret, &nonce, &response);
    assert!(events[0].0.get("id").is_none());
    assert!(events[0].1.get("id").is_none());
    for (outer, payload) in &events[1..] {
        assert_eq!(payload["id"], "chatcmpl-late");
        assert_eq!(outer["id"], "chatcmpl-late");
    }
    assert_eq!(end_id["id"], "chatcmpl-late");
    assert_eq!(
        signed_text(&app, "chatcmpl-late").await,
        format!("{MODEL}:{request_hash}:{}", sha256_hex(&response))
    );
}

#[tokio::test]
async fn v4_stream_with_include_usage_header_forces_running_usage_into_the_outer_frames() {
    let (url, seen) = sglang_like_engine().await;
    let app = app(&url, true);
    let client = Client::new(51);
    let nonce = [0xB1; 16];
    // The sealed request asks for no usage; the gateway's header wins, after
    // decryption, because only the proxy can see the inner request.
    let inner = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "stream_options": {"include_usage": false}
    });
    let (body, secret) = client.seal(&inner, true, nonce);
    let request_hash = sha256_hex(&body);
    let mut request = client.request(body, Some("64"));
    request
        .headers_mut()
        .insert("x-nearai-include-usage", HeaderValue::from_static("true"));
    let (status, response) = send(&app, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        seen.lock().await[0]["stream_options"],
        json!({"include_usage": true, "continuous_usage_stats": true})
    );

    let (events, end) = open_stream(&client, &secret, &nonce, &response);
    let stated: Vec<Value> = events
        .iter()
        .map(|(outer, _)| outer.get("usage").cloned().unwrap_or(Value::Null))
        .collect();
    let usage = |completion: u64| {
        json!({"prompt_tokens": 12, "completion_tokens": completion,
            "total_tokens": 12 + completion, "prompt_tokens_details": {"cached_tokens": 8}})
    };
    // What SGLang's chunks carry, in the clear: running usage on every
    // content delta and the final usage chunk; none on its role chunk or its
    // finish chunk, which SGLang sends without usage.
    assert_eq!(
        stated,
        vec![Value::Null, usage(1), usage(2), Value::Null, usage(2)]
    );
    assert_eq!(events[1].1["choices"][0]["delta"]["content"], "Hel");
    assert_eq!(events[3].1["choices"][0]["finish_reason"], "stop");
    assert!(end.get("usage").is_none());
    assert_eq!(
        signed_text(&app, "chatcmpl-sg").await,
        format!("{MODEL}:{request_hash}:{}", sha256_hex(&response))
    );

    // Without the header nothing is forced: the sealed request's own
    // stream_options reach the engine as sent, and no event states usage.
    let nonce = [0xB2; 16];
    let (body, secret) = client.seal(&inner, true, nonce);
    let (status, response) = send(&app, client.request(body, Some("64"))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        seen.lock().await[1]["stream_options"],
        json!({"include_usage": false})
    );
    let (events, _) = open_stream(&client, &secret, &nonce, &response);
    assert!(events.iter().all(|(outer, _)| outer.get("usage").is_none()));
}

#[tokio::test]
async fn v4_without_a_valid_header_is_refused_before_decryption_and_dispatch() {
    let (url, seen) = backend().await;
    let app = app(&url, true);
    let client = Client::new(43);
    let inner = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    for (i, header) in [None, Some("0"), Some("-1"), Some("12x"), Some("4294967296")]
        .into_iter()
        .enumerate()
    {
        let (body, _) = client.seal(&inner, false, [0x50 + i as u8; 16]);
        let (status, response) = send(&app, client.request(body, header)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{header:?}");
        let error: Value = serde_json::from_slice(&response).unwrap();
        assert_eq!(error["error"]["param"], "X-Orbio-Max-Tokens");
        if let Some(value) = header {
            assert!(!String::from_utf8_lossy(&response).contains(&format!("\"{value}\"")));
        }
    }
    assert!(seen.lock().await.is_empty());

    // Refused before decryption, so the nonce was never spent: the same
    // sealed body is served once the header is right.
    let (body, _) = client.seal(&inner, false, [0x50; 16]);
    let (status, _) = send(&app, client.request(body, Some("8"))).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn v4_inner_fields_over_the_header_are_refused_without_saying_why() {
    let (url, seen) = backend().await;
    let app = app(&url, true);
    let client = Client::new(44);
    let base = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    let cases = [
        ("n", json!(2)),
        ("best_of", json!(3)),
        ("max_tokens", json!(65)),
        ("max_completion_tokens", json!(1000)),
        ("max_tokens", json!(0)),
        ("max_tokens", json!("64")),
    ];
    for (i, (field, value)) in cases.into_iter().enumerate() {
        let mut inner = base.clone();
        inner[field] = value.clone();
        let nonce = [0x60 + i as u8; 16];
        let (body, _) = client.seal(&inner, false, nonce);
        let (status, response) = send(&app, client.request(body.clone(), Some("64"))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{field} = {value}");
        let error: Value = serde_json::from_slice(&response).unwrap();
        // Upstream's v4 sanitizer: the gateway learns nothing about the
        // sealed request beyond its refusal.
        assert_eq!(error["error"]["message"], "Invalid encrypted request");

        // A guaranteed pre-execution refusal releases the replay nonce.
        let (status, response) = send(&app, client.request(body, Some("64"))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let error: Value = serde_json::from_slice(&response).unwrap();
        assert_ne!(error["error"]["code"], "e2ee_replay");
    }
    assert!(seen.lock().await.is_empty());
}

#[tokio::test]
async fn v4_web_context_search_is_refused_even_where_search_is_configured() {
    // Its loop runs a generation per search round, each bounded on its own,
    // so the total could pass the header.
    let (url, seen) = backend().await;
    let app = common::build_test_app(
        &url,
        common::TestAppOptions {
            web_context_search_url: Some(format!("{url}/search")),
            web_context_search_api_key: Some("test-search-key".to_string()),
            ..options(true)
        },
    );
    let client = Client::new(47);
    let inner = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "news?"}],
        "stream": true,
        "tools": [{"type": "web_context_search"}]
    });
    let (body, _) = client.seal(&inner, true, [0x80; 16]);
    let (status, response) = send(&app, client.request(body, Some("64"))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error: Value = serde_json::from_slice(&response).unwrap();
    assert_eq!(error["error"]["message"], "Invalid encrypted request");
    assert!(seen.lock().await.is_empty());

    // The refusal is the guard's: switched off, the same request reaches
    // the engine.
    let open = common::build_test_app(
        &url,
        common::TestAppOptions {
            web_context_search_url: Some(format!("{url}/search")),
            web_context_search_api_key: Some("test-search-key".to_string()),
            ..options(false)
        },
    );
    let (body, _) = client.seal(&inner, true, [0x81; 16]);
    send(&open, client.request(body, None)).await;
    assert_eq!(seen.lock().await.len(), 1);
}

#[tokio::test]
async fn v4_text_completions_are_guarded_the_same_way() {
    let (url, seen) = backend().await;
    let app = app(&url, true);
    let client = Client::new(48);
    let inner = json!({"model": MODEL, "prompt": "Say hello"});
    let seal = |inner: &Value, nonce: u8| {
        client
            .seal_for(Endpoint::Completions, inner, false, [nonce; 16])
            .0
    };

    // No header: refused before decryption.
    let (status, response) = send(
        &app,
        client.request_to("/v1/completions", seal(&inner, 0x90), None),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error: Value = serde_json::from_slice(&response).unwrap();
    assert_eq!(error["error"]["param"], "X-Orbio-Max-Tokens");

    // More than one choice or prompt, or over the header: refused after
    // decryption.
    for (i, (field, value)) in [
        ("best_of", json!(4)),
        ("n", json!(2)),
        ("max_tokens", json!(17)),
        ("prompt", json!(["one", "two"])),
        ("prompt", json!([[1, 2], [3, 4]])),
    ]
    .into_iter()
    .enumerate()
    {
        let mut sealed = inner.clone();
        sealed[field] = value;
        let body = seal(&sealed, 0x91 + i as u8);
        let (status, response) =
            send(&app, client.request_to("/v1/completions", body, Some("16"))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{field}");
        let error: Value = serde_json::from_slice(&response).unwrap();
        assert_eq!(error["error"]["message"], "Invalid encrypted request");
    }
    assert!(seen.lock().await.is_empty());

    // Within the header: served, with max_tokens set to it.
    let (status, response) = send(
        &app,
        client.request_to("/v1/completions", seal(&inner, 0x9F), Some("16")),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&response)
    );
    assert_eq!(seen.lock().await[0]["max_tokens"], 16);
}

#[tokio::test]
async fn v4_wrong_model_pub_key_is_421_and_the_guard_can_be_switched_off() {
    let (url, seen) = backend().await;
    let client = Client::new(45);
    let inner = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});

    let guarded = app(&url, true);
    let (body, _) = client.seal(&inner, false, [0x70; 16]);
    let mut request = client.request(body, Some("16"));
    let bad_key = "11".repeat(32);
    request
        .headers_mut()
        .insert("x-model-pub-key", bad_key.parse().unwrap());
    let (status, _) = send(&guarded, request).await;
    assert_eq!(status, StatusCode::MISDIRECTED_REQUEST);

    // ORBIO_V4_OUTPUT_GUARD=0: a v4 request without the header is served
    // as NEAR's protocol is written, with nothing added.
    let open = app(&url, false);
    let (body, _) = client.seal(&inner, false, [0x71; 16]);
    let (status, _) = send(&open, client.request(body, None)).await;
    assert_eq!(status, StatusCode::OK);
    let forwarded = seen.lock().await.last().cloned().unwrap();
    assert!(forwarded.get("max_tokens").is_none());
}

#[tokio::test]
async fn v4_requests_naming_an_engine_request_id_are_refused_before_dispatch() {
    let (url, seen) = backend().await;
    let client = Client::new(52);
    let chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    let text = json!({"model": MODEL, "prompt": "hi"});
    let routes = [
        ("/v1/chat/completions", Endpoint::ChatCompletions, &chat),
        ("/v1/completions", Endpoint::Completions, &text),
    ];
    let mut n = 0u8;
    // With the output guard on and off: the refusal is not part of it.
    for guard in [true, false] {
        let app = app(&url, guard);
        for (uri, endpoint, base) in routes {
            for field in ["rid", "request_id"] {
                for stream in [false, true] {
                    let mut inner = base.clone();
                    inner[field] = json!("chatcmpl-someone-else");
                    inner["stream"] = json!(stream);
                    n += 1;
                    let (body, _) = client.seal_for(endpoint, &inner, stream, [n; 16]);
                    let (status, response) =
                        send(&app, client.request_to(uri, body, Some("64"))).await;
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {field} {stream}");
                    let error: Value = serde_json::from_slice(&response).unwrap();
                    assert_eq!(error["error"]["message"], "Invalid encrypted request");
                }
            }
        }
        assert!(seen.lock().await.is_empty());

        // The same requests without the field are served, and the engine
        // assigns the id the receipt is stored under.
        for (uri, endpoint, base) in routes {
            n += 1;
            let (body, _) = client.seal_for(endpoint, base, false, [n; 16]);
            let (status, response) = send(&app, client.request_to(uri, body, Some("64"))).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{uri}: {}",
                String::from_utf8_lossy(&response)
            );
        }
        for forwarded in seen.lock().await.drain(..) {
            assert!(forwarded.get("rid").is_none() && forwarded.get("request_id").is_none());
        }
    }
}

#[tokio::test]
async fn v3_requests_naming_an_engine_request_id_are_refused_and_plaintext_ones_stripped() {
    let (url, seen) = backend().await;
    let app = app(&url, true);
    let fixture: Value = serde_json::from_str(include_str!("fixtures/e2ee-v3.json")).unwrap();
    let vector = fixture["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["signing_algo"] == "ed25519")
        .unwrap()
        .clone();
    let server = common::test_signing_pair();
    let v3 = |extra: Option<&str>| {
        let mut body = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": vector["ciphertext"]}],
        });
        if let Some(field) = extra {
            body[field] = json!("chatcmpl-someone-else");
        }
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .header("x-signing-algo", "ed25519")
            .header("x-client-pub-key", vector["reply_public"].as_str().unwrap())
            .header("x-model-pub-key", &server.ed25519.signing_public_key)
            .header("x-encryption-version", "3")
            .header("x-encrypt-all-fields", "true")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    };
    for field in ["rid", "request_id"] {
        let (status, response) = send(&app, v3(Some(field))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{field}");
        let error: Value = serde_json::from_slice(&response).unwrap();
        assert_eq!(error["error"]["param"], field);
        assert!(!String::from_utf8_lossy(&response).contains("someone-else"));
    }
    assert!(seen.lock().await.is_empty());

    // The refusals released the replay nonce: the same ciphertext without
    // the field is served.
    let (status, response) = send(&app, v3(None)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&response)
    );
    let forwarded = seen.lock().await[0].clone();
    assert_eq!(forwarded["messages"][0]["content"], vector["plaintext"]);

    // Plaintext (zero retention) is not refused: upstream strips the field,
    // so the engine still assigns its own id.
    let plaintext = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "rid": "chatcmpl-someone-else",
        "request_id": "chatcmpl-someone-else"
    });
    let (status, _) = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&plaintext).unwrap()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let forwarded = seen.lock().await[1].clone();
    assert!(forwarded.get("rid").is_none() && forwarded.get("request_id").is_none());
}

#[tokio::test]
async fn plaintext_and_v3_requests_do_not_need_the_header() {
    let (url, seen) = backend().await;
    let app = app(&url, true);

    // Plaintext (zero retention): forwarded as before, nothing added.
    let plaintext = serde_json::to_vec(&json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "n": 2
    }))
    .unwrap();
    let (status, _) = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .body(Body::from(plaintext))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let forwarded = seen.lock().await[0].clone();
    assert!(forwarded.get("max_tokens").is_none());
    assert_eq!(forwarded["n"], 2);

    // v3, as the gateway sends it today: upstream's shared Ed25519 vector,
    // sealed to this test server's key.
    let fixture: Value = serde_json::from_str(include_str!("fixtures/e2ee-v3.json")).unwrap();
    let vector = fixture["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["signing_algo"] == "ed25519")
        .unwrap()
        .clone();
    assert_eq!(vector["field"], "messages[].content");
    let content = vector["ciphertext"].as_str().unwrap();
    let server = common::test_signing_pair();
    let v3 = serde_json::to_vec(&json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 100000
    }))
    .unwrap();
    let (status, response) = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .header("x-signing-algo", "ed25519")
            .header("x-client-pub-key", vector["reply_public"].as_str().unwrap())
            .header("x-model-pub-key", &server.ed25519.signing_public_key)
            .header("x-encryption-version", "3")
            .header("x-encrypt-all-fields", "true")
            .body(Body::from(v3))
            .unwrap(),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&response)
    );
    let forwarded = seen.lock().await[1].clone();
    assert_eq!(forwarded["messages"][0]["content"], vector["plaintext"]);
    assert_eq!(forwarded["max_tokens"], 100000);
    assert!(forwarded.get("n").is_none());
}

//! Orbio's additions to NEAR's inference proxy that are not a change to an
//! upstream function, kept in one module so upstream merges stay small.
//!
//! - [`cache_salt`]: the sealed engine `cache_salt` for E2EE v1-v3 (the
//!   gateway's `cache_salt` + `cache_salt_mac`).
//! - [`output_guard`]: on E2EE v4 completions, `X-Orbio-Max-Tokens`
//!   bounds the output the gateway holds balance for, because v4 hides `n`
//!   and `max_tokens` from it.
//! - [`ensure_chat_inference_id`]: every chat completion carries an
//!   `inference-id` header.
//! - [`refuse_client_request_ids`]: an E2EE chat or text completion that
//!   names its own engine request id is refused.
//!
//! Settings are read once at startup ([`Settings::from_env`]) into
//! `Config::orbio`.

pub mod cache_salt;
pub mod output_guard;

use axum::response::Response;
use serde_json::Value;

use crate::error::AppError;

/// Orbio's switches, read at startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// Accept a plaintext `cache_salt` on a sealed request that has no
    /// `cache_salt_mac` (`ALLOW_PLAINTEXT_CACHE_SALT`, default on). The salt
    /// is still passed through the enclave derivation. Set `0` to drop those
    /// salts. See `docs/cache-salt.md`.
    pub allow_plaintext_cache_salt: bool,
    /// Enforce [`output_guard`] on E2EE v4 chat and text completions
    /// (`ORBIO_V4_OUTPUT_GUARD`, default on; only an explicit `0`, `false`,
    /// `no` or `off` turns it off, see [`output_guard::enabled_from`]).
    pub v4_output_guard: bool,
}

impl Default for Settings {
    /// The production defaults: everything on.
    fn default() -> Self {
        Self {
            allow_plaintext_cache_salt: true,
            v4_output_guard: true,
        }
    }
}

impl Settings {
    pub fn from_env() -> Self {
        Self {
            allow_plaintext_cache_salt: env_flag_default_on("ALLOW_PLAINTEXT_CACHE_SALT"),
            v4_output_guard: output_guard::enabled_from_env(),
        }
    }
}

/// Body fields an engine takes as the request's id: SGLang's `rid` and
/// vLLM's `request_id`, the fields upstream's `strip_client_request_ids`
/// removes. SGLang answers under the `rid` it is given (the OpenAI wire's
/// response id is the rid), and the receipt is stored under the response id.
pub const CLIENT_REQUEST_ID_FIELDS: &[&str] = &["rid", "request_id"];

/// After decryption, before dispatch: refuse an E2EE (any version) chat or
/// text completion that carries a request id field, whatever its value.
/// Upstream strips these fields from every request so the engine assigns its
/// own id; refusing an encrypted one also tells its sender, since an honest
/// client never sends one. The message names the field, never the value, and
/// a v4 route reduces it to the generic refusal.
pub fn refuse_client_request_ids(request: &Value, encrypted: bool) -> Result<(), AppError> {
    let Some(body) = request.as_object().filter(|_| encrypted) else {
        return Ok(());
    };
    match CLIENT_REQUEST_ID_FIELDS
        .iter()
        .find(|field| body.contains_key(**field))
    {
        Some(field) => Err(AppError::InvalidParam {
            param: (*field).to_string(),
            message: "The engine assigns the request id; an E2EE request cannot set one"
                .to_string(),
        }),
        None => Ok(()),
    }
}

/// On when the variable is unset or blank; otherwise `1`, `true` or `yes`
/// (any case) is on and anything else is off.
fn env_flag_default_on(name: &str) -> bool {
    match std::env::var(name) {
        Err(_) => true,
        Ok(raw) if raw.trim().is_empty() => true,
        Ok(raw) => matches!(raw.trim().to_lowercase().as_str(), "1" | "true" | "yes"),
    }
}

/// Chat completions always carry `inference-id`. When usage reporting did
/// not already set one, this is a fresh UUIDv4.
pub fn ensure_chat_inference_id(mut response: Response) -> Response {
    if response.headers().get("inference-id").is_none() {
        let id = uuid::Uuid::new_v4();
        response.headers_mut().insert(
            "inference-id",
            axum::http::HeaderValue::from_str(&id.to_string())
                .expect("UUID contains only header-safe ASCII"),
        );
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_requests_naming_a_request_id_are_refused() {
        for field in CLIENT_REQUEST_ID_FIELDS {
            for value in [
                serde_json::json!("x"),
                Value::Null,
                serde_json::json!(["a"]),
            ] {
                let mut body = serde_json::json!({"model": "m", "messages": []});
                body[*field] = value;
                let err = refuse_client_request_ids(&body, true).unwrap_err();
                assert!(
                    matches!(err, AppError::InvalidParam { ref param, .. } if param == field),
                    "{field}"
                );
                assert!(refuse_client_request_ids(&body, false).is_ok());
            }
        }
        let body = serde_json::json!({"model": "m", "messages": [], "id": "x"});
        assert!(refuse_client_request_ids(&body, true).is_ok());
    }

    #[test]
    fn defaults_are_on() {
        let settings = Settings::default();
        assert!(settings.allow_plaintext_cache_salt);
        assert!(settings.v4_output_guard);
    }

    #[test]
    fn flags_are_on_when_unset_or_blank_and_off_for_anything_but_yes() {
        // Names no other test touches.
        assert!(env_flag_default_on("ORBIO_TEST_FLAG_UNSET_5D1C"));
        for (name, value, on) in [
            ("ORBIO_TEST_FLAG_BLANK_5D1C", "  ", true),
            ("ORBIO_TEST_FLAG_ONE_5D1C", "1", true),
            ("ORBIO_TEST_FLAG_TRUE_5D1C", "TRUE", true),
            ("ORBIO_TEST_FLAG_ZERO_5D1C", "0", false),
            ("ORBIO_TEST_FLAG_OFF_5D1C", "off", false),
        ] {
            std::env::set_var(name, value);
            assert_eq!(env_flag_default_on(name), on, "{name}={value:?}");
            std::env::remove_var(name);
        }
    }

    #[test]
    fn inference_id_is_added_once_and_kept_when_present() {
        let response = ensure_chat_inference_id(Response::new(axum::body::Body::empty()));
        let id = response.headers()["inference-id"]
            .to_str()
            .unwrap()
            .to_owned();
        assert!(uuid::Uuid::parse_str(&id).is_ok());
        let again = ensure_chat_inference_id(response);
        assert_eq!(again.headers()["inference-id"], id.as_str());
    }
}

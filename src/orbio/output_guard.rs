//! Orbio v4 output guard: bounds an E2EE v4 chat or text completion's output
//! by the `X-Orbio-Max-Tokens` header the gateway held balance for.
//!
//! Under v4 the whole request is one sealed frame, so the gateway cannot read
//! `n` or `max_tokens` to bound its hold. It sends the bound in the clear
//! instead, and this guard makes the sealed request keep to it:
//!
//! - [`check_header`], before decryption: the header must be one positive
//!   decimal integer.
//! - [`apply`], on the decrypted inner JSON and before anything is
//!   dispatched: `n` and `best_of` are absent, `null` or `1`; a text
//!   completion has one prompt (a string, one list of token ids, or a list
//!   holding one of those) and no `prompt_embeds`, because the engine
//!   answers every prompt of a batch;
//!   `max_completion_tokens` and `max_tokens`, when present, are positive
//!   integers no larger than the header; `max_tokens` is set when it is
//!   absent (to `max_completion_tokens` when that is present, else to the
//!   header value), so whichever field the engine reads is bounded; and a
//!   `web_context_search` tool is refused, because its loop runs more than
//!   one generation and each would be bounded on its own.
//!
//! Only v4 requests are guarded, on `/v1/chat/completions` and
//! `/v1/completions`. v1-v3 requests keep their visible
//! fields and plaintext (zero retention) requests are not touched. On by
//! default, and the switch fails closed: only an explicit `0`, `false`, `no`
//! or `off` in `ORBIO_V4_OUTPUT_GUARD` turns it off ([`enabled_from`]).
//! Error messages never echo
//! the caller's values; after decryption the route also reduces them to
//! upstream's generic "Invalid encrypted request", so the gateway learns only
//! that the sealed request was refused before generation.

use axum::http::HeaderMap;
use serde_json::Value;

use crate::encryption::EncryptionContext;
use crate::error::AppError;

/// Header carrying the most completion tokens the gateway held balance for.
pub const MAX_TOKENS_HEADER: &str = "x-orbio-max-tokens";

/// Environment variable that switches the guard.
pub const SWITCH_ENV: &str = "ORBIO_V4_OUTPUT_GUARD";

/// Whether the guard is on for a value of [`SWITCH_ENV`]. Only an explicit
/// `0`, `false`, `no` or `off` (any case, trimmed) turns it off; unset, blank
/// or anything else, a typo included, leaves it on.
pub fn enabled_from(raw: Option<&str>) -> bool {
    !raw.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// [`enabled_from`] on the process environment. A value that is not UTF-8
/// leaves the guard on.
pub fn enabled_from_env() -> bool {
    enabled_from(std::env::var(SWITCH_ENV).ok().as_deref())
}

/// Longest accepted header value: enough digits for `u32::MAX`.
const MAX_HEADER_DIGITS: usize = 10;

fn header_error() -> AppError {
    AppError::InvalidParam {
        param: "X-Orbio-Max-Tokens".to_string(),
        message: "X-Orbio-Max-Tokens must be one positive integer on an E2EE v4 request"
            .to_string(),
    }
}

fn param_error(param: &str, message: &str) -> AppError {
    AppError::InvalidParam {
        param: param.to_string(),
        message: message.to_string(),
    }
}

/// True when the guard applies: the switch is on and the request is v4.
pub fn guarded(enabled: bool, encryption: Option<&EncryptionContext>) -> bool {
    enabled && encryption.is_some_and(|ctx| ctx.version == 4)
}

/// The header's value: exactly one header of ASCII digits, `1..=u32::MAX`.
pub fn header_limit(headers: &HeaderMap) -> Result<u64, AppError> {
    let mut values = headers.get_all(MAX_TOKENS_HEADER).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return Err(header_error());
    };
    let raw = value.as_bytes();
    if raw.is_empty() || raw.len() > MAX_HEADER_DIGITS || !raw.iter().all(u8::is_ascii_digit) {
        return Err(header_error());
    }
    std::str::from_utf8(raw)
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|limit| *limit > 0)
        .map(u64::from)
        .ok_or_else(header_error)
}

/// Before decryption: refuse a guarded request whose header is missing or
/// malformed, so no replay nonce is spent and nothing is decrypted.
pub fn check_header(
    headers: &HeaderMap,
    encryption: Option<&EncryptionContext>,
    enabled: bool,
) -> Result<(), AppError> {
    if guarded(enabled, encryption) {
        header_limit(headers)?;
    }
    Ok(())
}

/// True unless `prompt` is a batch: absent, a string, one list of token ids,
/// or a list holding exactly one string or one list of token ids.
fn single_prompt(prompt: Option<&Value>) -> bool {
    let token_ids = |items: &[Value]| items.iter().all(Value::is_number);
    match prompt {
        None | Some(Value::Null) | Some(Value::String(_)) => true,
        Some(Value::Array(items)) if token_ids(items) => true,
        Some(Value::Array(items)) => match items.as_slice() {
            [Value::String(_)] => true,
            [Value::Array(ids)] => token_ids(ids),
            _ => false,
        },
        Some(_) => true,
    }
}

/// After decryption, before dispatch: bound the inner request of a guarded
/// v4 completion. A request the guard does not apply to is untouched.
pub fn apply(
    request: &mut Value,
    headers: &HeaderMap,
    is_v4: bool,
    enabled: bool,
) -> Result<(), AppError> {
    if !(enabled && is_v4) {
        return Ok(());
    }
    let limit = header_limit(headers)?;
    let body = request
        .as_object()
        .ok_or_else(|| AppError::BadRequest("Request body must be a JSON object".to_string()))?;

    for field in ["n", "best_of"] {
        match body.get(field) {
            None | Some(Value::Null) => {}
            Some(value) if value.as_u64() == Some(1) => {}
            Some(_) => {
                return Err(param_error(
                    field,
                    "Only one choice is supported on an E2EE v4 request",
                ))
            }
        }
    }

    if !single_prompt(body.get("prompt")) {
        return Err(param_error(
            "prompt",
            "Only one prompt is supported on an E2EE v4 request",
        ));
    }
    if body.contains_key("prompt_embeds") {
        return Err(param_error(
            "prompt_embeds",
            "prompt_embeds is not supported on an E2EE v4 request",
        ));
    }
    if crate::agent_loop::is_web_context_search_request(request) {
        return Err(param_error(
            "tools",
            "web_context_search is not supported on an E2EE v4 request",
        ));
    }
    let body = request
        .as_object_mut()
        .ok_or_else(|| AppError::BadRequest("Request body must be a JSON object".to_string()))?;

    let bound = |field: &str| -> Result<Option<u64>, AppError> {
        match body.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => match value.as_u64() {
                Some(tokens) if tokens > 0 && tokens <= limit => Ok(Some(tokens)),
                _ => Err(param_error(
                    field,
                    "Must be a positive integer no larger than X-Orbio-Max-Tokens",
                )),
            },
        }
    };
    let max_completion_tokens = bound("max_completion_tokens")?;
    let max_tokens = bound("max_tokens")?;
    if max_tokens.is_none() {
        body.insert(
            "max_tokens".to_string(),
            Value::from(max_completion_tokens.unwrap_or(limit)),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encryption::EncryptionAlgo;
    use serde_json::json;

    #[test]
    fn the_switch_turns_off_only_for_an_explicit_off_value() {
        for off in ["0", "false", "no", "off", "FALSE", " Off ", "No"] {
            assert!(!enabled_from(Some(off)), "{off:?}");
        }
        for on in [
            None,
            Some(""),
            Some("  "),
            Some("1"),
            Some("true"),
            Some("yes"),
        ] {
            assert!(enabled_from(on), "{on:?}");
        }
        // Typos and anything unrecognised fail closed.
        for typo in ["on", "ture", "flase", "of", "disabled", "00", "0 0", "none"] {
            assert!(enabled_from(Some(typo)), "{typo:?}");
        }
    }

    fn ctx(version: u8) -> EncryptionContext {
        EncryptionContext {
            algo: EncryptionAlgo::Ed25519,
            client_pub_key: vec![0x22; 32],
            pq_bundle: None,
            version,
            encrypt_all_fields: true,
        }
    }

    fn headers(values: &[&str]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for value in values {
            headers.append(MAX_TOKENS_HEADER, value.parse().unwrap());
        }
        headers
    }

    fn param(err: AppError) -> String {
        match err {
            AppError::InvalidParam { param, .. } => param,
            other => panic!("expected InvalidParam, got {other:?}"),
        }
    }

    fn guarded_body(body: Value, limit: &str) -> Result<Value, AppError> {
        let mut body = body;
        apply(&mut body, &headers(&[limit]), true, true)?;
        Ok(body)
    }

    #[test]
    fn header_must_be_one_positive_integer() {
        assert_eq!(header_limit(&headers(&["1"])).unwrap(), 1);
        assert_eq!(header_limit(&headers(&["262144"])).unwrap(), 262_144);
        assert_eq!(
            header_limit(&headers(&["4294967295"])).unwrap(),
            u64::from(u32::MAX)
        );
        for bad in [
            "",
            "0",
            "00",
            "-1",
            "+5",
            "1.5",
            "1e3",
            "12a",
            " 7",
            "7 ",
            "4294967296",
            "99999999999",
            "0x10",
        ] {
            let err = header_limit(&headers(&[bad])).unwrap_err();
            assert_eq!(param(err), "X-Orbio-Max-Tokens", "{bad:?}");
        }
        assert!(header_limit(&HeaderMap::new()).is_err());
        assert!(header_limit(&headers(&["5", "5"])).is_err());
    }

    #[test]
    fn header_error_does_not_echo_the_value() {
        let canary = "123456789x";
        let err = header_limit(&headers(&[canary])).unwrap_err();
        let AppError::InvalidParam { message, .. } = err else {
            panic!("expected InvalidParam");
        };
        assert!(!message.contains(canary));
        assert!(!message.contains("123456789"));
    }

    #[test]
    fn check_header_runs_on_v4_only_and_only_when_enabled() {
        let none = HeaderMap::new();
        assert!(check_header(&none, Some(&ctx(4)), true).is_err());
        assert!(check_header(&headers(&["0"]), Some(&ctx(4)), true).is_err());
        assert!(check_header(&headers(&["64"]), Some(&ctx(4)), true).is_ok());
        // v1-v3 and plaintext requests never need the header.
        for version in [1, 2, 3] {
            assert!(check_header(&none, Some(&ctx(version)), true).is_ok());
        }
        assert!(check_header(&none, None, true).is_ok());
        // Switched off: a v4 request without the header passes.
        assert!(check_header(&none, Some(&ctx(4)), false).is_ok());
    }

    #[test]
    fn absent_max_tokens_is_set_to_the_header() {
        let body = guarded_body(json!({"model": "m", "messages": []}), "512").unwrap();
        assert_eq!(body["max_tokens"], 512);
        assert!(body.get("max_completion_tokens").is_none());

        let body = guarded_body(json!({"max_tokens": null, "n": null}), "9").unwrap();
        assert_eq!(body["max_tokens"], 9);
    }

    #[test]
    fn values_within_the_header_are_kept() {
        let body = guarded_body(json!({"max_tokens": 100, "n": 1}), "100").unwrap();
        assert_eq!(body["max_tokens"], 100);
        assert_eq!(body["n"], 1);

        let body =
            guarded_body(json!({"max_tokens": 1, "max_completion_tokens": 50}), "64").unwrap();
        assert_eq!(body["max_tokens"], 1);
        assert_eq!(body["max_completion_tokens"], 50);
    }

    #[test]
    fn max_completion_tokens_alone_also_sets_max_tokens_to_the_same_value() {
        let body = guarded_body(json!({"max_completion_tokens": 30}), "64").unwrap();
        assert_eq!(body["max_completion_tokens"], 30);
        assert_eq!(body["max_tokens"], 30);
    }

    #[test]
    fn values_over_the_header_or_not_positive_integers_are_refused() {
        for field in ["max_tokens", "max_completion_tokens"] {
            for bad in [
                json!(65),
                json!(0),
                json!(-1),
                json!(1.5),
                json!(64.0),
                json!("64"),
                json!(true),
                json!([64]),
                json!({"v": 64}),
                json!(u64::MAX),
            ] {
                let mut body = json!({});
                body[field] = bad.clone();
                let err = guarded_body(body, "64").unwrap_err();
                assert_eq!(param(err), field, "{field} = {bad}");
            }
        }
    }

    #[test]
    fn more_than_one_choice_is_refused() {
        for field in ["n", "best_of"] {
            for bad in [
                json!(2),
                json!(0),
                json!(8),
                json!(1.0),
                json!("1"),
                json!(-1),
            ] {
                let mut body = json!({"max_tokens": 10});
                body[field] = bad.clone();
                let err = guarded_body(body, "64").unwrap_err();
                assert_eq!(param(err), field, "{field} = {bad}");
            }
            let mut ok = json!({"max_tokens": 10});
            ok[field] = json!(1);
            assert!(guarded_body(ok, "64").is_ok());
        }
    }

    #[test]
    fn web_context_search_is_refused_because_it_runs_more_than_one_generation() {
        let err = guarded_body(
            json!({"tools": [{"type": "web_context_search"}], "stream": true}),
            "64",
        )
        .unwrap_err();
        assert_eq!(param(err), "tools");
        // An ordinary function tool is fine.
        let body = guarded_body(
            json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
            "64",
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 64);
    }

    #[test]
    fn a_text_completion_is_bounded_the_same_way() {
        let body = guarded_body(json!({"model": "m", "prompt": "hi"}), "32").unwrap();
        assert_eq!(body["max_tokens"], 32);
        let err = guarded_body(json!({"prompt": "hi", "best_of": 4}), "32").unwrap_err();
        assert_eq!(param(err), "best_of");
        let err = guarded_body(json!({"prompt": "hi", "max_tokens": 33}), "32").unwrap_err();
        assert_eq!(param(err), "max_tokens");
    }

    #[test]
    fn a_batch_of_prompts_is_refused_because_each_gets_its_own_answer() {
        for single in [
            json!("hi"),
            json!([1, 2, 3]),
            json!([]),
            json!(["hi"]),
            json!([[1, 2]]),
        ] {
            let body = guarded_body(json!({"prompt": single.clone()}), "8").unwrap();
            assert_eq!(body["max_tokens"], 8, "{single}");
        }
        for batch in [
            json!(["a", "b"]),
            json!([[1], [2]]),
            json!(["a", [1]]),
            json!([["a"]]),
            json!([[1, "2"]]),
            json!([1, "a"]),
        ] {
            let err = guarded_body(json!({"prompt": batch.clone()}), "8").unwrap_err();
            assert_eq!(param(err), "prompt", "{batch}");
        }
        let err = guarded_body(json!({"prompt_embeds": ["e30="]}), "8").unwrap_err();
        assert_eq!(param(err), "prompt_embeds");
        let err = guarded_body(json!({"prompt": "hi", "prompt_embeds": "e30="}), "8").unwrap_err();
        assert_eq!(param(err), "prompt_embeds");
    }

    #[test]
    fn inner_errors_do_not_echo_values() {
        let err = guarded_body(json!({"max_tokens": 987654}), "64").unwrap_err();
        let AppError::InvalidParam { message, .. } = err else {
            panic!("expected InvalidParam");
        };
        assert!(!message.contains("987654"));
        assert!(!message.contains("64"));
    }

    #[test]
    fn missing_header_after_decryption_is_still_refused() {
        let mut body = json!({"max_tokens": 10});
        let err = apply(&mut body, &HeaderMap::new(), true, true).unwrap_err();
        assert_eq!(param(err), "X-Orbio-Max-Tokens");
    }

    #[test]
    fn v3_plaintext_and_disabled_requests_are_untouched() {
        let original = json!({"n": 4, "best_of": 3, "max_tokens": 100000, "prompt": ["a", "b"]});
        // Not v4 (v1-v3 or plaintext): nothing is checked or added, even
        // without the header.
        let mut body = original.clone();
        apply(&mut body, &HeaderMap::new(), false, true).unwrap();
        assert_eq!(body, original);
        // v4 with the guard switched off.
        let mut body = original.clone();
        apply(&mut body, &HeaderMap::new(), true, false).unwrap();
        assert_eq!(body, original);
        let mut empty = json!({});
        apply(&mut empty, &headers(&["5"]), false, true).unwrap();
        assert_eq!(empty, json!({}));
    }
}

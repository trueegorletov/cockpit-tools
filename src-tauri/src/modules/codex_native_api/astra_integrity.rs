//! Real-time Astra->Luna downgrade guard for the native Codex gateway.
//!
//! Stage 1 (per-slot, 1-strike):
//! - Checks `x-codex-safety-buffering-enabled: true` on `200 OK` responses.
//! - Checks SSE `response.top_p == 0.98` (healthy Astra echoes `1.0`).
//! - Records `HTTP 400: Audio input is not supported`.
//! - Ejects only the offending `account_id` (in-memory immediately + persisted
//!   removal from `codex_local_access.json` `accountIds`), logs JSONL events,
//!   and sends a deduplicated `notify-send` alert.
//! - Circuit breaker: if `>= 3` distinct accounts miss the safety-buffering
//!   header within `60s`, emits `GlobalShiftAlert` instead of wiping the pool.

use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_PROTECTED_MODELS: &[&str] = &["gpt-6.3-astra"];
const DEFAULT_GLOBAL_SHIFT_TRIP_COUNT: usize = 3;
const DEFAULT_GLOBAL_SHIFT_WINDOW_SECS: u64 = 60;
const DEFAULT_NOTIFY_DEDUP_SECS: u64 = 600;
const DEFAULT_IP_SPREAD_GAP: usize = 2;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct PacingConfig {
    pub enabled: bool,
    pub min_tokens: u64,
    pub min_duration_ms: u64,
    pub window: usize,
    pub min_hits: usize,
    pub low_tok_s: f64,
    pub high_tok_s: f64,
}

impl Default for PacingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_tokens: 300,
            min_duration_ms: 3000,
            window: 5,
            min_hits: 3,
            low_tok_s: 45.0,
            high_tok_s: 53.0,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct AstraGuardConfig {
    pub enabled: bool,
    pub protected_models: Vec<String>,
    pub require_safety_buffering_header: bool,
    pub reject_top_p_098: bool,
    pub reject_audio_400: bool,
    pub global_shift_trip_count: usize,
    pub global_shift_window_secs: u64,
    pub notify_desktop: bool,
    pub notify_dedup_secs: u64,
    pub ip_spread_gap: usize,
    pub pacing: PacingConfig,
}

impl Default for AstraGuardConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            protected_models: DEFAULT_PROTECTED_MODELS
                .iter()
                .map(|m| (*m).to_string())
                .collect(),
            require_safety_buffering_header: true,
            reject_top_p_098: true,
            reject_audio_400: true,
            global_shift_trip_count: DEFAULT_GLOBAL_SHIFT_TRIP_COUNT,
            global_shift_window_secs: DEFAULT_GLOBAL_SHIFT_WINDOW_SECS,
            notify_desktop: true,
            notify_dedup_secs: DEFAULT_NOTIFY_DEDUP_SECS,
            ip_spread_gap: DEFAULT_IP_SPREAD_GAP,
            pacing: PacingConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuardVerdict {
    Disabled,
    QuarantinedAndRetry,
    GlobalShiftAlert,
}

#[derive(Default)]
struct GuardState {
    quarantined: HashSet<String>,
    missing_sb_events: VecDeque<(Instant, String)>,
    last_notify: HashMap<(String, String), Instant>,
    global_shift_alerted_at: Option<Instant>,
    recent_ips: VecDeque<String>,
    account_last_seq: HashMap<String, u64>,
    dispatch_seq: u64,
    pacing_samples: HashMap<String, VecDeque<f64>>,
}

static STATE: OnceLock<Mutex<GuardState>> = OnceLock::new();
static CONFIG: OnceLock<AstraGuardConfig> = OnceLock::new();

fn state() -> &'static Mutex<GuardState> {
    STATE.get_or_init(|| Mutex::new(GuardState::default()))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

fn load_config() -> AstraGuardConfig {
    if let Some(home) = home_dir() {
        let path = home.join(".cockpit_tools/astra_guard_config.json");
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str::<AstraGuardConfig>(&raw) {
                return cfg;
            }
        }
    }
    AstraGuardConfig::default()
}

pub(crate) fn config() -> &'static AstraGuardConfig {
    CONFIG.get_or_init(load_config)
}

pub(crate) fn is_protected_model(requested: &str, upstream: &str) -> bool {
    let cfg = config();
    if !cfg.enabled {
        return false;
    }
    cfg.protected_models.iter().any(|model| {
        model.eq_ignore_ascii_case(requested) || model.eq_ignore_ascii_case(upstream)
    })
}

pub(crate) fn is_quarantined(account_id: &str) -> bool {
    state()
        .lock()
        .map(|s| s.quarantined.contains(account_id))
        .unwrap_or(false)
}

/// Returns `true` when `x-codex-safety-buffering-enabled` is missing or not `"true"`.
pub(crate) fn missing_safety_buffering(headers: &HeaderMap) -> bool {
    if !config().require_safety_buffering_header {
        return false;
    }
    !headers
        .get("x-codex-safety-buffering-enabled")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
}

/// Checks SSE events for silently downgraded `top_p == 0.98` (healthy Astra is `1.0`).
pub(crate) fn detect_degraded_top_p(event: &Value) -> Option<f64> {
    if !config().reject_top_p_098 {
        return None;
    }
    let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
    if !matches!(
        kind,
        "response.created" | "response.in_progress" | "response.completed"
    ) {
        return None;
    }
    let top_p = event
        .pointer("/response/top_p")
        .or_else(|| event.get("top_p"))
        .and_then(Value::as_f64)?;
    ((top_p - 0.98).abs() < 1e-4).then_some(top_p)
}

pub(crate) fn sanitize_proxy(proxy_url: Option<&str>) -> String {
    let Some(raw) = proxy_url.filter(|s| !s.is_empty()) else {
        return "NONE".to_string();
    };
    if let Ok(parsed) = reqwest::Url::parse(raw) {
        let host = parsed.host_str().unwrap_or("?");
        return match parsed.port() {
            Some(port) => format!("{}://{host}:{port}", parsed.scheme()),
            None => format!("{}://{host}", parsed.scheme()),
        };
    }
    "CONFIGURED".to_string()
}

pub(crate) fn egress_host_key(proxy_url: Option<&str>) -> String {
    let Some(raw) = proxy_url.filter(|s| !s.is_empty()) else {
        return "DIRECT".to_string();
    };
    if let Ok(parsed) = reqwest::Url::parse(raw) {
        if let Some(host) = parsed.host_str() {
            return host.to_ascii_lowercase();
        }
    }
    raw.to_ascii_lowercase()
}

fn ip_spread_sort_key_in_state(
    guard: &GuardState,
    account_id: &str,
    egress_host: &str,
) -> (u8, u64) {
    let in_recent = guard.recent_ips.iter().any(|ip| ip == egress_host);
    let is_last = guard
        .recent_ips
        .back()
        .is_some_and(|ip| ip == egress_host);
    let tier = if !in_recent {
        0
    } else if !is_last {
        1
    } else {
        2
    };
    let last_seq = guard.account_last_seq.get(account_id).copied().unwrap_or(0);
    (tier, last_seq)
}

/// Returns `(ip_distance_tier, lru_seq)` for `CodexLocalAccessRoutingStrategy::IpSpread`.
pub(crate) fn ip_spread_sort_key(account_id: &str, egress_host: &str) -> (u8, u64) {
    state()
        .lock()
        .map(|g| ip_spread_sort_key_in_state(&g, account_id, egress_host))
        .unwrap_or((0, 0))
}

fn note_dispatched_in_state(
    guard: &mut GuardState,
    gap: usize,
    account_id: &str,
    egress_host: &str,
) {
    if !account_id.is_empty() {
        guard.dispatch_seq = guard.dispatch_seq.saturating_add(1);
        guard
            .account_last_seq
            .insert(account_id.to_string(), guard.dispatch_seq);
    }
    if gap > 0 && !egress_host.is_empty() {
        guard.recent_ips.push_back(egress_host.to_string());
        while guard.recent_ips.len() > gap {
            guard.recent_ips.pop_front();
        }
    }
}

pub(crate) fn note_dispatched(account_id: &str, proxy_url: Option<&str>) {
    let host_key = egress_host_key(proxy_url);
    let gap = config().ip_spread_gap;
    if let Ok(mut guard) = state().lock() {
        note_dispatched_in_state(&mut guard, gap, account_id, &host_key);
    }
}

#[allow(dead_code)]
pub(crate) fn restore_quarantined(account_id: &str) -> bool {
    let removed = state()
        .lock()
        .map(|mut g| g.quarantined.remove(account_id))
        .unwrap_or(false);
    if removed {
        tracing::info!(
            target: "codex_api",
            "[AstraGuard] RESTORED slot={account_id} from in-memory quarantine"
        );
        append_event_async("fork_restore", account_id, "", "", "MANUAL_RESTORE", "restored in memory");
    }
    removed
}

fn record_pacing_in_state(
    guard: &mut GuardState,
    cfg: &PacingConfig,
    account_id: &str,
    output_tokens: u64,
    output_generation_ms: u64,
) -> Option<(f64, usize, usize)> {
    if !cfg.enabled
        || account_id.is_empty()
        || output_tokens < cfg.min_tokens
        || output_generation_ms < cfg.min_duration_ms
    {
        return None;
    }
    let tok_s = output_tokens as f64 / (output_generation_ms as f64 / 1000.0);
    let samples = guard
        .pacing_samples
        .entry(account_id.to_string())
        .or_default();
    samples.push_back(tok_s);
    let cap = cfg.window.max(1);
    while samples.len() > cap {
        samples.pop_front();
    }
    let hits = samples
        .iter()
        .filter(|&&s| s >= cfg.low_tok_s && s <= cfg.high_tok_s)
        .count();
    (hits >= cfg.min_hits).then_some((tok_s, hits, samples.len()))
}

/// Soft retrospective pacing detector (~50 tok/s Luna cap). Never auto-quarantines.
pub(crate) fn record_pacing(
    account_id: &str,
    model: &str,
    output_tokens: u64,
    output_generation_ms: u64,
) {
    let cfg = config();
    if !cfg.enabled || !cfg.pacing.enabled {
        return;
    }
    let now = Instant::now();
    let (alert, should_notify) = {
        let Ok(mut guard) = state().lock() else {
            return;
        };
        let Some((tok_s, hits, total)) = record_pacing_in_state(
            &mut guard,
            &cfg.pacing,
            account_id,
            output_tokens,
            output_generation_ms,
        ) else {
            return;
        };
        let key = (account_id.to_string(), "SUSPICIOUS_PACING".to_string());
        let notify = cfg.notify_desktop
            && guard
                .last_notify
                .get(&key)
                .is_none_or(|t| now.duration_since(*t) >= Duration::from_secs(cfg.notify_dedup_secs));
        if notify {
            guard.last_notify.insert(key, now);
        }
        ((tok_s, hits, total), notify)
    };
    let detail = format!(
        "last={:.1} tok/s ({}/{} recent long outputs in {:.0}-{:.0} tok/s band)",
        alert.0, alert.1, alert.2, cfg.pacing.low_tok_s, cfg.pacing.high_tok_s
    );
    tracing::warn!(
        target: "codex_api",
        "[AstraGuard] SOFT ALERT SUSPICIOUS_PACING slot={account_id} model={model}: {detail}"
    );
    append_event_async(
        "soft_pacing_alert",
        account_id,
        model,
        "",
        "SUSPICIOUS_PACING",
        &detail,
    );
    if should_notify {
        send_notification_async(
            "Cockpit Astra Guard: Pacing Alert",
            &format!("Suspicious ~50 tok/s pacing on {account_id} ({model}): {detail}"),
        );
    }
}

fn evaluate_circuit_breaker(
    guard: &mut GuardState,
    cfg: &AstraGuardConfig,
    account_id: &str,
    reason: &str,
    now: Instant,
) -> bool {
    if reason != "MISSING_SB" || cfg.global_shift_trip_count == 0 {
        return false;
    }
    let window = Duration::from_secs(cfg.global_shift_window_secs.max(1));
    while let Some((ts, _)) = guard.missing_sb_events.front() {
        if now.duration_since(*ts) > window {
            guard.missing_sb_events.pop_front();
        } else {
            break;
        }
    }
    guard
        .missing_sb_events
        .push_back((now, account_id.to_string()));
    let distinct: HashSet<&str> = guard
        .missing_sb_events
        .iter()
        .map(|(_, id)| id.as_str())
        .collect();
    distinct.len() >= cfg.global_shift_trip_count
}

pub(crate) fn handle_downgrade(
    account_id: &str,
    model: &str,
    proxy_url: Option<&str>,
    reason: &str,
    detail: &str,
) -> GuardVerdict {
    let cfg = config();
    if !cfg.enabled || account_id.is_empty() {
        return GuardVerdict::Disabled;
    }
    if reason == "AUDIO_400" && !cfg.reject_audio_400 {
        return GuardVerdict::Disabled;
    }
    if reason == "MISSING_SB" && !cfg.require_safety_buffering_header {
        return GuardVerdict::Disabled;
    }
    if reason == "TOP_P_098" && !cfg.reject_top_p_098 {
        return GuardVerdict::Disabled;
    }

    let now = Instant::now();
    let proxy_clean = sanitize_proxy(proxy_url);
    let (verdict, should_notify, already_quarantined) = {
        let Ok(mut guard) = state().lock() else {
            return GuardVerdict::Disabled;
        };
        if evaluate_circuit_breaker(&mut guard, cfg, account_id, reason, now) {
            let notify = cfg.notify_desktop
                && guard
                    .global_shift_alerted_at
                    .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(cfg.notify_dedup_secs));
            if notify {
                guard.global_shift_alerted_at = Some(now);
            }
            (GuardVerdict::GlobalShiftAlert, notify, false)
        } else {
            let newly_quarantined = guard.quarantined.insert(account_id.to_string());
            let key = (account_id.to_string(), reason.to_string());
            let notify = cfg.notify_desktop
                && guard
                    .last_notify
                    .get(&key)
                    .is_none_or(|t| now.duration_since(*t) >= Duration::from_secs(cfg.notify_dedup_secs));
            if notify {
                guard.last_notify.insert(key, now);
            }
            (
                GuardVerdict::QuarantinedAndRetry,
                notify,
                !newly_quarantined,
            )
        }
    };

    match verdict {
        GuardVerdict::GlobalShiftAlert => {
            tracing::warn!(
                target: "codex_api",
                "[AstraGuard] GLOBAL_SHIFT alert triggered by {reason} on account={account_id} model={model} proxy={proxy_clean}: {detail} — NOT quarantining further accounts"
            );
            append_event_async(
                "global_shift_alert",
                account_id,
                model,
                &proxy_clean,
                reason,
                detail,
            );
            if should_notify {
                send_notification_async(
                    "Cockpit Astra Guard: GLOBAL SHIFT",
                    &format!(
                        "Multiple accounts lost x-codex-safety-buffering-enabled on {model}. Pool quarantine paused. Last: {account_id}"
                    ),
                );
            }
        }
        GuardVerdict::QuarantinedAndRetry => {
            tracing::warn!(
                target: "codex_api",
                "[AstraGuard] QUARANTINE slot={account_id} model={model} proxy={proxy_clean} reason={reason} detail={detail} already_quarantined={already_quarantined}"
            );
            if !already_quarantined {
                let acct = account_id.to_string();
                let rsn = reason.to_string();
                let dtl = detail.to_string();
                let mdl = model.to_string();
                let prx = proxy_clean.clone();
                std::thread::spawn(move || {
                    let remaining = persist_quarantine_in_local_access(&acct);
                    append_event_sync(
                        "fork_auto_quarantine",
                        &acct,
                        &mdl,
                        &prx,
                        &rsn,
                        &format!("{dtl} (remaining_pool={remaining})"),
                    );
                });
            }
            if should_notify {
                send_notification_async(
                    "Cockpit Astra Guard",
                    &format!(
                        "Ejected {account_id} ({proxy_clean}) on {model}: {reason}. Rotating to next slot."
                    ),
                );
            }
        }
        GuardVerdict::Disabled => {}
    }

    verdict
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn persist_quarantine_in_local_access(account_id: &str) -> usize {
    let Some(home) = home_dir() else {
        return 0;
    };
    let path = home.join(".cockpit_tools/codex_local_access.json");
    let Ok(raw) = fs::read_to_string(&path) else {
        return 0;
    };
    let Ok(mut doc) = serde_json::from_str::<Value>(&raw) else {
        return 0;
    };
    let Some(ids) = doc.get_mut("accountIds").and_then(Value::as_array_mut) else {
        return 0;
    };
    let before = ids.len();
    ids.retain(|v| v.as_str() != Some(account_id));
    let remaining = ids.len();
    if remaining == before {
        return remaining;
    }

    let ts = unix_secs();
    let bak = path.with_file_name(format!("codex_local_access.json.bak-astra-guard-{ts}"));
    let _ = fs::write(&bak, raw.as_bytes());
    let rev = doc
        .get("accountPoolRevision")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .saturating_add(1);
    doc["accountPoolRevision"] = Value::from(rev);
    doc["updatedAt"] = Value::from(ts.saturating_mul(1000));

    let tmp = path.with_file_name(format!(".codex_local_access.json.tmp.{}", std::process::id()));
    if let Ok(encoded) = serde_json::to_string_pretty(&doc) {
        if fs::write(&tmp, format!("{encoded}\n")).is_ok() {
            let _ = fs::rename(&tmp, &path);
        }
    }
    remaining
}

fn append_event_async(
    action: &str,
    account_id: &str,
    model: &str,
    proxy: &str,
    reason: &str,
    detail: &str,
) {
    let (action, account_id, model, proxy, reason, detail) = (
        action.to_string(),
        account_id.to_string(),
        model.to_string(),
        proxy.to_string(),
        reason.to_string(),
        detail.to_string(),
    );
    std::thread::spawn(move || {
        append_event_sync(&action, &account_id, &model, &proxy, &reason, &detail);
    });
}

fn append_event_sync(
    action: &str,
    account_id: &str,
    model: &str,
    proxy: &str,
    reason: &str,
    detail: &str,
) {
    let Some(home) = home_dir() else {
        return;
    };
    let path = home.join("Documents/codex-proxy-routing/astra_guard_events.jsonl");
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let event = serde_json::json!({
        "ts": unix_secs(),
        "source": "cockpit_fork_native_gateway",
        "action": action,
        "cockpit_id": account_id,
        "model": model,
        "proxy": proxy,
        "reason": reason,
        "detail": detail,
    });
    if let Ok(line) = serde_json::to_string(&event) {
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(file, "{line}");
        }
    }
}

fn send_notification_async(title: &str, body: &str) {
    let title = title.to_string();
    let body = body.to_string();
    std::thread::spawn(move || {
        let _ = Command::new("notify-send")
            .args(["-u", "critical", &title, &body])
            .status();
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use serde_json::json;

    #[test]
    fn missing_sb_header_detection() {
        let mut h = HeaderMap::new();
        assert!(missing_safety_buffering(&h));

        h.insert(
            "x-codex-safety-buffering-enabled",
            HeaderValue::from_static("false"),
        );
        assert!(missing_safety_buffering(&h));

        h.insert(
            "x-codex-safety-buffering-enabled",
            HeaderValue::from_static("true"),
        );
        assert!(!missing_safety_buffering(&h));

        h.insert(
            "x-codex-safety-buffering-enabled",
            HeaderValue::from_static(" TRUE "),
        );
        assert!(!missing_safety_buffering(&h));
    }

    #[test]
    fn top_p_098_detection() {
        assert_eq!(
            detect_degraded_top_p(&json!({"type": "response.created", "response": {"top_p": 0.98}})),
            Some(0.98)
        );
        assert_eq!(
            detect_degraded_top_p(&json!({"type": "response.created", "response": {"top_p": 1.0}})),
            None
        );
        assert_eq!(
            detect_degraded_top_p(&json!({"type": "response.output_text.delta", "top_p": 0.98})),
            None
        );
    }

    #[test]
    fn circuit_breaker_trips_on_three_distinct_accounts() {
        let cfg = AstraGuardConfig::default();
        let mut guard = GuardState::default();
        let now = Instant::now();
        assert!(!evaluate_circuit_breaker(&mut guard, &cfg, "a1", "MISSING_SB", now));
        assert!(!evaluate_circuit_breaker(&mut guard, &cfg, "a1", "MISSING_SB", now));
        assert!(!evaluate_circuit_breaker(&mut guard, &cfg, "a2", "MISSING_SB", now));
        assert!(evaluate_circuit_breaker(&mut guard, &cfg, "a3", "MISSING_SB", now));
    }

    #[test]
    fn ip_spread_alternates_distinct_ips_with_gap_2() {
        let mut guard = GuardState::default();
        note_dispatched_in_state(&mut guard, 2, "a1", "85.255.181.158");
        note_dispatched_in_state(&mut guard, 2, "b1", "200.203.4.3");

        let k_a2 = ip_spread_sort_key_in_state(&guard, "a2", "85.255.181.158");
        let k_b2 = ip_spread_sort_key_in_state(&guard, "b2", "200.203.4.3");
        let k_c1 = ip_spread_sort_key_in_state(&guard, "c1", "178.209.72.148");

        assert_eq!(k_c1.0, 0); // strictly outside recent_ips
        assert_eq!(k_a2.0, 1); // in recent_ips, not the last one
        assert_eq!(k_b2.0, 2); // equal to the very last IP
        assert!(k_c1 < k_a2 && k_a2 < k_b2);
    }

    #[test]
    fn pacing_detector_triggers_soft_alert_only_after_min_hits() {
        let cfg = PacingConfig::default();
        let mut guard = GuardState::default();
        assert!(record_pacing_in_state(&mut guard, &cfg, "a1", 500, 10_000).is_none()); // 50 tok/s (1/1)
        assert!(record_pacing_in_state(&mut guard, &cfg, "a1", 500, 10_000).is_none()); // 50 tok/s (2/2)
        assert!(record_pacing_in_state(&mut guard, &cfg, "a1", 100, 2_000).is_none()); // too short, ignored
        assert!(record_pacing_in_state(&mut guard, &cfg, "a1", 900, 10_000).is_none()); // 90 tok/s (2/3)
        let alert = record_pacing_in_state(&mut guard, &cfg, "a1", 490, 10_000); // 49 tok/s (3/4)
        assert!(alert.is_some());
        assert_eq!(alert.unwrap().1, 3);
    }
}

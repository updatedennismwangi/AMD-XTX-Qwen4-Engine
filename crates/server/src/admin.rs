//! Management console: engine/GPU state, WebSocket snapshots and the parked-cache free request.
//!
//! The model API stays on the same listener; the console is served from `ui/dist` at `/admin`.
//! Snapshots are cheap: the GPU monitor reads sysfs once a second, the engine thread updates a few
//! atomics per round, and each connected WebSocket sends the latest snapshot at a fixed cadence.

use crate::api::App;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{StatusCode, Uri, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::time::{MissedTickBehavior, interval};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn bits(v: f64) -> u64 {
    v.to_bits()
}

fn from_bits(v: u64) -> f64 {
    f64::from_bits(v)
}

/// What the engine thread is doing right now. Atomics only: no lock or allocation per token.
pub struct Live {
    active: AtomicBool,
    /// 0 idle, 1 prefill, 2 decode.
    phase: AtomicUsize,
    prompt_done: AtomicUsize,
    prompt_total: AtomicUsize,
    generated: AtomicUsize,
    prefill_tps: AtomicU64,
    decode_tps: AtomicU64,
    last_prefill_tps: AtomicU64,
    last_decode_tps: AtomicU64,
    /// First prompt position reported for this request. A resumed request starts at the reused
    /// prefix, so the rate must count `done - prefill_base`, not `done`.
    prefill_base: AtomicUsize,
    prefill_base_set: AtomicBool,
    started_ms: AtomicU64,
    decode_started_ms: AtomicU64,
}

impl Default for Live {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            phase: AtomicUsize::new(0),
            prompt_done: AtomicUsize::new(0),
            prompt_total: AtomicUsize::new(0),
            generated: AtomicUsize::new(0),
            prefill_tps: AtomicU64::new(0),
            decode_tps: AtomicU64::new(0),
            last_prefill_tps: AtomicU64::new(0),
            last_decode_tps: AtomicU64::new(0),
            prefill_base: AtomicUsize::new(0),
            prefill_base_set: AtomicBool::new(false),
            started_ms: AtomicU64::new(0),
            decode_started_ms: AtomicU64::new(0),
        }
    }
}

impl Live {
    pub fn start(&self, prompt_total: usize) {
        self.prompt_done.store(0, Ordering::Relaxed);
        self.prompt_total.store(prompt_total, Ordering::Relaxed);
        self.generated.store(0, Ordering::Relaxed);
        self.prefill_tps.store(0, Ordering::Relaxed);
        self.decode_tps.store(0, Ordering::Relaxed);
        self.prefill_base.store(0, Ordering::Relaxed);
        self.prefill_base_set.store(false, Ordering::Relaxed);
        self.started_ms.store(now_ms(), Ordering::Relaxed);
        self.decode_started_ms.store(0, Ordering::Relaxed);
        self.phase.store(1, Ordering::Relaxed);
        self.active.store(true, Ordering::Relaxed);
    }

    pub fn progress(&self, done: usize, total: usize) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        self.phase.store(1, Ordering::Relaxed);
        self.prompt_done.store(done, Ordering::Relaxed);
        self.prompt_total.store(total, Ordering::Relaxed);
        let now = now_ms();
        if !self.prefill_base_set.swap(true, Ordering::Relaxed) {
            // The first callback is the position after prefix reuse (0 for a cold request).
            // Reset the clock here so reused tokens cannot inflate the rate.
            self.prefill_base.store(done, Ordering::Relaxed);
            self.started_ms.store(now, Ordering::Relaxed);
            return;
        }
        let base = self.prefill_base.load(Ordering::Relaxed);
        let ms = now.saturating_sub(self.started_ms.load(Ordering::Relaxed));
        if ms >= 50 && done > base {
            let tps = (done - base) as f64 / (ms as f64 / 1e3);
            self.prefill_tps.store(bits(tps), Ordering::Relaxed);
            self.last_prefill_tps.store(bits(tps), Ordering::Relaxed);
        }
    }

    pub fn tokens(&self, n: usize) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        if self.phase.load(Ordering::Relaxed) != 2 {
            self.phase.store(2, Ordering::Relaxed);
            self.decode_started_ms.store(now_ms(), Ordering::Relaxed);
        }
        let generated = self.generated.fetch_add(n, Ordering::Relaxed) + n;
        let ms = now_ms().saturating_sub(self.decode_started_ms.load(Ordering::Relaxed));
        if ms >= 50 {
            let tps = generated as f64 / (ms as f64 / 1e3);
            self.decode_tps.store(bits(tps), Ordering::Relaxed);
            self.last_decode_tps.store(bits(tps), Ordering::Relaxed);
        }
    }

    pub fn finish(&self) {
        if self.phase.load(Ordering::Relaxed) == 2 {
            let tps = from_bits(self.decode_tps.load(Ordering::Relaxed));
            if tps > 0.0 {
                self.last_decode_tps.store(bits(tps), Ordering::Relaxed);
            }
        } else {
            let mut tps = from_bits(self.prefill_tps.load(Ordering::Relaxed));
            // A prompt that fits in one chunk has no second progress callback to
            // calculate a rate; settle it here from the new tokens and the same
            // post-reuse clock.
            if tps == 0.0 {
                let base = self.prefill_base.load(Ordering::Relaxed);
                let done = self.prompt_done.load(Ordering::Relaxed);
                let ms = now_ms().saturating_sub(self.started_ms.load(Ordering::Relaxed));
                if done > base && ms >= 50 {
                    tps = (done - base) as f64 / (ms as f64 / 1e3);
                }
            }
            if tps > 0.0 {
                self.last_prefill_tps.store(bits(tps), Ordering::Relaxed);
            }
        }
        self.phase.store(0, Ordering::Relaxed);
        self.active.store(false, Ordering::Relaxed);
    }

    fn json(&self) -> Value {
        let phase = match self.phase.load(Ordering::Relaxed) {
            1 => "prefill",
            2 => "decode",
            _ => "idle",
        };
        json!({
            "active": self.active.load(Ordering::Relaxed),
            "phase": phase,
            "prompt_done": self.prompt_done.load(Ordering::Relaxed),
            "prompt_total": self.prompt_total.load(Ordering::Relaxed),
            "generated": self.generated.load(Ordering::Relaxed),
            "prefill_tps": from_bits(self.prefill_tps.load(Ordering::Relaxed)),
            "decode_tps": from_bits(self.decode_tps.load(Ordering::Relaxed)),
            "last_prefill_tps": from_bits(self.last_prefill_tps.load(Ordering::Relaxed)),
            "last_decode_tps": from_bits(self.last_decode_tps.load(Ordering::Relaxed)),
        })
    }
}

/// Shared state. The engine thread is the only writer of `engine`/`parked`; the monitor task the
/// only writer of `gpu`; the live counters are atomics.
pub struct Admin {
    state: Mutex<AdminState>,
    live: Live,
    free: AtomicBool,
}

#[derive(Default)]
struct AdminState {
    engine: Value,
    parked: Value,
    gpu: Value,
}

impl Admin {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(AdminState {
                engine: json!({"loaded": false}),
                parked: json!([]),
                gpu: json!({}),
            }),
            live: Live::default(),
            free: AtomicBool::new(false),
        })
    }

    pub fn start_live(&self, prompt_total: usize) {
        self.live.start(prompt_total);
    }

    pub fn progress(&self, done: usize, total: usize) {
        self.live.progress(done, total);
    }

    pub fn tokens(&self, n: usize) {
        self.live.tokens(n);
    }

    pub fn finish_live(&self) {
        self.live.finish();
    }

    pub fn set_engine(&self, v: Value) {
        self.state.lock().unwrap().engine = v;
    }

    pub fn set_parked(&self, v: Value) {
        self.state.lock().unwrap().parked = v;
    }

    pub fn set_gpu(&self, v: Value) {
        self.state.lock().unwrap().gpu = v;
    }

    pub fn request_free(&self) {
        self.free.store(true, Ordering::SeqCst);
    }

    pub fn take_free(&self) -> bool {
        self.free.swap(false, Ordering::SeqCst)
    }

    pub fn snapshot(&self) -> Value {
        let s = self.state.lock().unwrap();
        json!({
            "time_ms": now_ms(),
            "engine": s.engine,
            "live": self.live.json(),
            "parked": s.parked,
            "gpu": s.gpu,
            "free_pending": self.free.load(Ordering::Relaxed),
        })
    }

    /// Reads the AMD card's sysfs and system memory once a second.
    pub fn spawn_monitor(self: &Arc<Self>) {
        let admin = self.clone();
        tokio::spawn(async move {
            let mut tick = interval(Duration::from_secs(1));
            tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop {
                tick.tick().await;
                admin.set_gpu(read_gpu());
            }
        });
    }
}

fn read_num(p: &Path) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

fn read_str(p: &Path) -> Option<String> {
    Some(std::fs::read_to_string(p).ok()?.trim().to_string())
}

fn amd_device() -> Option<PathBuf> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut fallback = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        if read_str(&dev.join("vendor")).as_deref() != Some("0x1002") {
            continue;
        }
        if read_str(&dev.join("device")).as_deref() == Some("0x744c") {
            return Some(dev);
        }
        fallback.get_or_insert(dev);
    }
    fallback
}

fn hwmon(dev: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dev.join("hwmon"))
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.join("power1_average").exists())
}

fn marked_clock(p: &Path) -> (Option<String>, Option<u64>) {
    let Ok(s) = std::fs::read_to_string(p) else {
        return (None, None);
    };
    for line in s.lines() {
        if line.contains('*') {
            let hz = line
                .split_whitespace()
                .find_map(|w| w.strip_suffix("Mhz").or_else(|| w.strip_suffix("MHz")))
                .and_then(|v| v.parse::<u64>().ok());
            return (Some(line.trim().to_string()), hz);
        }
    }
    (None, None)
}

fn meminfo() -> (Option<u64>, Option<u64>) {
    let Ok(s) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    let get = |k: &str| {
        s.lines().find(|l| l.starts_with(k)).and_then(|l| {
            l.split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<u64>().ok())
        })
    };
    (get("MemTotal:"), get("MemAvailable:"))
}

fn read_gpu() -> Value {
    let Some(dev) = amd_device() else {
        return json!({"available": false});
    };
    let hm = hwmon(&dev);
    let val = |name: &str| hm.as_ref().and_then(|h| read_num(&h.join(name)));
    let (sclk_state, sclk) = marked_clock(&dev.join("pp_dpm_sclk"));
    let (mclk_state, mclk) = marked_clock(&dev.join("pp_dpm_mclk"));
    let (mem_total, mem_avail) = meminfo();
    json!({
        "available": true,
        "card": read_str(&dev.join("device")).unwrap_or_default(),
        "performance_level": read_str(&dev.join("power_dpm_force_performance_level")),
        "vram_used": read_num(&dev.join("mem_info_vram_used")),
        "vram_total": read_num(&dev.join("mem_info_vram_total")),
        "power_w": val("power1_average").map(|v| v as f64 / 1e6),
        "power_cap_w": val("power1_cap").map(|v| v as f64 / 1e6),
        "temp_edge_c": val("temp1_input").map(|v| v as f64 / 1e3),
        "temp_junction_c": val("temp2_input").map(|v| v as f64 / 1e3),
        "fan_rpm": val("fan1_input"),
        "fan_pwm": val("pwm1"),
        "fan_pwm_max": val("pwm1_max"),
        "sclk_mhz": sclk,
        "sclk_state": sclk_state,
        "mclk_mhz": mclk,
        "mclk_state": mclk_state,
        "system_mem_total_kb": mem_total,
        "system_mem_available_kb": mem_avail,
    })
}

fn mime(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

async fn page(uri: Uri) -> Response {
    let root = PathBuf::from(std::env::var("AMD_ENGINE_UI").unwrap_or_else(|_| "ui/dist".into()));
    let rel = uri
        .path()
        .strip_prefix("/admin")
        .unwrap_or("/")
        .trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    if rel.split('/').any(|c| c == ".." || c.is_empty()) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let direct = root.join(rel);
    let fallback = root.join("index.html");
    let (path, body) = match tokio::fs::read(&direct).await {
        Ok(b) => (direct, b),
        Err(_) => match tokio::fs::read(&fallback).await {
            Ok(b) => (fallback, b),
            Err(_) => {
                return (
                    StatusCode::NOT_FOUND,
                    "management UI not built: run `npm install && npm run build` in ui/",
                )
                    .into_response();
            }
        },
    };
    let name = path.to_string_lossy();
    ([(header::CONTENT_TYPE, mime(&name))], body).into_response()
}

async fn snapshot(State(app): State<Arc<App>>) -> Json<Value> {
    Json(app.admin.snapshot())
}

async fn free(State(app): State<Arc<App>>) -> Json<Value> {
    app.admin.request_free();
    Json(json!({"ok": true, "requested": true}))
}

async fn ws(State(app): State<Arc<App>>, ws: WebSocketUpgrade) -> impl IntoResponse {
    ws.on_upgrade(move |socket| ws_client(socket, app.admin.clone()))
}

async fn ws_client(mut socket: WebSocket, admin: Arc<Admin>) {
    let mut tick = interval(Duration::from_millis(500));
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tick.tick().await;
        let text = admin.snapshot().to_string();
        if socket.send(Message::Text(text.into())).await.is_err() {
            break;
        }
        // The page does not send anything; a closed socket is noticed by the next send.
    }
}

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/admin/ws", get(ws))
        .route("/admin/api/state", get(snapshot))
        .route("/admin/api/free", post(free))
        .route("/admin", get(page))
        .route("/admin/", get(page))
        .route("/admin/{*path}", get(page))
}

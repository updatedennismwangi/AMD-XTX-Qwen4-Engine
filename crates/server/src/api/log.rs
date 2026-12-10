//! Opt-in request/response logging for reproducing client failures.
//!
//! `AMD_ENGINE_API_LOG=/path/to/file` appends one JSON line per request and one per completed or
//! failed answer. Nothing is logged without the variable. This is diagnostic only: the request body
//! can contain full conversations and the response can contain tool calls.

use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct ApiLog {
    file: Mutex<File>,
}

impl ApiLog {
    /// `None` when the variable is unset; `Some(Err(..))` is reported by the caller.
    pub fn from_env() -> Result<Option<Arc<ApiLog>>, String> {
        let Some(path) = std::env::var_os("AMD_ENGINE_API_LOG") else {
            return Ok(None);
        };
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(Path::new(&path))
            .map_err(|e| format!("cannot open {}: {e}", Path::new(&path).display()))?;
        Ok(Some(Arc::new(ApiLog {
            file: Mutex::new(file),
        })))
    }

    pub fn line(&self, value: &Value) {
        if let Ok(mut f) = self.file.lock() {
            let _ = serde_json::to_writer(&mut *f, value);
            let _ = f.write_all(b"\n");
            let _ = f.flush();
        }
    }

    pub fn request(&self, body: &[u8]) {
        self.line(&json!({
            "ts": now(),
            "event": "request",
            "body": String::from_utf8_lossy(body),
        }));
    }

    pub fn done(
        &self,
        error: Option<&str>,
        reasoning: &str,
        content: &str,
        tool_calls: &Value,
        finish: Option<&str>,
    ) {
        self.line(&json!({
            "ts": now(),
            "event": "response",
            "error": error,
            "finish_reason": finish,
            "reasoning": reasoning,
            "content": content,
            "tool_calls": tool_calls,
        }));
    }
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

//! The chat completions endpoint.

use super::*;

enum Msg {
    Delta(Delta),
    Done {
        stats: GenStats,
        stopped: bool,
        /// The answer has tool calls.
        calls: bool,
    },
    Failed(Failure),
}

/// The worker-side end of one chat request.
struct ChatSink {
    app: Arc<App>,
    text: TextStream,
    tx: UnboundedSender<Msg>,
    /// Diagnostic response accumulation (`AMD_ENGINE_API_LOG`).
    log_reasoning: String,
    log_content: String,
    log_calls: Vec<Value>,
}

impl ChatSink {
    fn log_delta(&mut self, d: &Delta) {
        self.log_reasoning.push_str(&d.reasoning);
        self.log_content.push_str(&d.content);
        for c in &d.tool_calls {
            self.log_calls
                .push(json!({"name": c.name, "arguments": c.arguments}));
        }
        for c in &d.call_parts {
            self.log_calls.push(match c {
                crate::text::CallPart::Start(name) => json!({"name": name, "arguments": ""}),
                crate::text::CallPart::Args(args) => json!({"arguments": args}),
            });
        }
    }
}

impl Sink for ChatSink {
    fn tokens(&mut self, toks: &[u32]) -> bool {
        let d = self.text.push(&self.app.bytes(toks));
        self.log_delta(&d);
        if !d.is_empty() && self.tx.send(Msg::Delta(d)).is_err() {
            return false;
        }
        !self.text.stopped() && !self.tx.is_closed()
    }

    fn finish(mut self: Box<Self>, result: Result<GenStats, Failure>) {
        let m = &self.app.metrics;
        m.pending.fetch_sub(1, Ordering::Relaxed);
        match result {
            Ok(stats) => {
                m.prompt_tokens
                    .fetch_add(stats.prompt_n as u64, Ordering::Relaxed);
                m.cached_tokens
                    .fetch_add(stats.cache_n as u64, Ordering::Relaxed);
                m.predicted_tokens
                    .fetch_add(stats.predicted_n as u64, Ordering::Relaxed);
                m.prompt_us
                    .fetch_add((stats.prompt_s * 1e6) as u64, Ordering::Relaxed);
                m.predicted_us
                    .fetch_add((stats.predicted_s * 1e6) as u64, Ordering::Relaxed);
                m.drafted.fetch_add(stats.draft_n as u64, Ordering::Relaxed);
                m.accepted
                    .fetch_add(stats.draft_n_accepted as u64, Ordering::Relaxed);
                let d = self.text.finish();
                self.log_delta(&d);
                if !d.is_empty() {
                    let _ = self.tx.send(Msg::Delta(d));
                }
                let calls = self.text.tool_calls() > 0;
                let stopped = self.text.stopped();
                if let Some(log) = &self.app.api_log {
                    log.done(
                        None,
                        &self.log_reasoning,
                        &self.log_content,
                        &Value::Array(self.log_calls),
                        Some(&finish_reason(&stats, stopped, calls)),
                    );
                }
                let _ = self.tx.send(Msg::Done {
                    stats,
                    stopped,
                    calls,
                });
            }
            Err(f) => {
                m.failures.fetch_add(1, Ordering::Relaxed);
                if let Some(log) = &self.app.api_log {
                    log.done(
                        Some(&format!("{f:?}")),
                        &self.log_reasoning,
                        &self.log_content,
                        &Value::Array(self.log_calls),
                        None,
                    );
                }
                let _ = self.tx.send(Msg::Failed(f));
            }
        }
    }
}

/// Tells the worker that nobody reads the answer any more (the connection is gone).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub(super) async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Response {
    if let Some(log) = &app.api_log {
        log.request(&body);
    }
    match chat_inner(app.clone(), body).await {
        Ok(r) => r,
        Err(e) => {
            if let Some(log) = &app.api_log {
                log.line(&json!({
                    "ts": now(),
                    "event": "error",
                    "status": e.status.as_u16(),
                    "error": e.body(),
                }));
            }
            e.into_response()
        }
    }
}

async fn chat_inner(app: Arc<App>, body: Bytes) -> Result<Response, ApiError> {
    let req = parse(&body)?;
    // rendering and tokenizing a long conversation takes tens of milliseconds
    let (req, prep) = {
        let app = app.clone();
        tokio::task::spawn_blocking(move || {
            let p = prepare(&app, &req);
            (req, p)
        })
        .await
        .map_err(|e| ApiError::from(Failure::Internal(e.to_string())))?
    };
    let cache_prompt = match req.get("cache_prompt") {
        Some(Value::Bool(v)) => *v,
        None | Some(Value::Null) => true,
        _ => return Err(ApiError::bad("\"cache_prompt\" must be a boolean")),
    };
    let prep = prep?;
    let par = chat_params(&app, &req, &prep)?;
    let Prepared {
        ids,
        images,
        thinking,
        continues,
        tools,
        call_seed,
        ..
    } = prep;
    // a streaming answer shows a tool call while it is written (a long `write_file`)
    let mut text = TextStream::new(thinking, par.stops, tools).incremental(par.stream);
    if continues {
        text = text.continued();
    }
    if let Some(seed) = &call_seed {
        text = text.in_call(seed);
    }

    let (tx, mut rx) = unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(cancel.clone());
    app.metrics.requests.fetch_add(1, Ordering::Relaxed);
    app.metrics.pending.fetch_add(1, Ordering::Relaxed);
    let job = Job {
        req: GenRequest {
            cache_prompt,
            prompt: ids,
            images,
            max_tokens: par.max_tokens,
            sampling: par.sampling,
            seed: par.seed,
        },
        sink: Box::new(ChatSink {
            app: app.clone(),
            text,
            tx,
            log_reasoning: String::new(),
            log_content: String::new(),
            log_calls: Vec::new(),
        }),
        cancel,
    };
    if app.jobs.send(job).is_err() {
        app.metrics.pending.fetch_sub(1, Ordering::Relaxed);
        return Err(Failure::Unavailable("the engine thread is gone".into()).into());
    }
    let gone = || ApiError::from(Failure::Internal("the engine thread is gone".into()));
    let id = format!(
        "chatcmpl-{:x}{:04x}",
        now(),
        app.next_id.fetch_add(1, Ordering::Relaxed) & 0xffff
    );
    let created = now();

    // Failures before the first token (load refused, GPU error) get a proper status code — for a
    // streaming request only if they come at once: a client must not wait for the headers while the
    // request sits in the queue or its prompt is decoded.
    let first = if par.stream {
        match tokio::time::timeout(app.stream_wait, rx.recv()).await {
            Ok(m) => Some(m.ok_or_else(gone)?),
            Err(_) => None,
        }
    } else {
        Some(rx.recv().await.ok_or_else(gone)?)
    };
    let first = match first {
        Some(Msg::Failed(f)) => return Err(f.into()),
        m => m,
    };

    if !par.stream {
        let first = first.unwrap();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls_out = Vec::new();
        let mut msg = first;
        let (stats, stopped, calls) = loop {
            match msg {
                Msg::Delta(d) => {
                    reasoning += &d.reasoning;
                    content += &d.content;
                    calls_out.extend(d.tool_calls);
                }
                Msg::Done {
                    stats,
                    stopped,
                    calls,
                } => break (stats, stopped, calls),
                Msg::Failed(f) => return Err(f.into()),
            }
            msg = rx.recv().await.ok_or_else(gone)?;
        };
        drop(guard);
        let mut message = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            message["reasoning_content"] = Value::String(reasoning);
        }
        if !calls_out.is_empty() {
            if message["content"] == "" {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = tool_calls_json(&id, &calls_out);
        }
        return Ok(Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(&stats, stopped, calls)}],
            "usage": usage(&stats),
            "timings": timings(&stats),
        }))
        .into_response());
    }

    struct St {
        rx: UnboundedReceiver<Msg>,
        first: Option<Msg>,
        started: bool,
        done: bool,
        include_usage: bool,
        n_calls: usize,
        /// The starts of reasoning and content, merged up to [`MERGE`] characters (see the module
        /// docs); `None` once the part is flowing.
        head: [Option<String>; 2],
        id: String,
        created: u64,
        _guard: CancelOnDrop,
    }
    impl St {
        fn chunk(&self, choices: Value) -> Value {
            json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": MODEL_ID,
                "choices": choices,
            })
        }
        fn delta(&self, delta: Value) -> Value {
            self.chunk(json!([{"index": 0, "delta": delta, "finish_reason": null}]))
        }
        /// Text of part `i` (0 reasoning, 1 content); `flush`: give out a merged start now.
        fn text(&mut self, i: usize, s: &str, flush: bool, out: &mut Vec<String>) {
            let key = ["reasoning_content", "content"][i];
            let s = match self.head[i].take() {
                Some(mut h) => {
                    h.push_str(s);
                    if !flush && h.len() < MERGE {
                        self.head[i] = Some(h);
                        return;
                    }
                    h
                }
                None => s.to_string(),
            };
            if !s.is_empty() {
                out.push(self.delta(json!({key: s})).to_string());
            }
        }
    }
    const MERGE: usize = 64;
    let st = St {
        rx,
        first,
        started: false,
        done: false,
        include_usage: par.include_usage,
        n_calls: 0,
        head: [Some(String::new()), Some(String::new())],
        id,
        created,
        _guard: guard,
    };
    let events = stream::unfold(st, |mut st| async move {
        if st.done {
            return None;
        }
        let msg = match st.first.take() {
            Some(m) => Some(m),
            None => st.rx.recv().await,
        };
        let mut out: Vec<String> = Vec::new();
        if !st.started {
            st.started = true;
            out.push(
                st.delta(json!({"role": "assistant", "content": null}))
                    .to_string(),
            );
        }
        match msg {
            Some(Msg::Delta(d)) => {
                // a later part ends the ones before it
                let content = !d.content.is_empty();
                let calls = !d.call_parts.is_empty();
                st.text(0, &d.reasoning, content || calls, &mut out);
                st.text(1, &d.content, calls, &mut out);
                if calls {
                    let calls = call_parts_json(&st.id, &mut st.n_calls, d.call_parts);
                    out.push(st.delta(json!({"tool_calls": calls})).to_string());
                }
            }
            Some(Msg::Done {
                stats,
                stopped,
                calls,
            }) => {
                st.text(0, "", true, &mut out);
                st.text(1, "", true, &mut out);
                let mut last = st.chunk(json!([{
                    "index": 0, "delta": {}, "finish_reason": finish_reason(&stats, stopped, calls)
                }]));
                last["timings"] = timings(&stats);
                out.push(last.to_string());
                if st.include_usage {
                    let mut u = st.chunk(json!([]));
                    u["usage"] = usage(&stats);
                    out.push(u.to_string());
                }
                out.push("[DONE]".into());
                st.done = true;
            }
            Some(Msg::Failed(f)) => {
                out.push(ApiError::from(f).body().to_string());
                st.done = true;
            }
            None => {
                out.push(
                    ApiError::from(Failure::Internal("the engine thread is gone".into()))
                        .body()
                        .to_string(),
                );
                st.done = true;
            }
        }
        Some((out, st))
    })
    .flat_map(|v| {
        stream::iter(
            v.into_iter()
                .map(|s| Ok::<_, Infallible>(Event::default().data(s))),
        )
    });
    let alive = KeepAlive::new().interval(Duration::from_secs(10));
    Ok(Sse::new(events).keep_alive(alive).into_response())
}

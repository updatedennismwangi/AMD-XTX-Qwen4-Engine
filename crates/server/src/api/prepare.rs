//! From the request JSON to the prompt and the sampling parameters.

use super::*;

/// A chat request as the engine gets it.
pub struct Prepared {
    pub prompt: String,
    pub ids: Vec<u32>,
    /// The prompt ends inside the reasoning.
    pub thinking: bool,
    /// Thinking is on for this request (picks the sampling defaults).
    pub think_mode: bool,
    /// The prompt ends in text of the final assistant message, which the answer continues.
    pub continues: bool,
    /// The request's tools (`None`: tool calls are not parsed).
    pub tools: Option<ToolTypes>,
    /// A forced tool call: the prompt ends in `<tool_call>` + this text.
    pub call_seed: Option<String>,
    /// The request's images; their cells are in `ids`.
    pub images: Vec<ImageInput>,
}

/// Renders the chat template for `req` (`messages`, `tools`, `reasoning_effort`) and tokenizes it.
pub fn prepare(app: &App, req: &Value) -> Result<Prepared, ApiError> {
    prepare_with(app, req, |prompt| {
        match (&app.prompt_tokens, req.get("cache_prompt")) {
            (Some(cache), None | Some(Value::Bool(true) | Value::Null)) => {
                cache.encode(&app.tok, prompt)
            }
            _ => app.tok.encode(prompt, true),
        }
    })
}

pub(super) fn render_prompt(app: &App, req: &Value) -> Result<String, ApiError> {
    Ok(prepare_with(app, req, |_| Vec::new())?.prompt)
}

fn prepare_with(
    app: &App,
    req: &Value,
    encode: impl FnOnce(&str) -> Vec<u32>,
) -> Result<Prepared, ApiError> {
    let msgs = req
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| ApiError::bad("\"messages\" must be a non-empty array"))?;
    for m in msgs {
        // as llama-server (`tools/server/server-common.cpp`): the keys must be there, `null` will do
        let has = |k: &str| m.get(k).is_some();
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            if !has("content") {
                return Err(ApiError::bad(
                    "All non-assistant messages must contain 'content'",
                ));
            }
        } else if !has("content") && !has("tool_calls") {
            return Err(ApiError::bad(
                "Assistant message must contain either 'content' or 'tool_calls'!",
            ));
        }
    }
    let images = images::collect(app.vision.as_ref(), msgs)?;
    // `chat_template_kwargs.enable_thinking: false` (llama-server's switch; Qwen Code sends it with
    // its side queries) wins over an effort that a client's configuration adds to every request.
    let off = req
        .pointer("/chat_template_kwargs/enable_thinking")
        .and_then(Value::as_bool)
        == Some(false);
    let effort = match req.get("reasoning_effort") {
        _ if off => Some(Effort::Off),
        Some(Value::String(s)) => Some(Effort::parse(s).map_err(ApiError::bad)?),
        // the nested form; the template has no "medium"
        Some(Value::Null) | None => {
            match req.pointer("/reasoning/effort").and_then(Value::as_str) {
                Some("medium") => Some(Effort::High),
                Some(s) => Some(Effort::parse(s).map_err(ApiError::bad)?),
                None => None,
            }
        }
        Some(_) => return Err(ApiError::bad("\"reasoning_effort\" must be a string")),
    };
    let choice = req.get("tool_choice");
    let tools = match choice.and_then(Value::as_str) {
        Some("none") => None,
        _ => req
            .get("tools")
            .map(template::normalize_tools)
            .filter(|t| !t.is_null()),
    };
    let cont = continuation(req, msgs)?;
    let continuing = cont.is_some();
    // `<|image_pad|>` typed as text is rendered under a stand-in (`images::Shield`)
    let shield = images::Shield::of(msgs, tools.as_ref());
    let shielded: Option<(Vec<Value>, Option<Value>)> = shield.as_ref().map(|sh| {
        (
            msgs.iter().map(|m| sh.value(m)).collect(),
            tools.as_ref().map(|t| sh.value(t)),
        )
    });
    let (msgs, render_tools) = match &shielded {
        Some((m, t)) => (&m[..], t.as_ref()),
        None => (&msgs[..], tools.as_ref()),
    };
    let cont = cont.map(|(part, reasoning, content)| match &shield {
        Some(sh) => (part, sh.text(&reasoning), sh.text(&content)),
        None => (part, reasoning, content),
    });
    let render = |msgs: &[Value]| {
        app.tpl
            .render(
                &template::normalize_messages(&Value::Array(msgs.to_vec())),
                render_tools,
                effort,
                true,
            )
            .map_err(|e| ApiError::bad(format!("chat template: {e}")))
    };
    let (mut prompt, thinking, think_mode, continues) = match cont {
        None => {
            let p = render(msgs)?;
            let t = p.trim_end().ends_with("<think>");
            (p, t, t, false)
        }
        // As llama-server (`common/parsers/qwen3-coder.cpp`): the messages before the last one, then
        // the assistant turn up to where it stops. The template always opens the turn with `<think>`
        // (thinking off: `<think></think>`), so the same text serves every effort; reasoning and
        // content go in as they are.
        Some((part, reasoning, content)) => {
            let mut p = render(&msgs[..msgs.len() - 1])?;
            let on = !p.ends_with("<think></think>");
            // `true`: the content, unless there is reasoning only; an empty message is the turn's
            // ordinary start
            let part = part.unwrap_or(if !content.is_empty() || (reasoning.is_empty() && !on) {
                Part::Content
            } else {
                Part::Reasoning
            });
            p.truncate(p.rfind("<think>").unwrap_or(p.len()));
            p.push_str("<think>");
            p.push_str(&reasoning);
            let open = match part {
                Part::Reasoning => !reasoning.is_empty(),
                Part::Content => {
                    p.push_str("</think>");
                    p.push_str(&content);
                    !content.is_empty()
                }
            };
            (p, part == Part::Reasoning, on, open)
        }
    };
    // A forced call (`tool_choice` "required" or a named function): the answer is started for the
    // model, with the function name where it is known. Only without thinking — the reasoning comes
    // first otherwise, and the call is then up to the model.
    let forced = match choice {
        Some(Value::String(s)) if s == "required" => Some(None),
        Some(Value::Object(_)) => choice
            .and_then(|c| c.pointer("/function/name"))
            .and_then(Value::as_str)
            .map(Some),
        _ => None,
    };
    let mut call_seed = None;
    if let (Some(name), Some(tools), false, false) = (forced, tools.as_ref(), thinking, continuing)
    {
        let names: Vec<&str> = tools
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
            .collect();
        let name = match name {
            Some(n) if !names.contains(&n) => {
                return Err(ApiError::bad(format!(
                    "\"tool_choice\" names \"{n}\", which is not in \"tools\""
                )));
            }
            Some(n) => Some(n),
            None if names.len() == 1 => Some(names[0]),
            None => None,
        };
        let seed = match name {
            Some(n) => format!("\n<function={n}>\n"),
            None => "\n<function=".to_string(),
        };
        prompt.push_str("<tool_call>");
        prompt.push_str(&seed);
        call_seed = Some(seed);
    }
    let pads = images::Shield::lift(shield.as_ref(), &mut prompt);
    let ids = encode(&prompt);
    // (`/apply-template` renders only: no ids, no cells)
    let (ids, images) = if ids.is_empty() {
        (ids, Vec::new())
    } else {
        images::expand(ids, images, &pads)?
    };
    Ok(Prepared {
        prompt,
        ids,
        images,
        thinking,
        think_mode,
        continues,
        tools: tools.as_ref().and_then(ToolTypes::from_tools),
        call_seed,
    })
}

/// The part of the final assistant message that the answer continues.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    Reasoning,
    Content,
}

/// `continue_final_message` as llama-server reads it: `true`, "content" or "reasoning_content" —
/// and, without the field, any conversation that ends in an assistant message. Gives the part asked
/// for (`None`: the caller's choice) and the message's reasoning and content; `None` for an
/// ordinary request.
fn continuation(
    req: &Value,
    msgs: &[Value],
) -> Result<Option<(Option<Part>, String, String)>, ApiError> {
    let last = msgs.last().unwrap();
    let role = |m: &Value| m.get("role").and_then(Value::as_str).map(str::to_string);
    let assistant = role(last).as_deref() == Some("assistant");
    let want = match req.get("continue_final_message") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => None,
        Some(Value::Bool(true)) => Some(None),
        Some(Value::String(s)) if s == "content" => Some(Some(Part::Content)),
        Some(Value::String(s)) if s == "reasoning_content" => Some(Some(Part::Reasoning)),
        Some(_) => {
            return Err(ApiError::bad(
                "\"continue_final_message\" must be a boolean, \"content\" or \"reasoning_content\"",
            ));
        }
    };
    let want = match want {
        Some(w) => {
            if req.get("add_generation_prompt").and_then(Value::as_bool) != Some(false) {
                return Err(ApiError::bad(
                    "cannot set both \"add_generation_prompt\" and \"continue_final_message\" to true",
                ));
            }
            if !assistant {
                return Err(ApiError::bad(
                    "\"continue_final_message\" needs an assistant message at the end of \"messages\"",
                ));
            }
            w
        }
        None if assistant => {
            if msgs.len() >= 2 && role(&msgs[msgs.len() - 2]).as_deref() == Some("assistant") {
                return Err(ApiError::bad(
                    "cannot have 2 or more assistant messages at the end of the list",
                ));
            }
            None
        }
        None => return Ok(None),
    };
    if last
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|c| !c.is_empty())
    {
        return Err(ApiError::bad(
            "cannot continue an assistant message that contains tool calls",
        ));
    }
    let text = |v: Option<&Value>| match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => String::new(),
    };
    let reasoning = text(last.get("reasoning_content").or(last.get("reasoning")));
    Ok(Some((want, reasoning, text(last.get("content")))))
}

fn num(req: &Value, key: &str) -> Result<Option<f64>, ApiError> {
    match req.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| ApiError::bad(format!("\"{key}\" must be a number"))),
    }
}

/// Everything of a chat request besides the prompt.
pub(super) struct ChatParams {
    pub(super) max_tokens: usize,
    pub(super) sampling: Sampling,
    pub(super) seed: Option<u32>,
    pub(super) stops: Vec<String>,
    pub(super) stream: bool,
    pub(super) include_usage: bool,
}

pub(super) fn chat_params(app: &App, req: &Value, p: &Prepared) -> Result<ChatParams, ApiError> {
    if num(req, "n")?.is_some_and(|n| n != 1.0) {
        return Err(ApiError::bad("only \"n\": 1 is supported"));
    }
    let np = p.ids.len();
    if np >= app.ctx {
        return Err(ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "exceed_context_size_error",
            msg: format!(
                "the request ({np} tokens) exceeds the available context size ({} tokens)",
                app.ctx
            ),
        });
    }
    let room = app.ctx - np;
    let mut max_tokens = room;
    for key in ["max_completion_tokens", "max_tokens", "n_predict"] {
        if let Some(n) = num(req, key)? {
            if n == 0.0 {
                return Err(ApiError::bad(format!("\"{key}\" must be at least 1")));
            }
            if n > 0.0 {
                max_tokens = room.min(n as usize);
            }
            break;
        }
    }
    // The model card's defaults (thinking / non-thinking). Its presence penalty of 1.5 without
    // thinking is meant for prose: a forced tool call is all structure (every quote and brace it has
    // written would be penalised), so that one keeps 0 unless the request asks.
    let d = match (p.think_mode, &p.call_seed) {
        (true, _) => Sampling::THINKING,
        (false, None) => Sampling::PLAIN,
        (false, Some(_)) => Sampling {
            present: 0.0,
            ..Sampling::PLAIN
        },
    };
    let get = |key: &str, d: f32| Ok::<f32, ApiError>(num(req, key)?.map_or(d, |v| v as f32));
    let sampling = Sampling {
        temp: get("temperature", d.temp)?,
        top_p: get("top_p", d.top_p)?,
        top_k: num(req, "top_k")?.map_or(d.top_k, |v| v as i32),
        min_p: get("min_p", d.min_p)?,
        repeat: get("repeat_penalty", d.repeat)?,
        freq: get("frequency_penalty", d.freq)?,
        present: get("presence_penalty", d.present)?,
        // llama-server's field: 0 = off, -1 = the whole context; the GPU sampler sees 64 tokens
        last_n: match num(req, "repeat_last_n")? {
            Some(n) if (0.0..64.0).contains(&n) => n as u32,
            _ => d.last_n,
        },
    };
    // Reproducible by default: a request without `seed` uses 0. A negative seed asks for a
    // different random stream per request (llama.cpp's convention); a non-negative one is used as is.
    let seed = match num(req, "seed")? {
        Some(s) if s >= 0.0 => Some(s as u64 as u32),
        Some(_) => None,
        None => Some(0),
    };
    let stops = match req.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| s.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| ApiError::bad("\"stop\" must be a string or an array of strings"))?,
        Some(_) => {
            return Err(ApiError::bad(
                "\"stop\" must be a string or an array of strings",
            ));
        }
    };
    Ok(ChatParams {
        max_tokens,
        sampling,
        seed,
        stops,
        stream: req.get("stream").and_then(Value::as_bool) == Some(true),
        include_usage: req
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            == Some(true),
    })
}

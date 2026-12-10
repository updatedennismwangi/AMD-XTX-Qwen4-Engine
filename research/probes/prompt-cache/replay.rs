//! CPU-only replay of production API request preparation with optional per-request span reuse.
use serde_json::{Value, json};
use server::api::{App, prepare};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, atomic::AtomicBool, mpsc};
use std::time::Instant;

fn captured(root: &Path, name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap()
}

fn deep(root: &Path, name: &str) -> (Value, Value) {
    let text = std::fs::read_to_string(root.join(format!("{name}.txt"))).unwrap();
    let mut follow = json!({"messages":[{"role":"user","content":text}]});
    let cold = follow.clone();
    follow["messages"].as_array_mut().unwrap().extend([
        json!({"role":"assistant","content":"I have read the source."}),
        json!({"role":"user","content":"List the cache allocation steps."}),
    ]);
    (cold, follow)
}

// Reuse the recorded file paths, arguments and returned bytes. The opening and ordering
// (one read per round-trip) are a controlled workload, independent of G2's clearing policy.
fn read_conversation(root: &Path) -> Vec<(String, bool, Value)> {
    let trace = std::fs::read_to_string(root.join("../results/G2-20261208/qwen.jsonl")).unwrap();
    let mut calls = HashMap::new();
    let mut cases = Vec::new();
    let mut req = json!({"messages":[{"role":"user","content":"Read the source files and explain the architecture."}]});
    for line in trace.lines() {
        let event: Value = serde_json::from_str(line).unwrap();
        let Some(blocks) = event["message"]["content"].as_array() else {
            continue;
        };
        for b in blocks {
            if b["type"] == "tool_use" && b["name"] == "read_file" {
                calls.insert(b["id"].as_str().unwrap().to_owned(), b["input"].clone());
            } else if b["type"] == "tool_result" && b["is_error"] == false {
                let id = b["tool_use_id"].as_str().unwrap();
                let Some(args) = calls.remove(id) else {
                    continue;
                };
                let messages = req["messages"].as_array_mut().unwrap();
                messages.push(json!({"role":"assistant","content":null,"tool_calls":[
                    {"type":"function","id":id,"function":{"name":"read_file","arguments":args.to_string()}}
                ]}));
                messages.push(json!({"role":"tool","tool_call_id":id,"content":b["content"]}));
                cases.push((
                    format!("read-{:03}", cases.len() + 1),
                    cases.is_empty(),
                    req.clone(),
                ));
                if cases.len() == 64 {
                    return cases;
                }
            }
        }
    }
    panic!("expected 64 successful file reads");
}

fn main() {
    let root_arg = std::env::args().nth(1).expect("workload directory");
    let root = Path::new(&root_arg);
    let model = std::env::var("AMD_ENGINE_MODEL").unwrap_or_else(|_| {
        format!(
            "{}/fast-models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            std::env::var("HOME").unwrap()
        )
    });
    let weights = model::Weights::open(&model).unwrap();
    let app = || {
        let (tx, _rx) = mpsc::channel();
        App::new(&weights.model, 262144, tx, Arc::new(AtomicBool::new(false))).unwrap()
    };
    let (cold128, follow128) = deep(root, "long128k");
    let (cold250, follow250) = deep(root, "long250k");
    let mut cases: Vec<_> = [
        ("captured-toolcall", true, captured(root, "qwen-toolcall")),
        ("captured-patch", false, captured(root, "qwen-patch")),
        ("captured-memory", false, captured(root, "qwen-memory")),
        ("128k-cold", true, cold128),
        ("128k-follow", false, follow128),
        ("250k-cold", true, cold250),
        ("250k-follow", false, follow250),
    ]
    .into_iter()
    .map(|(name, reset, req)| (name.to_owned(), reset, req))
    .collect();
    cases.extend(read_conversation(root));
    let uncached: Vec<_> = cases
        .iter_mut()
        .map(|(_, _, req)| {
            req["reasoning_effort"] = json!("high");
            req["cache_prompt"] = json!(true);
            let mut baseline = req.clone();
            baseline["cache_prompt"] = json!(false);
            baseline
        })
        .collect();
    for pass in 0..6 {
        let mut server = None;
        for ((name, reset, cached), stock) in cases.iter().zip(&uncached) {
            if *reset {
                server = Some(app());
            }
            let server = server.as_ref().unwrap();
            let arms = if pass % 2 == 0 {
                [(false, stock), (true, cached)]
            } else {
                [(true, cached), (false, stock)]
            };
            let measured = arms.map(|(reuse, req)| {
                let t = Instant::now();
                let p = prepare(server, req).unwrap();
                let us = t.elapsed().as_micros();
                println!(
                    "{pass}\t{name}\t{}\t{}\t{us}",
                    if reuse { "reuse" } else { "stock" },
                    p.ids.len()
                );
                p
            });
            assert_eq!(measured[0].prompt, measured[1].prompt, "render: {name}");
            assert!(measured[0].ids == measured[1].ids, "token IDs: {name}");
        }
    }
}

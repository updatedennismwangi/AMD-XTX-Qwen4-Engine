//! amd-engine developer CLI.
//!   amd-engine info                      model config summary
//!   amd-engine tokenize [--special] TEXT token ids of TEXT (or stdin if TEXT is "-")
//!   amd-engine render < request.json     OpenAI chat request → rendered prompt + token ids
use std::io::Read;

const DEFAULT_MODEL: &str = "fast-models/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_path = std::env::var("AMD_ENGINE_MODEL")
        .unwrap_or_else(|_| format!("{}/{DEFAULT_MODEL}", std::env::var("HOME").unwrap()));
    let w = model::Weights::open(&model_path).unwrap_or_else(|e| {
        eprintln!("cannot open model {model_path}: {e}");
        std::process::exit(1)
    });
    match args.first().map(String::as_str) {
        Some("info") => {
            let c = &w.cfg;
            println!("model    {model_path}");
            println!(
                "layers   {} trunk ({} GDN, {} attention) + MTP",
                c.n_layer,
                c.recurrent.iter().filter(|&&r| r).count(),
                c.recurrent.iter().filter(|&&r| !r).count()
            );
            println!(
                "embd     {}  heads {}/{} x {}  experts {} top-{} ff {}",
                c.n_embd,
                c.n_head,
                c.n_head_kv,
                c.head_dim,
                c.n_expert,
                c.n_expert_used,
                c.expert_ff
            );
            println!("tensors  {}  vocab {}", w.model.tensors().len(), c.vocab);
        }
        Some("tokenize") => {
            let special = args.iter().any(|a| a == "--special");
            let text = args
                .iter()
                .skip(1)
                .find(|a| *a != "--special")
                .cloned()
                .unwrap_or_else(|| "-".into());
            let text = if text == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).unwrap();
                s
            } else {
                text
            };
            let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
            println!("{:?}", tok.encode(&text, special));
        }
        Some("render") => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).unwrap();
            let req: serde_json::Value = serde_json::from_str(&s).expect("request JSON");
            let effort = req
                .get("reasoning_effort")
                .and_then(|e| e.as_str())
                .map(|e| {
                    template::Effort::parse(e).unwrap_or_else(|m| {
                        eprintln!("{m}");
                        std::process::exit(2)
                    })
                });
            let t = template::ChatTemplate::from_gguf(&w.model).unwrap();
            let tools = req.get("tools").map(template::normalize_tools);
            let prompt = t
                .render(
                    &template::normalize_messages(&req["messages"]),
                    tools.as_ref(),
                    effort,
                    true,
                )
                .unwrap_or_else(|e| {
                    eprintln!("template error: {e}");
                    std::process::exit(2)
                });
            let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
            let ids = tok.encode(&prompt, true);
            println!("{prompt}\n---\n{} tokens: {ids:?}", ids.len());
        }
        _ => {
            eprintln!("usage: amd-engine info | tokenize [--special] TEXT | render < request.json")
        }
    }
}

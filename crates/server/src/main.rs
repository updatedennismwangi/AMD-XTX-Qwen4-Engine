//! amd-engine-server: the engine behind an OpenAI-compatible endpoint.
//!
//!   amd-engine-server [--host 0.0.0.0] [--port 8080] [--ctx 524288 (65536 | 131072 | 262144 | 393216 | 524288)] [--spec 3]
//!       [--margins 0.5,1[,m3] | --no-margins] [--shortlist 40960] [--idle-unload SECONDS]
//!       [--round-log FILE] [--suffix auto|K | --no-suffix] [--prefill f16|dense|split]
//!       [--mmproj FILE [--image-min-tokens 1024] [--image-max-tokens 1024] [--vision-reserve 256]]
//!
//! `--margins` takes three numbers with `--spec 3` (TODO S2). `--suffix K` (TODO C3): a round whose last
//! K ≥ 3 tokens occurred earlier in the sequence verifies the tokens that followed instead of MTP drafts;
//! `--suffix auto` (TODO C4, the default) by region: never in thinking, from 8 matched tokens in answer
//! text, from 6 inside a tool call; `--no-suffix` = MTP drafts only.
//!
//! `--prefill` (TODO F7): the number format of the prompt pass. `f16` (the default since 2026-12-09) = one
//! product on f16 operands per multiply; `split` = operands in two f16 parts (the default before, about
//! 1.4× slower on a cold prompt); `dense` = single f16 for the dense products only. `PF_F16` in the
//! environment overrides it.
//!
//! `--round-log FILE` (TODO B6): append one JSON line per generation round (draft source, drafts made /
//! verified / accepted, their margins, certain rejection by the draft shortlist, draft / verify / round
//! ms) to FILE.
//!
//! `--mmproj FILE` (TODO V): image input. `image_url` parts (data: URIs, base64) are encoded by the vision
//! tower of FILE into 8 … 4096 embeddings each (`--image-min-tokens` / `--image-max-tokens`, both 1024 by
//! default as on the llama.cpp route). Without it nothing of vision is built and an image part is refused.
//! `--vision-reserve MIB` (TODO V11): the tower's weights (849 MiB) go on the card as far as the device
//! heap, after the model is loaded, has more than MIB free (at least 256); the rest is copied from host
//! memory for every image that is encoded. A value above the free heap keeps all of them in host memory.
//!
//! The model (`AMD_ENGINE_MODEL`, default the Ora 3.5bpw GGUF in `~/fast-models`) is opened at start for the
//! tokenizer and the chat template. The engine worker preloads the model, vision tower, K/V cache,
//! prefill scratch and pinned PLE table at startup, before it takes its first request.

use server::api::{App, router};
use server::engine_worker::{self, Options};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

const DEFAULT_MODEL: &str = "fast-models/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf";

fn die(msg: String) -> ! {
    eprintln!("amd-engine-server: {msg}");
    std::process::exit(2)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str| {
        a.iter().position(|x| x == k).map(|i| {
            a.get(i + 1)
                .cloned()
                .unwrap_or_else(|| die(format!("{k} needs a value")))
        })
    };
    let parsed = |k: &str, d: &str| arg(k).unwrap_or_else(|| d.to_string());
    let mut opt = Options::serving();
    opt.ctx = match parsed("--ctx", "524288").as_str() {
        "65536" => 65536,
        "131072" => 131072,
        // all contexts keep their K/V on the card by default; KV_HOT=auto brings back the tiered
        // ring (history in host memory); KV_HOT=N caps the ring at N cells
        "262144" => 262144,
        "393216" => 393216,
        "524288" => 524288,
        o => die(format!("--ctx {o}: 65536, 131072, 262144, 393216 or 524288 (default 524288)")),
    };
    let n: usize = match parsed("--spec", "3").parse() {
        Ok(d) if d <= 3 => d,
        _ => die("--spec: 0 to 3".into()),
    };
    // margins: three gate depth 3 (default 0.5 / 1 / 2.5 on Ora), two gate depth 2; a count that
    // does not match the depth is ignored
    let mut margins = match n {
        2 => Some(vec![0.5, 1.0]),
        3 => opt.depth.margins(),
        _ => None,
    };
    if a.iter().any(|x| x == "--no-margins") {
        margins = None;
    } else if let Some(m) = arg("--margins") {
        let v: Vec<f32> = m.split(',').filter_map(|x| x.parse().ok()).collect();
        if !(2..=3).contains(&v.len()) {
            die(format!("--margins {m}: two or three numbers, e.g. 0.5,1"));
        }
        margins = Some(v);
    }
    opt.depth = engine::spec::Depth::from_parts(n, margins.as_deref());
    // `auto` (the default since TODO C4) needs the marker ids: resolved once the model file is open
    let suffix_arg = if a.iter().any(|x| x == "--no-suffix") {
        None
    } else {
        Some(arg("--suffix").unwrap_or_else(|| "auto".into()))
    };
    if let Some(k) = suffix_arg.as_deref().filter(|&k| k != "auto") {
        let k = k
            .parse()
            .ok()
            .filter(|&k| k >= engine::spec::suffix::KMIN)
            .unwrap_or_else(|| {
                die(format!(
                    "--suffix {k}: auto or a match length of at least 3"
                ))
            });
        opt.suffix = Some(engine::spec::suffix::SuffixPolicy::uniform(k));
    }
    opt.shortlist = parsed("--shortlist", "40960")
        .parse()
        .unwrap_or_else(|_| die("--shortlist: a number".into()));
    opt.idle = arg("--idle-unload").map(|s| {
        Duration::from_secs(
            s.parse()
                .unwrap_or_else(|_| die("--idle-unload: seconds".into())),
        )
    });
    opt.round_log = arg("--round-log").map(std::path::PathBuf::from);
    let format = parsed("--prefill", "f16");
    engine::decode::set_prefill_format(
        engine::decode::PrefillFormat::parse(&format)
            .unwrap_or_else(|| die(format!("--prefill {format}: f16, dense or split"))),
    );
    // image input (TODO V7): the tower's file, and the tokens per image (the llama.cpp route's setting)
    let tokens = |flag: &str| -> u32 {
        parsed(flag, "1024")
            .parse()
            .ok()
            .filter(|n| (vision::MIN_TOKENS..=vision::MAX_TOKENS).contains(n))
            .unwrap_or_else(|| die(format!("{flag}: a number from 8 to 4096")))
    };
    let (image_min, image_max) = (tokens("--image-min-tokens"), tokens("--image-max-tokens"));
    if image_min > image_max {
        die("--image-min-tokens is above --image-max-tokens".into());
    }
    // The tower is built for the largest image whose scratch fits the prefill scratch it borrows: more
    // than --image-max-tokens, which an upscaled image can pass (see `VisionApi::cap`).
    let mut image_cap = 0;
    opt.vision = arg("--mmproj").map(|p| {
        let m = model::gguf::Model::open(&p).unwrap_or_else(|e| die(format!("cannot open {p}: {e}")));
        let cfg = vision::Config::from_gguf(&m).unwrap_or_else(|e| die(e.to_string()));
        let room = engine::decode::Decoder::prefill_plan_bytes(opt.ctx);
        let fits = |t: u32| engine::vit::work_bytes(&m, &cfg, t, engine::vit::Home::Stream) <= room;
        image_cap = (1..=vision::MAX_TOKENS / 64).rev().map(|k| 64 * k).find(|&t| fits(t)).unwrap_or(0);
        if image_cap < image_max {
            die(format!(
                "--image-max-tokens {image_max}: the prefill scratch ({} MiB) has room for images of {image_cap} tokens",
                room >> 20
            ));
        }
        server::tower::VisionOptions {
            mmproj: p.into(),
            max_tokens: image_cap,
            reserve: parsed("--vision-reserve", "256")
                .parse::<u64>()
                .ok()
                .filter(|&mib| mib <= 1 << 20)
                .unwrap_or_else(|| die("--vision-reserve: MiB".into()))
                << 20,
        }
    });
    let addr = format!(
        "{}:{}",
        parsed("--host", "0.0.0.0"),
        parsed("--port", "8080")
    );

    let path = std::env::var("AMD_ENGINE_MODEL")
        .unwrap_or_else(|_| format!("{}/{DEFAULT_MODEL}", std::env::var("HOME").unwrap()));
    let w = Arc::new(
        model::Weights::open(&path).unwrap_or_else(|e| die(format!("cannot open {path}: {e}"))),
    );
    if suffix_arg.as_deref() == Some("auto") {
        let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap_or_else(|e| die(e));
        let id = |s: &str| {
            tok.token_id(s)
                .unwrap_or_else(|| die(format!("no token {s}")))
        };
        opt.suffix = Some(engine::spec::suffix::SuffixPolicy::auto([
            id("<think>"),
            id("</think>"),
            id("<tool_call>"),
            id("</tool_call>"),
        ]));
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let admin = server::admin::Admin::new();
    let mut app =
        App::new(&w.model, opt.ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| die(e));
    app.admin = admin.clone();
    admin.set_engine(engine_worker::idle_state(&opt));
    if let Some(v) = &opt.vision {
        let m = model::gguf::Model::open(&v.mmproj)
            .unwrap_or_else(|e| die(format!("cannot open {}: {e}", v.mmproj.display())));
        app.vision = Some(server::api::VisionApi {
            cfg: vision::Config::from_gguf(&m).unwrap_or_else(|e| die(e.to_string())),
            min_tokens: image_min,
            max_tokens: image_max,
            cap: image_cap,
        });
    }
    let exe = std::env::current_exe().ok();
    app.config = serde_json::json!({
        "mmproj": opt.vision.as_ref().map(|v| v.mmproj.display().to_string()),
        "image_tokens": opt.vision.as_ref().map(|_| [image_min, image_max, image_cap]),
        "kv": "q4_0",
        "spec_depth": opt.depth.drafts(),
        "margins": opt.depth.margins(),
        "suffix": opt.suffix.map(|p| p.min_k),
        "shortlist": opt.shortlist,
        "prefill_chunk_tokens": engine::decode::pf_max(),
        "prefill_format": engine::decode::prefill_format().name(),
        "prefill_scratch_bytes": engine::decode::Decoder::prefill_plan_bytes(opt.ctx),
        "prefill_dense_correction": std::env::var("PF_DENSE_CORRECTION").as_deref().unwrap_or("both"),
        "prefill_expert_correction": std::env::var("PF_EXPERT_CORRECTION").as_deref().unwrap_or("both"),
        "idle_unload_s": opt.idle.map(|d| d.as_secs()),
        "round_log": opt.round_log.as_ref().map(|p| p.display().to_string()),
        "binary": exe.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "binary_mtime": exe
            .and_then(|p| std::fs::metadata(p).ok()?.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs()),
    });
    let (eog, special) = (app.eog.clone(), app.tok.special_ids());
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn({
            let admin = admin.clone();
            move || engine_worker::run(rx, w, eog, special, opt, loaded, admin)
        })
        .unwrap();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        admin.spawn_monitor();
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| die(format!("cannot listen on {addr}: {e}")));
        eprintln!("amd-engine-server: listening on http://{addr}");
        let serve = axum::serve(listener, router(Arc::new(app)));
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! {
            r = serve => r.unwrap(),
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    });
    // Dropping the runtime drops every connection: running requests are cancelled, the job channel
    // closes, and the engine thread frees the card before the process ends.
    drop(rt);
    worker.join().unwrap();
}

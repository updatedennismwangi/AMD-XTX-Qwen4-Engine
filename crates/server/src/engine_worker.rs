//! The thread that owns the GPU: preloads the model and vision at startup, serves the jobs one at a
//! time on one decoder and one [`Session`] (prefix reuse, checkpoints, parked sequences), and frees
//! the card after `idle` without a request.
//!
//! After a GPU error the thread unloads and refuses every later request: a lost device usually means
//! an amdgpu reset, and the workload must not be repeated blindly from a desktop session.

use crate::admin::Admin;
use crate::tower::{self, Tower, VisionOptions};
use crate::worker::{Failure, GenStats, Job};
use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::spec::{self, Session};
use gpu::{Gpu, Heap};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

pub struct Options {
    /// 65536 .. 524288 cells; by default every K/V cell is on the card. `KV_HOT=auto` selects the
    /// tiered ring (history in host RAM); `KV_HOT=N` caps the ring at N cells.
    pub ctx: u32,
    /// MTP drafts per round (0 = no speculation) and the margin gates (third draft at 2.5 on Ora).
    pub depth: spec::Depth,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
}

impl Options {
    /// The measured serving configuration: 524288 cells in Q4_0, depth 3 with margin gates
    /// 0.5 / 1 / 2.5, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            ctx: 524288,
            depth: spec::Depth::SERVING,
            suffix: None,
            shortlist: 40960,
            idle: None,
            reserve: 1 << 30,
            round_log: None,
            vision: None,
        }
    }
}

/// One JSON line per round of `g` (TODO B6): request time (Unix seconds), prompt length, seed, then the
/// fields of [`spec::RoundLog`]. Write errors are reported once per request and otherwise ignored.
fn write_rounds(f: &mut impl std::io::Write, prompt: &[u32], seed: u32, g: &spec::Generated) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let r3 = |x: f32| (x as f64 * 1e3).round() / 1e3;
    let mut r = Ok(());
    for l in &g.stats.log {
        let line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt.len(), "seed": seed,
            "pos": l.pos, "source": l.source.as_str(),
            "drafted": l.drafted, "verified": l.verified, "accepted": l.accepted,
            "match_k": l.match_k, "region": l.region.map(|r| r.as_str()),
            "margins": l.margins.iter().map(|&m| (m as f64 * 1e4).round() / 1e4).collect::<Vec<_>>(),
            "short_miss": l.short_miss,
            "draft_ms": r3(l.draft_ms), "verify_ms": r3(l.verify_ms), "round_ms": r3(l.round_ms),
        });
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: round log: {e}");
    }
}

fn failure(e: gpu::Error) -> Failure {
    match e {
        gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!("cannot load: {e}")),
        e => Failure::Internal(e.to_string()),
    }
}

/// The engine-side half of a management snapshot.
fn engine_state(report: &engine::decode::MemoryReport, opt: &Options, load_s: f64) -> Value {
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let held = report.held[Heap::Device as usize].1.bytes
        + report.held[Heap::Bar as usize].1.bytes;
    let listed = report.sum(Heap::Device) + report.sum(Heap::Bar);
    let weights: u64 = report
        .rows
        .iter()
        .filter(|r| r.0 == "weights")
        .map(|r| r.2)
        .sum();
    let kv: u64 = report
        .rows
        .iter()
        .filter(|r| (r.0.starts_with("K/V") || r.0 == "MTP K/V cache") && r.1 != Heap::Host)
        .map(|r| r.2)
        .sum();
    let vision_other = held.saturating_sub(listed);
    let scratch = held.saturating_sub(weights + kv + vision_other);
    let host = report.sum(Heap::Host);
    let (free, budget) = report.budget[Heap::Device as usize]
        .1
        .as_ref()
        .map_or((0, 0), |b| (b.free(), b.budget));
    json!({
        "loaded": true,
        "context": opt.ctx,
        "load_s": load_s,
        "spec_depth": opt.depth.drafts(),
        "vision": opt.vision.is_some(),
        "kv_mode": if engine::attn::kv_hot(opt.ctx) == opt.ctx { "all" } else { "tiered" },
        "vram": {
            "weights_mib": mib(weights),
            "vision_other_mib": mib(vision_other),
            "gpu_kv_mib": mib(kv),
            "scratch_mib": mib(scratch),
            "held_mib": mib(held),
            "free_mib": mib(free),
            "budget_mib": mib(budget),
            "host_kv_mib": mib(host),
        },
    })
}

/// Metadata that is known before the model is loaded, and after it unloads.
pub fn idle_state(opt: &Options) -> Value {
    json!({
        "loaded": false,
        "context": opt.ctx,
        "spec_depth": opt.depth.drafts(),
        "vision": opt.vision.is_some(),
        "kv_mode": if engine::attn::kv_hot(opt.ctx) == opt.ctx { "all" } else { "tiered" },
    })
}

fn parked_state(sess: &Session) -> Value {
    Value::Array(
        sess.parked_info()
            .into_iter()
            .map(|p| {
                json!({
                    "id": p.used,
                    "tokens": p.tokens,
                    "used": p.used,
                    "spec": p.spec,
                    "kv_mib": p.bytes as f64 / (1u64 << 20) as f64,
                    "host_mib": p.host_bytes as f64 / (1u64 << 20) as f64,
                    "checkpoints": p.checkpoints,
                })
            })
            .collect(),
    )
}

/// Serves `rx` until every sender is gone. `eog` = the end-of-generation tokens, `special` = the
/// control tokens for the draft shortlist, `loaded` mirrors whether the model sits in VRAM.
pub fn run(
    rx: Receiver<Job>,
    w: Arc<model::Weights>,
    eog: Vec<u32>,
    special: Vec<u32>,
    opt: Options,
    loaded: Arc<AtomicBool>,
    admin: Arc<Admin>,
) {
    let mut broken: Option<String> = None;
    // Load the model, vision tower, K/V cache, prefill scratch and the pinned PLE table before the
    // first request. `serve` blocks here and starts taking jobs as soon as the load has finished.
    let mut next = None;
    let preload = serve(&rx, &mut next, &w, &eog, &special, &opt, &loaded, &admin, true);
    loaded.store(false, Ordering::Relaxed);
    if let Err(e) = preload {
        eprintln!("engine: preload: {e:?}");
        if let Failure::Internal(m) = &e {
            broken = Some(m.clone());
        }
        if let Some(j) = next.take() {
            j.sink.finish(Err(e));
        }
    }
    while let Ok(job) = rx.recv() {
        if let Some(why) = &broken {
            job.sink.finish(Err(Failure::Unavailable(format!(
                "the engine stopped after a GPU error ({why}); check the kernel log and restart the server"
            ))));
            continue;
        }
        if job.cancel.load(Ordering::Relaxed) {
            job.sink.finish(Ok(GenStats::default()));
            continue;
        }
        let mut next = Some(job);
        let r = serve(&rx, &mut next, &w, &eog, &special, &opt, &loaded, &admin, false);
        loaded.store(false, Ordering::Relaxed);
        if let Err(e) = r {
            eprintln!("engine: {e:?}");
            if let Failure::Internal(m) = &e {
                broken = Some(m.clone());
            }
            if let Some(j) = next.take() {
                j.sink.finish(Err(e));
            }
        }
    }
}

/// Loads, serves `next` and what follows, unloads. `Err` = a failure of the job still in `next`
/// (loading) — failures of a generation are reported to their job and returned as well.
fn serve(
    rx: &Receiver<Job>,
    next: &mut Option<Job>,
    w: &Arc<model::Weights>,
    eog: &[u32],
    special: &[u32],
    opt: &Options,
    loaded: &AtomicBool,
    admin: &Arc<Admin>,
    preloaded: bool,
) -> Result<(), Failure> {
    let t_load = Instant::now();
    let g = Gpu::new().map_err(failure)?;
    let (dw, _) = engine::weights::load_sync(&g, &w.model, opt.reserve).map_err(failure)?;
    let mut dec = match Decoder::with_vision(
        &g,
        &dw,
        opt.ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        engine::attn::kv_hot(opt.ctx),
        opt.vision.is_some(),
    ) {
        Ok(d) => d,
        Err(e) => {
            dw.free(&g);
            return Err(failure(e));
        }
    };
    // Everything the decoder ever allocates on the device is allocated here, under the budget check:
    // the prefill scratch too, which otherwise comes with the first long prompt.
    let mut result = dec.prefill_alloc().map_err(failure);
    if result.is_ok() && opt.depth.drafts() > 0 && opt.shortlist > special.len() {
        let ids = spec::draft_vocab(special, opt.shortlist - special.len());
        result = dec.set_shortlist(&ids, 8192).map_err(failure);
    }
    // the tower's scratch is the prefill scratch: after it exists
    let mut tower: Option<Tower> = None;
    if let (Ok(()), Some(v)) = (&result, &opt.vision) {
        match Tower::load(&g, &dec, v) {
            Ok(t) => tower = Some(t),
            Err(e) => result = Err(e),
        }
    }
    let mut sess = Session::default();
    let mut startup_load_s = 0.0;
    // TODO B6: a log that cannot be opened is reported, not fatal
    let mut round_log = opt.round_log.as_ref().and_then(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .map_err(|e| eprintln!("engine: round log {}: {e}", p.display()))
            .ok()
            .map(std::io::BufWriter::new)
    });
    // While the model sits in VRAM the n-gram table stays in RAM: a row that memory pressure evicted
    // costs 0.4–1.0 ms per token (TODO L7). [`load_sync`] has already read it; `mlock` now pins it.
    // Serving does not start until this returns, so the first request never races the read or the pin.
    let mut pinned = false;
    if result.is_ok() {
        let t = Instant::now();
        match w.model.lock(&w.ple_table.t) {
            Ok(()) => {
                pinned = true;
                eprintln!(
                    "engine: n-gram table locked in RAM in {:.2} s",
                    t.elapsed().as_secs_f64()
                );
            }
            Err(e) => {
                result = Err(Failure::Unavailable(format!(
                    "cannot pin the n-gram table in RAM ({e}); raise LimitMEMLOCK (LimitMEMLOCK=infinity) for this service"
                )));
            }
        }
        startup_load_s = t_load.elapsed().as_secs_f64();
    }
    if result.is_ok() {
        loaded.store(true, Ordering::Relaxed);
        eprintln!(
            "engine: model loaded in {startup_load_s:.2} s (context {} cells)",
            opt.ctx
        );
        // TODO B9: what the load allocated, per buffer class and heap, against the heap budgets
        let report = dec.memory_report(&dw);
        for l in report.lines() {
            eprintln!("engine: {l}");
        }
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        let held = report.held[Heap::Device as usize].1.bytes
            + report.held[Heap::Bar as usize].1.bytes;
        let listed = report.sum(Heap::Device) + report.sum(Heap::Bar);
        let weights: u64 = report
            .rows
            .iter()
            .filter(|r| r.0 == "weights")
            .map(|r| r.2)
            .sum();
        let kv: u64 = report
            .rows
            .iter()
            .filter(|r| {
                (r.0.starts_with("K/V") || r.0 == "MTP K/V cache") && r.1 != Heap::Host
            })
            .map(|r| r.2)
            .sum();
        let vision_other = held.saturating_sub(listed);
        let scratch = held.saturating_sub(weights + kv + vision_other);
        let host = report.sum(Heap::Host);
        let (free, budget) = report.budget[Heap::Device as usize].1.as_ref().map_or(
            (0, 0),
            |b| (b.free(), b.budget),
        );
        eprintln!(
            "engine: VRAM: weights {:.0} MiB + vision/other {:.0} MiB + GPU K/V {:.0} MiB + scratch/state {:.0} MiB = {:.0} MiB ({:.2} GiB) held; {:.0} MiB ({:.2} GiB) free for compute of {:.0} MiB budget; host K/V + state {:.0} MiB",
            mib(weights),
            mib(vision_other),
            mib(kv),
            mib(scratch),
            mib(held),
            held as f64 / (1u64 << 30) as f64,
            mib(free),
            free as f64 / (1u64 << 30) as f64,
            mib(budget),
            mib(host),
        );
        admin.set_engine(engine_state(&report, opt, startup_load_s));
        admin.set_parked(parked_state(&sess));
    }
    // A startup preload is not a cost of the first request. A lazy reload (after idle) is.
    let mut load_s = if preloaded { 0.0 } else { startup_load_s };
    'serve: while result.is_ok() {
        if admin.take_free() {
            sess.clear_parked(&mut dec);
            admin.set_parked(parked_state(&sess));
        }
        let job = match next.take() {
            Some(j) => j,
            None => {
                let wait = opt.idle.unwrap_or(Duration::from_millis(500));
                loop {
                    match rx.recv_timeout(wait) {
                        Ok(j) => break j,
                        Err(RecvTimeoutError::Timeout) => {
                            if admin.take_free() {
                                sess.clear_parked(&mut dec);
                                admin.set_parked(parked_state(&sess));
                            }
                            if opt.idle.is_some() {
                                break 'serve;
                            }
                        }
                        Err(RecvTimeoutError::Disconnected) => break 'serve,
                    }
                }
            }
        };
        let Job {
            req,
            mut sink,
            cancel,
        } = job;
        if cancel.load(Ordering::Relaxed) {
            sink.finish(Ok(GenStats::default()));
            continue;
        }
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos() ^ d.as_secs() as u32)
        });
        let mut rng = Mt19937::new(seed);
        let tokens_admin = admin.clone();
        let mut on_tokens = |t: &[u32]| {
            tokens_admin.tokens(t.len());
            sink.tokens(t)
        };
        // A cold request takes over the decoder. Older parked conversations
        // still own their host buffers and can be resumed by later requests.
        let mut cold = Session::default();
        let (session, ckpt_every, ckpt_gen, park) = if req.cache_prompt {
            (
                &mut sess,
                spec::Config::CKPT_EVERY,
                spec::Config::CKPT_GEN,
                spec::Config::PARK,
            )
        } else {
            sess.clear();
            (&mut cold, 0, 0, 0)
        };
        let t_req = std::time::Instant::now();
        // images: embeddings from the tower (or its cache) before the prompt is fed
        let (rows, image_encoded, image_s) = match (&mut tower, req.images.is_empty()) {
            (_, true) => (Vec::new(), 0, 0.0),
            (Some(t), false) => match t.rows(&g, &dec, session, &req.images) {
                Ok(r) => r,
                Err(e) => {
                    let f = Failure::Internal(e.to_string());
                    sink.finish(Err(f.clone()));
                    result = Err(f);
                    break;
                }
            },
            (None, false) => {
                sink.finish(Err(Failure::Unavailable(
                    "the engine runs without a vision tower".into(),
                )));
                continue;
            }
        };
        let cells = tower::cells(&req.images, &rows);
        admin.start_live(req.prompt.len());
        let progress_admin = admin.clone();
        dec.set_progress(Some(Arc::new(move |done, total| {
            progress_admin.progress(done, total);
        })));
        let r = spec::generate_in(
            w,
            &mut dec,
            session,
            &req.prompt,
            Some(&mut rng),
            spec::Config {
                n: req.max_tokens,
                depth: opt.depth,
                suffix: opt.suffix,
                images: &cells,
                params: SampleParams {
                    temp: req.sampling.temp,
                    top_k: req.sampling.top_k,
                    top_p: req.sampling.top_p,
                    min_p: req.sampling.min_p,
                    repeat: req.sampling.repeat,
                    freq: req.sampling.freq,
                    present: req.sampling.present,
                    n_hist: req.sampling.last_n.min(engine::sample::MAX_HIST as u32),
                    ..SampleParams::bench()
                },
                eog,
                tamper: None,
                first_logits: false,
                prompt_window: true,
                prefill: true,
                ckpt_every,
                ckpt_gen,
                park,
                on_tokens: Some(&mut on_tokens),
                cancel: Some(&cancel),
                round_log: round_log.is_some(),
            },
        );
        admin.finish_live();
        admin.set_parked(parked_state(&sess));
        match r {
            Ok(g) => {
                let s = &g.stats;
                if let Some(f) = round_log.as_mut() {
                    write_rounds(f, &req.prompt, seed, &g);
                }
                sink.finish(Ok(GenStats {
                    prompt_n: req.prompt.len() - s.reused,
                    cache_n: s.reused,
                    prompt_s: s.prompt_s,
                    predicted_n: g.tokens.len(),
                    predicted_s: s.gen_s,
                    draft_n: s.drafted,
                    draft_n_accepted: s.accepted,
                    eog: g.eog,
                    load_s,
                    first_s: s.first_s,
                    total_s: t_req.elapsed().as_secs_f64(),
                    round_ms: s.round_s.iter().map(|x| x * 1e3).collect(),
                    host_us: s.host.per_round_us(s.gen_s, s.rounds + s.plain_steps),
                    short_miss: s.short_miss,
                    image_n: req.images.len(),
                    image_encoded,
                    image_s,
                }));
                load_s = 0.0;
            }
            Err(e) => {
                // the decoder's state is unknown: unload, and `run` refuses what follows
                let f = Failure::Internal(e.to_string());
                sink.finish(Err(f.clone()));
                result = Err(f);
            }
        }
    }
    sess.destroy(&mut dec);
    if let Some(t) = tower {
        t.destroy(&g);
    }
    dec.destroy();
    dw.free(&g);
    if pinned {
        let _ = w.model.unlock(&w.ple_table.t);
    }
    admin.set_engine(idle_state(opt));
    admin.set_parked(json!([]));
    result
}

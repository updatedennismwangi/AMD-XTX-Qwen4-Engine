//! Chunked prefill (TODO 7.1–7.5) against token-by-token decoding.
//!
//! The prefill GEMMs use f16 operands, so nothing here is bit-identical: `prefill_layers` shows how far the
//! residual of every token is from the step path after 1, 2, … 40 layers (a structural bug shows as O(1)),
//! `prefill_vs_steps` is the gate on what the user sees: the logits of the tokens decoded after a prompt
//! that went through chunks.
//!
//! `cargo test -p engine --release --test prefill -- --ignored --nocapture --test-threads=1`

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use serde_json::json;
use std::path::Path;

const CTX: u32 = 65536;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-60)).sqrt()
}

struct Ctx {
    w: model::Weights,
    ids: Vec<u32>,
}

/// Deterministic filler for the tests that only need a long prompt (the comparisons do not read it).
fn long_text(n: usize) -> String {
    let para = "Telecommunications evolved from the electric telegraph through telephony, radio, \
                coaxial cable, microwave relay, satellites, and optical fiber, each generation reshaping \
                how societies exchange information and how networks are engineered for capacity, latency, \
                and resilience. ";
    // ~48 tokens per paragraph
    para.repeat(n.div_ceil(40) + 2)
}

fn setup(n: usize) -> Ctx {
    setup_from_text(n, &benchrun::default_model(), &long_text(n))
}

fn setup_from(n: usize, model: &Path, prompt: &Path) -> Ctx {
    let text = std::fs::read_to_string(prompt).unwrap();
    setup_from_text(n, model, &text)
}

fn setup_from_text(n: usize, model: &Path, text: &str) -> Ctx {
    let w = model::Weights::open(model).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids: Vec<u32> = tok.encode(text, true).into_iter().take(n).collect();
    assert_eq!(ids.len(), n, "prompt too short");
    Ctx { w, ids }
}

impl Ctx {
    /// PLE embedding of the token at `pos`.
    fn ple(&self, pos: usize) -> Vec<f32> {
        let prev = [
            pos.checked_sub(1).map(|i| self.ids[i]),
            pos.checked_sub(2).map(|i| self.ids[i]),
        ];
        model::ple::embedding(&self.w, &model::ple::rows(&self.w.cfg, self.ids[pos], prev))
    }
    fn ples(&self, pos: usize, n: usize) -> Vec<f32> {
        (pos..pos + n).flat_map(|p| self.ple(p)).collect()
    }
}

/// Residual of every chunk token after L layers, prefill vs steps, for a chunk that starts in the middle
/// of a sequence (non-empty conv windows, PLE history, state; chunk not aligned to indexer blocks).
#[test]
#[ignore = "needs the GPU"]
fn prefill_layers() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let (p0, n) = (env("PF_P0", 70), env("PF_N", 64));
    let c = setup(p0 + n);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    dec.enable_snapshots().unwrap();
    // reference: residual after every layer for the chunk's tokens
    let mut want: Vec<Vec<Vec<f32>>> = Vec::new();
    for pos in 0..p0 + n {
        dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
            .unwrap();
        if pos >= p0 {
            want.push(dec.snapshots().unwrap().res);
        }
    }
    println!(
        "chunk of {n} tokens at position {p0}: residual rel-L2 after L layers (median / worst over the tokens)"
    );
    let mut worst_all = 0f64;
    for layers in [1usize, 2, 3, 4, 5, 8, 12, 20, 30, 40] {
        // SAFETY: single-threaded test
        unsafe { std::env::set_var("PF_LAYERS", layers.to_string()) };
        dec.reset().unwrap();
        for pos in 0..p0 {
            dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
        }
        dec.prefill(&c.ids[p0..], p0 as u32, &c.ples(p0, n), false)
            .unwrap();
        let mut e: Vec<(f64, usize)> = (0..n)
            .map(|t| {
                let got = dec.prefill_residual(t as u32).unwrap();
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "layer {layers} token {t}: not finite"
                );
                (rel_l2(&got, &want[t][layers - 1]), t)
            })
            .collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!(
            "  L {layers:>2}: {:.2e} / {:.2e} (token {})",
            e[n / 2].0,
            e[n - 1].0,
            e[n - 1].1
        );
        if std::env::var("PF_VERBOSE").is_ok() {
            let top: Vec<String> = e
                .iter()
                .rev()
                .take(10)
                .map(|x| format!("{}:{:.1e}", x.1, x.0))
                .collect();
            println!("        worst tokens: {}", top.join(" "));
        }
        worst_all = worst_all.max(e[n - 1].0);
    }
    unsafe { std::env::remove_var("PF_LAYERS") };
    println!(
        "prefill scratch: {:.1} MiB",
        dec.prefill_bytes() as f64 / (1 << 20) as f64
    );
    assert!(worst_all < 0.2, "residual distance {worst_all:e}");
}

fn softmax_stats(l: &[f32]) -> (Vec<f64>, usize, f64) {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let mut p: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let (mut a, mut b) = (0usize, f32::MIN);
    for (i, &v) in l.iter().enumerate() {
        if v > l[a] {
            a = i;
        }
    }
    for (i, &v) in l.iter().enumerate() {
        if i != a && v > b {
            b = v;
        }
    }
    (p, a, (l[a] - b) as f64)
}

/// The gate (TODO 7.5). A prompt goes through prefill chunks (512 … 64 tokens), then the real continuation
/// of the text is decoded with plain steps, teacher-forced; the reference decodes everything with steps.
/// Thresholds, fixed before the first measurement (the class of noise llama.cpp's CPU path has against a
/// float reference, TODO 3.1: KL ≤ 5.2e-3 forced per layer, ≤ 9.8e-2 free-running, threshold 0.25):
///   mean KL(steps ‖ prefill) ≤ 2e-2, worst ≤ 0.25, top-1 equal on ≥ 95 % of the positions and every other
///   position has a step-path margin < 0.5 logits (the depth rule of 4.11), |Δ mean NLL| of the true next
///   token ≤ 0.02 nats.
#[test]
#[ignore = "needs the GPU"]
fn prefill_vs_steps() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let (np, ns) = (env("PF_PROMPT", 2624), env("PF_SCORE", 128));
    let chunk = env("PF_CHUNK", 512);
    assert_eq!(np % 64, 0);
    let c = setup(np + ns + 1);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let score = |dec: &mut Decoder| -> Vec<Vec<f32>> {
        (np..np + ns)
            .map(|pos| {
                dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                    .unwrap();
                dec.logits().unwrap()
            })
            .collect()
    };
    let t0 = std::time::Instant::now();
    for pos in 0..np {
        dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
    }
    let t_steps = t0.elapsed().as_secs_f64();
    let want = score(&mut dec);
    dec.reset().unwrap();
    let t0 = std::time::Instant::now();
    let mut pos = 0;
    while pos < np {
        let n = if np - pos >= chunk { chunk } else { 64 };
        dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), false)
            .unwrap();
        pos += n;
    }
    let t_pf = t0.elapsed().as_secs_f64();
    let got = score(&mut dec);
    // PF_DUMP=<prefix>: raw logits of both paths (f32 LE, ns × vocab) for comparisons across configurations.
    if let Ok(prefix) = std::env::var("PF_DUMP") {
        for (name, l) in [("steps", &want), ("prefill", &got)] {
            let bytes: Vec<u8> = l.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{prefix}-{name}.f32"), bytes).unwrap();
        }
    }
    let (mut kl_sum, mut kl_max, mut same, mut bad_margin) = (0f64, 0f64, 0usize, 0f64);
    let (mut nll_w, mut nll_g) = (0f64, 0f64);
    for i in 0..ns {
        let (pw, aw, margin) = softmax_stats(&want[i]);
        let (pg, ag, _) = softmax_stats(&got[i]);
        let kl: f64 = pw
            .iter()
            .zip(&pg)
            .filter(|(a, _)| **a > 0.0)
            .map(|(a, b)| a * (a / b.max(1e-300)).ln())
            .sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        if aw == ag {
            same += 1;
        } else {
            bad_margin = bad_margin.max(margin);
        }
        let next = c.ids[np + i + 1] as usize;
        nll_w -= pw[next].max(1e-300).ln();
        nll_g -= pg[next].max(1e-300).ln();
    }
    let (kl_mean, dn) = (kl_sum / ns as f64, (nll_g - nll_w) / ns as f64);
    println!(
        "prompt {np} tokens: steps {:.2} s ({:.0} tok/s), prefill {:.2} s ({:.0} tok/s, PLE gather included)",
        t_steps,
        np as f64 / t_steps,
        t_pf,
        np as f64 / t_pf
    );
    println!(
        "{ns} scored positions: KL mean {kl_mean:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns} (largest step-path margin among the others {bad_margin:.3}); NLL steps {:.4} prefill {:.4} (Δ {dn:+.4})",
        nll_w / ns as f64,
        nll_g / ns as f64
    );
    assert!(kl_mean <= 2e-2, "mean KL {kl_mean:e}");
    assert!(kl_max <= 0.25, "worst KL {kl_max:e}");
    assert!(same * 100 >= ns * 95, "top-1 {same}/{ns}");
    assert!(
        bad_margin < 0.5,
        "a pick differs at a step-path margin of {bad_margin}"
    );
    assert!(dn.abs() <= 0.02, "NLL shift {dn}");
}

/// Noise floor of the gate's protocol (TODO 7.7): the step path against itself with the PLE input of ONE
/// prompt token (`PF_NOISE_AT`, default several) changed by one ulp per value. Prints the statistics of
/// `prefill_vs_steps`; asserts nothing.
#[test]
#[ignore = "needs the GPU"]
fn steps_noise_floor() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let (np, ns) = (env("PF_PROMPT", 2624), env("PF_SCORE", 128));
    let c = setup(np + ns + 1);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let mut run = |at: Option<usize>| -> Vec<Vec<f32>> {
        dec.reset().unwrap();
        for pos in 0..np {
            let mut e = c.ple(pos);
            // values ≥ 1,000,000: every token whose position is a multiple of (value − 1,000,000)
            if at == Some(pos) || at.is_some_and(|a| a >= 1_000_000 && pos % (a - 1_000_000) == 0) {
                for v in &mut e {
                    *v = f32::from_bits(v.to_bits() ^ 1);
                }
            }
            dec.step_quiet(c.ids[pos], pos as u32, &e).unwrap();
        }
        (np..np + ns)
            .map(|pos| {
                dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                    .unwrap();
                dec.logits().unwrap()
            })
            .collect()
    };
    let want = run(None);
    let ats: Vec<usize> = match std::env::var("PF_NOISE_AT") {
        Ok(v) => v.split(',').map(|x| x.parse().unwrap()).collect(),
        Err(_) => vec![0, 700, 1400, 2100, np - 1],
    };
    for at in ats {
        let got = run(Some(at));
        let (mut kl_sum, mut kl_max, mut same, mut bad_margin) = (0f64, 0f64, 0usize, 0f64);
        for i in 0..ns {
            let (pw, aw, margin) = softmax_stats(&want[i]);
            let (pg, ag, _) = softmax_stats(&got[i]);
            let kl: f64 = pw
                .iter()
                .zip(&pg)
                .filter(|(a, _)| **a > 0.0)
                .map(|(a, b)| a * (a / b.max(1e-300)).ln())
                .sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if aw == ag {
                same += 1;
            } else {
                bad_margin = bad_margin.max(margin);
            }
        }
        println!(
            "one ulp on the PLE row of token {at}: KL mean {:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns} (largest margin among the others {bad_margin:.3})",
            kl_sum / ns as f64
        );
    }
}

/// Untimed wall time and per-dispatch GPU timings at selected populated depths.
#[test]
#[ignore = "needs the GPU"]
fn prefill_profile() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let cn = env("PF_N", 512);
    let ctx = env("PF_CTX", CTX as usize);
    let mtp = env("PF_MTP", 1);
    assert!(matches!(ctx, 65536 | 131072) && mtp <= 1);
    assert!((1..=engine::decode::pf_max() as usize).contains(&cn));
    let chunks = env("PF_CHUNKS", 6);
    assert!(chunks > 0);
    let (wall_samples, gpu_samples) = match std::env::var("PF_SAMPLE_AT") {
        Ok(v) => {
            let mut chunks: Vec<usize> = v
                .split(',')
                .map(|s| s.parse::<usize>().unwrap() / cn)
                .collect();
            chunks.sort_unstable();
            chunks.dedup();
            (chunks.clone(), chunks)
        }
        Err(_) => ((0..chunks).collect(), vec![chunks - 1]),
    };
    let last = *wall_samples.last().unwrap();
    assert!(last < ctx / cn && last * cn + cn.next_multiple_of(64) <= ctx);
    let n = (last + 1) * cn;
    let prompt = std::env::var_os("PF_PROMPT").map_or_else(
        || Path::new(env!("HOME")).join("bench-prompts/long.txt"),
        |path| benchrun::repo().join(path),
    );
    let model = std::env::var_os("AMD_ENGINE_MODEL")
        .map_or_else(benchrun::default_model, |path| benchrun::repo().join(path));
    let prefill_env = [
        "PF_F16",
        "PF_EXACT",
        "PF_MOE_MV",
        "PF_MTP_BATCH",
        "PF_DENSE_CORRECTION",
        "PF_EXPERT_CORRECTION",
    ]
    .map(|k| (k, std::env::var(k).ok()));
    let mut log = std::env::var_os("PF_OUT").map(|out| {
        benchrun::Jsonl::create(
            benchrun::repo().join(out),
            &model,
            json!({
                "runner": "prefill_profile",
                "prompt": prompt,
                "prompt_sha256": benchrun::sha256_file(&prompt),
                "ctx": ctx,
                "kv": "q4_0",
                "mtp": mtp == 1,
                "chunk_tokens": cn,
                "max_chunk_tokens": engine::decode::pf_max(),
                "scratch_bytes": Decoder::prefill_plan_bytes(ctx as u32),
                "wall_sample_depths": wall_samples.iter().map(|ch| ch * cn).collect::<Vec<_>>(),
                "gpu_sample_depths": gpu_samples.iter().map(|ch| ch * cn).collect::<Vec<_>>(),
                "prefill_env": prefill_env,
                "binary_sha256": std::env::current_exe().ok().and_then(|p| benchrun::sha256_file(&p)),
            }),
        ).unwrap()
    });
    let c = setup_from(n, &model, &prompt);
    let result: gpu::Result<()> = (|| {
        let g = Gpu::new()?;
        let (dw, _) = load(&g, &c.w.model, 1 << 30)?;
        let mut dec = Decoder::new(
            &g,
            &dw,
            ctx as u32,
            c.w.cfg.rms_eps,
            c.w.cfg.rope_freq_base as f32,
            false,
        )?;
        dec.prefill_alloc()?;
        dec.prefill(&c.ids[..cn], 0, &c.ples(0, cn), mtp == 1)?;
        for (profile, samples) in [("wall", &wall_samples), ("gpu", &gpu_samples)] {
            dec.reset()?;
            for ch in 0..=*samples.last().unwrap() {
                let sampled = samples.binary_search(&ch).is_ok();
                dec.set_timed(profile == "gpu" && sampled)?;
                let pos = cn * ch;
                let t0 = std::time::Instant::now();
                let ples = c.ples(pos, cn);
                let ple_ms = t0.elapsed().as_secs_f64() * 1e3;
                let t0 = std::time::Instant::now();
                let tm = dec.prefill(&c.ids[pos..pos + cn], pos as u32, &ples, mtp == 1)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                if !sampled {
                    continue;
                }
                let mut kernels = Vec::new();
                if let Some(tm) = &tm {
                    kernels = tm.by_label();
                    println!(
                        "timestamped chunk at {pos}: GPU {:.1} ms, per kernel:",
                        tm.total_us / 1e3
                    );
                    if let Ok(name) = std::env::var("PF_EACH") {
                        let times: Vec<_> = tm
                            .each
                            .iter()
                            .filter(|e| e.0 == name)
                            .map(|e| format!("{:.0}", e.1))
                            .collect();
                        println!("  {name} us each: {}", times.join(" "));
                    }
                    for &(label, us, count) in &kernels {
                        println!("  {label:<18} {us:>9.1} us  {count:>5} x");
                    }
                } else {
                    println!(
                        "chunk at {pos:>6}: {wall_ms:.1} ms = {:.0} tok/s (+ PLE gather {ple_ms:.1} ms)",
                        cn as f64 * 1e3 / wall_ms,
                    );
                }
                if let Some(log) = &mut log {
                    // The batched MTP cache pass is the tail of the command buffer. Its first
                    // dispatch is mtp_in, which is absent from trunk prefill.
                    let mtp_gpu_us = tm.as_ref().map(|t| {
                        t.each
                            .iter()
                            .skip_while(|(label, _)| !matches!(*label, "mtp_in" | "pf_mtp_in"))
                            .map(|(_, us)| us)
                            .sum::<f64>()
                    });
                    log.row(json!({
                        "profile": profile,
                        "populated_tokens": pos,
                        "prompt_n": cn,
                        "wall_ms": wall_ms,
                        "ple_ms": ple_ms,
                        "gpu_us": tm.as_ref().map(|t| t.total_us),
                        "mtp_gpu_us": mtp_gpu_us,
                        "kernels": kernels.iter().map(|&(label, us, count)|
                            json!({"label": label, "us": us, "count": count})).collect::<Vec<_>>(),
                        "gpu": benchrun::gpu_now(),
                    }))
                    .unwrap();
                }
            }
        }
        dec.destroy();
        dw.free(&g);
        Ok(())
    })();
    if let Some(log) = log {
        log.end(json!({"error": result.as_ref().err().map(|e| format!("{e:?}"))}))
            .unwrap();
    }
    result.unwrap();
}

/// MTP cache after prefill (TODO 7.1): the chunk writes the MTP block's cells of its positions; the drafts
/// of the following rounds must be those of a sequence fed by steps, up to near-ties: ≥ 95 % of the first
/// drafts, and of all drafts ≥ 95 % in exact mode, ≥ 90 % with f16 GEMMs.
#[test]
#[ignore = "needs the GPU"]
fn prefill_mtp() {
    let env = |name, default| std::env::var(name).map_or(default, |v| v.parse::<usize>().unwrap());
    let (np, rounds) = (env("PF_MTP_PROMPT", 640), 48usize);
    let chunk = env("PF_MTP_CHUNK", 512);
    assert!(chunk > 0);
    let c = setup(np + rounds);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    // rounds after the prompt: 3 drafts from every position, the true token fed
    let run = |dec: &mut Decoder| -> Vec<Vec<u32>> {
        (np..np + rounds)
            .map(|pos| {
                let (d, _) = dec.draft(c.ids[pos], pos as u32, 3).unwrap();
                dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
                d.iter().map(|o| o.token).collect()
            })
            .collect()
    };
    for pos in 0..np {
        dec.draft(c.ids[pos], pos as u32, 0).unwrap();
        dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
    }
    let want = run(&mut dec);
    dec.reset().unwrap();
    let exact = std::env::var("PF_EXACT").is_ok_and(|v| v == "1");
    let mut pos = 0;
    while pos < np {
        let left = np - pos;
        let n = if !exact && left >= chunk {
            chunk
        } else {
            left.min(64)
        };
        assert!(dec.prefill_ready(pos as u32));
        dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), true)
            .unwrap();
        pos += n;
    }
    let got = run(&mut dec);
    let total = 3 * rounds;
    let same: usize = want
        .iter()
        .zip(&got)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
        .sum();
    let first = want.iter().zip(&got).filter(|(a, b)| a[0] == b[0]).count();
    println!(
        "drafts after a {np}-token prefill: {same}/{total} equal to the step path (first drafts {first}/{rounds})"
    );
    // even exact f32 chunks flip a few second and third drafts (flat distributions, TODO 3.11)
    let need = if exact { 95 } else { 90 };
    assert!(same * 100 >= total * need, "{same}/{total}");
    assert!(first * 100 >= rounds * 95, "first drafts {first}/{rounds}");
}

/// The WMMA sparse attention of the prefill (`pf_attn_q8.comp`, `PF_ATTN_WMMA=1`, Q8_0 cache only, not the
/// default: correct, not faster) against `attn_sparse` inside the same chunk pipeline. Only layers 0–3 run
/// (`PF_LAYERS=4`), so the state the chunks see is the same in both runs and the residual after layer 3
/// differs by that kernel alone: chunk 0 (growing cell counts, empty partial chunks) and the chunk at 2560
/// (every token past the first 2,052 has its own top-512 block selection).
#[test]
#[ignore = "needs the GPU"]
fn prefill_attn_wmma() {
    let c = setup(3072);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let set = |n: &str, on: bool| {
        // SAFETY: single-threaded test
        unsafe {
            if on {
                std::env::set_var(n, "1")
            } else {
                std::env::remove_var(n)
            }
        }
    };
    // SAFETY: single-threaded test
    // PF_ATTN_LAYERS=40: how the whole trunk amplifies the kernels' difference (printed, not asserted)
    let layers = std::env::var("PF_ATTN_LAYERS").unwrap_or("4".into());
    unsafe { std::env::set_var("PF_LAYERS", &layers) };
    let run = |q8: bool, wmma: bool| -> Vec<Vec<f32>> {
        set("KV_Q8", q8);
        set("PF_ATTN_WMMA", wmma);
        let mut dec = Decoder::new(
            &g,
            &dw,
            CTX,
            c.w.cfg.rms_eps,
            c.w.cfg.rope_freq_base as f32,
            false,
        )
        .unwrap();
        let mut rows = Vec::new();
        for ch in 0..6 {
            let pos = 512 * ch;
            dec.prefill(&c.ids[pos..pos + 512], pos as u32, &c.ples(pos, 512), false)
                .unwrap();
            if ch == 0 || ch == 5 {
                for t in 0..512 {
                    rows.push(dec.prefill_residual(t).unwrap());
                }
            }
        }
        dec.destroy();
        rows
    };
    for (what, q8, wmma) in [("pf_attn_q8 (WMMA), Q8_0 cache", true, true)] {
        let want = run(q8, false);
        let got = run(q8, wmma);
        for (name, r) in [("chunk at 0", 0..512), ("chunk at 2560", 512..1024)] {
            let mut e: Vec<(f64, usize)> = r
                .clone()
                .map(|i| {
                    assert!(
                        got[i].iter().all(|v| v.is_finite()),
                        "token {i}: not finite"
                    );
                    (rel_l2(&got[i], &want[i]), i - r.start)
                })
                .collect();
            e.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "{what}, {name}: residual after {layers} layers against attn_sparse: median {:.2e}, 99 % {:.2e}, worst {:.2e} (token {})",
                e[256].0, e[506].0, e[511].0, e[511].1
            );
            assert!(
                layers != "4" || (e[256].0 < 2e-6 && e[511].0 < 1e-3),
                "{what}, {name}"
            );
        }
    }
    for n in ["PF_LAYERS", "KV_Q8", "PF_ATTN_WMMA"] {
        set(n, false);
    }
}

/// Chunks of any size (TODO 7.7): a chunk runs padded to 64 tokens, and the padding must leave nothing
/// behind. 2,304 tokens (across the indexer boundary at 2,052) through chunks of 1,024 + 1,024 + 256 and
/// through 1,000 + 37 + 1 + 513 + 290 + 463, with MTP cells: `h_nextn` of every 7th token and of each
/// chunk's last token, then the logits and 2 drafts of 16 following positions (which read every state the
/// chunks left: caches, rings, GDN states, conv windows, PLE history, MTP cache) must be equal bit for bit.
///
/// `cargo test -p engine --release --test prefill prefill_pad -- --ignored --nocapture`  (also with KV_Q8=1)
#[test]
#[ignore = "needs the GPU"]
fn prefill_pad() {
    let (np, ns) = (2304usize, 16usize);
    let c = setup(np + ns);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    type Out = (Vec<(usize, Vec<u32>)>, Vec<(Vec<u32>, Vec<u32>)>);
    let run = |dec: &mut Decoder, chunks: &[usize]| -> Out {
        assert_eq!(chunks.iter().sum::<usize>(), np);
        dec.reset().unwrap();
        let (mut pos, mut rows) = (0usize, Vec::new());
        for &n in chunks {
            assert!(dec.prefill_fits(pos as u32, n as u32) && dec.prefill_ready(pos as u32));
            dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), true)
                .unwrap();
            for t in (0..n).filter(|t| (pos + t) % 7 == 0 || t + 1 == n) {
                let r = dec.prefill_residual(t as u32).unwrap();
                rows.push((pos + t, r.iter().map(|v| v.to_bits()).collect()));
            }
            pos += n;
        }
        let tail = (np..np + ns)
            .map(|pos| {
                let (d, _) = dec.draft(c.ids[pos], pos as u32, 2).unwrap();
                dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                    .unwrap();
                let l = dec.logits().unwrap();
                (
                    d.iter().map(|o| o.token).collect(),
                    l.iter().map(|v| v.to_bits()).collect(),
                )
            })
            .collect();
        (rows, tail)
    };
    let (rows_a, tail_a) = run(&mut dec, &[1024, 1024, 256]);
    // PAD_B=<sizes,…> PAD_REPS=<n>: other chunkings, repeated (the first failure of 2026-12-06 was
    // intermittent); PAD_A likewise for the reference chunking.
    let list = |name: &str, d: &[usize]| -> Vec<usize> {
        std::env::var(name).ok().map_or(d.to_vec(), |v| {
            v.split(',').map(|x| x.parse().unwrap()).collect()
        })
    };
    let b_chunks = list("PAD_B", &[1000, 37, 1, 513, 290, 463]);
    let reps = list("PAD_REPS", &[1])[0];
    if std::env::var("PAD_A").is_ok() || reps > 1 {
        let mut fails = 0;
        for rep in 0..reps {
            let (rows_x, tail_x) = if std::env::var("PAD_A").is_ok() {
                run(&mut dec, &list("PAD_A", &[]))
            } else {
                (rows_a.clone(), tail_a.clone())
            };
            let (rows_b, tail_b) = run(&mut dec, &b_chunks);
            let first = rows_x
                .iter()
                .filter_map(|(pos, a)| {
                    let (_, b) = rows_b.iter().find(|(p, _)| p == pos)?;
                    (a != b).then_some(*pos)
                })
                .min();
            let tails = tail_x.iter().zip(&tail_b).filter(|(a, b)| a != b).count();
            println!(
                "rep {rep}: first differing h_nextn {first:?}, tail positions differing {tails}"
            );
            fails += (first.is_some() || tails > 0) as usize;
        }
        println!("{fails} of {reps} repetitions differ");
        dec.destroy();
        dw.free(&g);
        assert_eq!(fails, 0);
        return;
    }
    let (rows_b, tail_b) = run(&mut dec, &b_chunks);
    let mut bad = 0usize;
    // the sampled positions differ where the chunk ends differ: compare the common ones
    let mut n_rows = 0usize;
    for (pos, a) in &rows_a {
        let Some((_, b)) = rows_b.iter().find(|(p, _)| p == pos) else {
            continue;
        };
        n_rows += 1;
        let d = a.iter().zip(b).filter(|(x, y)| x != y).count();
        if d > 0 {
            bad += 1;
            if bad <= 8 {
                println!("  h_nextn of token {pos}: {d} of 8192 values differ");
            }
        }
    }
    println!("h_nextn: {n_rows} tokens compared, {bad} differ");
    for (i, (a, b)) in tail_a.iter().zip(&tail_b).enumerate() {
        let d = a.1.iter().zip(&b.1).filter(|(x, y)| x != y).count();
        if d > 0 || a.0 != b.0 {
            bad += 1;
            println!(
                "  position {}: {d} logits differ, drafts {:?} / {:?}",
                np + i,
                a.0,
                b.0
            );
        }
    }
    println!("{ns} following positions: logits and drafts compared");
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// TODO 9.1: the engine against llama.cpp's CPU backend, teacher-forced on the first 3,072 tokens of
/// `long.txt`. `refs/q91/logits.bin` holds llama.cpp's logits of every position (`tools/tensor-dump -b 512`,
/// F16 KV). Two sets of 512 positions: short (64 … 575, fed by steps) and deep (2,560 … 3,071, after a
/// 2,560-token prefill; the indexer selects from 2,052). Thresholds fixed in TODO-history.md (9.1) before the first run:
/// mean KL(llama ‖ engine) ≤ 2e-2, top-1 ≥ 95 %, every disagreeing position has a llama.cpp margin < 0.5
/// logits, |Δ mean NLL of the true next token| ≤ 0.02 nats. Worst KL is printed, not gated.
///
/// `KV_Q8=1 cargo test -p engine --release --test prefill vs_llama -- --ignored --nocapture` = the serving
/// configuration; without `KV_Q8` the F16 cache (control).
#[test]
#[ignore = "needs the GPU"]
fn vs_llama() {
    use std::io::{Read, Seek, SeekFrom};
    const N: usize = 3072;
    let c = setup(N + 1);
    let vocab = c.w.cfg.vocab;
    // VS_REF: the reference dump under refs/ (q91 = llama.cpp CPU, F16 KV; q91vk = llama.cpp Vulkan with
    // the deployed route's Q8_0 KV)
    let dir = std::env::var("VS_REF").unwrap_or_else(|_| "q91".into());
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../refs/{dir}/logits.bin"));
    println!("reference: refs/{dir}/logits.bin");
    let mut f = std::fs::File::open(&path).expect("reference logits (tools/tensor-dump)");
    let mut head = [0u8; 48];
    f.read_exact(&mut head).unwrap();
    assert_eq!(&head[..4], b"TDMP");
    let ne = |i: usize| i64::from_le_bytes(head[16 + 8 * i..24 + 8 * i].try_into().unwrap());
    assert_eq!((ne(0), ne(1)), (vocab as i64, N as i64), "logits.bin shape");
    let mut llama = |pos: usize| -> Vec<f32> {
        let mut b = vec![0u8; vocab * 4];
        f.seek(SeekFrom::Start(48 + (pos * vocab * 4) as u64))
            .unwrap();
        f.read_exact(&mut b).unwrap();
        b.chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect()
    };
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let mut ok = true;
    for (name, first, prefill) in [("short", 64usize, false), ("deep", 2560, true)] {
        dec.reset().unwrap();
        let mut pos = 0;
        while pos < first {
            if prefill {
                let n = (first - pos).min(1024);
                dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), false)
                    .unwrap();
                pos += n;
            } else {
                dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
                pos += 1;
            }
        }
        let ns = 512;
        let (mut kl_sum, mut kl_max, mut same, mut bad_margin) = (0f64, 0f64, 0usize, 0f64);
        let (mut nll_l, mut nll_e) = (0f64, 0f64);
        let mut flips = Vec::new();
        for pos in first..first + ns {
            dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                .unwrap();
            let (pl, al, margin) = softmax_stats(&llama(pos));
            let (pe, ae, _) = softmax_stats(&dec.logits().unwrap());
            let kl: f64 = pl
                .iter()
                .zip(&pe)
                .filter(|(a, _)| **a > 0.0)
                .map(|(a, b)| a * (a / b.max(1e-300)).ln())
                .sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if al == ae {
                same += 1;
            } else {
                bad_margin = bad_margin.max(margin);
                flips.push(format!("{pos}: {margin:.3}"));
            }
            let next = c.ids[pos + 1] as usize;
            nll_l -= pl[next].max(1e-300).ln();
            nll_e -= pe[next].max(1e-300).ln();
        }
        let (kl_mean, dn) = (kl_sum / ns as f64, (nll_e - nll_l) / ns as f64);
        println!(
            "{name} (positions {first} … {}, {} K/V): KL mean {kl_mean:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns}; NLL llama.cpp {:.4} engine {:.4} (Δ {dn:+.4}); perplexity {:.3} / {:.3}",
            first + ns - 1,
            "q4_0",
            nll_l / ns as f64,
            nll_e / ns as f64,
            (nll_l / ns as f64).exp(),
            (nll_e / ns as f64).exp()
        );
        println!(
            "  top-1 differs at (position: llama.cpp top-2 margin): {}",
            flips.join(", ")
        );
        let pass = kl_mean <= 2e-2 && same * 100 >= ns * 95 && bad_margin < 0.5 && dn.abs() <= 0.02;
        println!("  {}", if pass { "PASS" } else { "FAIL" });
        ok &= pass;
    }
    dec.destroy();
    dw.free(&g);
    assert!(ok, "outside the thresholds of TODO 9.1");
}

/// TODO 9.1b: the engine's logits for the scored sets of `refs/q91b/sets.txt` (`tools/q91b/make-corpus.py`),
/// written next to llama.cpp's (`tools/q91b/refs.sh`) for `examples/q91b`, which compares any two systems.
/// Per set: positions 0 .. first by single steps or by prefill chunks (as a prompt is served), then the
/// scored positions by plain steps with the true tokens. Output: `refs/q91b/<corpus>/<sys>.<set>/logits.bin`
/// with `<sys>` = `eq8` (`KV_Q8=1`, the serving configuration) or `ef16`. `Q91B_SETS=a,b` picks sets.
///
/// `KV_Q8=1 cargo test -p engine --release --test prefill vs_llama_dump -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn vs_llama_dump() {
    use std::io::Write;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/q91b");
    let only: Option<Vec<String>> = std::env::var("Q91B_SETS")
        .ok()
        .map(|v| v.split(',').map(str::to_string).collect());
    let sets: Vec<(String, String, usize, usize, bool)> =
        std::fs::read_to_string(root.join("sets.txt"))
            .expect("refs/q91b/sets.txt (tools/q91b/make-corpus.py)")
            .lines()
            .map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                (
                    f[0].to_string(),
                    f[1].to_string(),
                    f[2].parse().unwrap(),
                    f[3].parse().unwrap(),
                    f[4] == "prefill",
                )
            })
            .filter(|s| only.as_ref().is_none_or(|o| o.contains(&s.0)))
            .collect();
    let mut c = setup(1);
    let vocab = c.w.cfg.vocab;
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let sys = std::env::var("Q91B_ENGINE_LABEL")
        .unwrap_or_else(|_| "eq4".into());
    assert!(!sys.is_empty() && sys.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
    let greedy = SampleParams::greedy();
    for (name, corpus, first, count, prefill) in sets {
        c.ids = std::fs::read_to_string(root.join(format!("{corpus}.tok")))
            .unwrap()
            .trim()
            .split(',')
            .map(|t| t.parse().unwrap())
            .collect();
        assert!(first + count < c.ids.len() + 1 && first + count <= c.ids.len());
        let t0 = std::time::Instant::now();
        dec.reset().unwrap();
        let mut pos = 0;
        while pos < first {
            if prefill {
                let n = (first - pos).min(engine::decode::pf_max() as usize);
                dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), false)
                    .unwrap();
                pos += n;
            } else {
                dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
                pos += 1;
            }
        }
        let dir = root.join(&corpus).join(format!("{sys}.{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut f = std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin")).unwrap());
        f.write_all(b"TDMP").unwrap();
        for v in [1u32, 0, 4] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for v in [vocab as i64, count as i64, 1, 1] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for pos in first..first + count {
            dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                .unwrap();
            for v in dec.logits().unwrap() {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
        std::fs::write(dir.join("from"), format!("{first}\n")).unwrap();
        println!(
            "{name}: {corpus} {first} … {} ({}) written as {sys} in {:.1} s",
            first + count - 1,
            if prefill {
                "after prefill"
            } else {
                "after steps"
            },
            t0.elapsed().as_secs_f64()
        );
    }
    dec.destroy();
    dw.free(&g);
}

/// The noise floor of [`vs_llama`]: llama.cpp's CPU backend (refs/q91) against its Vulkan backend
/// (refs/q91vk) on the same two sets of positions, same statistics. No GPU.
///
/// `cargo test -p engine --release --test prefill llama_cpu_vs_vulkan -- --ignored --nocapture`
#[test]
#[ignore = "needs refs/q91 and refs/q91vk"]
fn llama_cpu_vs_vulkan() {
    use std::io::{Read, Seek, SeekFrom};
    const N: usize = 3072;
    let c = setup(N + 1);
    let vocab = c.w.cfg.vocab;
    let open = |d: &str| {
        std::fs::File::open(
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../refs/{d}/logits.bin")),
        )
        .unwrap()
    };
    let (mut fa, mut fb) = (open("q91"), open("q91vk"));
    let read = |f: &mut std::fs::File, pos: usize| -> Vec<f32> {
        let mut b = vec![0u8; vocab * 4];
        f.seek(SeekFrom::Start(48 + (pos * vocab * 4) as u64))
            .unwrap();
        f.read_exact(&mut b).unwrap();
        b.chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect()
    };
    for (name, first) in [("short", 64usize), ("deep", 2560)] {
        let ns = 512;
        let (mut kl_sum, mut kl_max, mut same, mut bad) = (0f64, 0f64, 0usize, 0f64);
        let (mut na, mut nb) = (0f64, 0f64);
        for pos in first..first + ns {
            let (pa, aa, margin) = softmax_stats(&read(&mut fa, pos));
            let (pb, ab, _) = softmax_stats(&read(&mut fb, pos));
            let kl: f64 = pa
                .iter()
                .zip(&pb)
                .filter(|(a, _)| **a > 0.0)
                .map(|(a, b)| a * (a / b.max(1e-300)).ln())
                .sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if aa == ab {
                same += 1;
            } else {
                bad = bad.max(margin);
            }
            let next = c.ids[pos + 1] as usize;
            na -= pa[next].max(1e-300).ln();
            nb -= pb[next].max(1e-300).ln();
        }
        println!(
            "{name}: llama.cpp CPU vs Vulkan: KL mean {:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns} (largest CPU margin among the others {bad:.3}); NLL CPU {:.4} Vulkan {:.4} (Δ {:+.4})",
            kl_sum / ns as f64,
            na / ns as f64,
            nb / ns as f64,
            (nb - na) / ns as f64
        );
    }
}

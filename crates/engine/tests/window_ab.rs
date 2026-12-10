//! Window timing experiments (TODO K6): shape configs interleaved in one process, and the cost of every
//! kernel family per column count by ablation. GPU time of the whole window (timestamps at its start and
//! end only), ≈ 1.6K … 7K tokens of context (16 rounds), 65536 F16 K/V.
//! `cargo test -p engine --release --test window_ab -- --ignored --nocapture`
//!
//! 1. A/B: `ROUNDS` rounds; in each, every config in turn runs 1 + `N` windows of 1, 2, 3 and 4 columns
//!    on the prompt's next tokens (all accepted; the first window after a switch is not counted). Per
//!    config and column count: median over all windows, and the median over the rounds of (round median
//!    − base's round median) — the drift of the desktop and of the context depth is common to a round.
//!    Configs: base = the process's shapes; `w64` = `mvd_q5_k` at wave64; `shared` = the shared expert
//!    read (`MVR_DEDUP=1`). That is `AB_SET=k6`; the default
//!    set is TODO K5's: base = the process's shapes; `hc_xp` = the first forms of the fused mixer kernels
//!    (`HC_XP=1`); `rpg4` / `rpg5` = the new part A at 4 / 5 rows per workgroup (7 and 8 spill at 4 columns); `narrowA` / `narrowB` =
//!    `MV_NARROW` from 4 columns on with the lists in `AB_NARROW_A` / `AB_NARROW_B` (defaults below). All
//!    K5 configs give base's bits. `AB_SET=k5b` (K5's second run): base, `hc_xp`, `rpg3`, `narrowA`,
//!    `narrowB`, base being whatever `HC_DOWN_RPG` the process runs with.
//!    `AB_SET=k10` (TODO K10, run with base = byte table + Q4_K bytes, before `MVR_LUT=1` became the
//!    default): base; `old` = both routed decoders in their first forms (`MVR_LUT=0`, `MVR_Q4B=0`); `lut1` =
//!    the codebook in shared memory, one nibble per lookup; `lut` = only the byte table (`MVR_LUT=2`,
//!    `MVR_Q4B=0`); `q4b` = only the Q4_K byte conversion; `lut2` = byte table + Q4_K bytes (that run's
//!    base). All give base's bits. `AB_ROUNDS` = rounds.
//! 2. Ablation (`Decoder::set_skip`, as `examples/round_profile.rs`): windows behind the sequence that
//!    are never accepted, every family left out in turn; family cost = full − without it.

use engine::decode::Decoder;
use engine::hc::HcShape;
use engine::matvec::{Shapes, parse_rules};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::path::Path;

const CTX: u32 = 65536;
/// Rounds of the A/B (`AB_ROUNDS` overrides).
const ROUNDS: usize = 8;
const N: usize = 5;
const REPS: usize = 16;
const FAMILIES: [&str; 8] = [
    "mixers", "gdn", "attn", "ple", "routed", "shared", "head", "sampler",
];

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

#[test]
#[ignore = "needs the GPU"]
fn window_ab() {
    let mp = Path::new(env!("HOME")).join("fast-models/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf");
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text =
        std::fs::read_to_string(Path::new(env!("HOME")).join("bench-prompts/long.txt")).unwrap();
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(12000).collect();
    assert_eq!(ids.len(), 12000, "prompt too short");
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let ples = |q: usize, cols: usize| {
        let mut p = Vec::with_capacity(cols * 2048);
        for r in &rows[q..q + cols] {
            p.extend(model::ple::embedding(&w, r));
        }
        p
    };
    let mut pos = 0usize;
    // one accepted window on the next tokens; GPU µs when span timing is on
    let mut run = |dec: &mut Decoder, cols: usize| {
        let pl = ples(pos, cols);
        let (_, t) = dec
            .window(&ids[pos..pos + cols], pos as u32, &pl, &vec![greedy; cols])
            .unwrap();
        dec.accept(cols as u32);
        pos += cols;
        t.map_or(0.0, |t| t.total_us)
    };
    for _ in 0..400 {
        run(&mut dec, 4);
    }
    dec.set_span(true).unwrap();
    let base = dec.mv_shapes();
    let w64 = Some(64);
    let hc = dec.hc_shape();
    let k6: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        (
            "w64",
            Shapes {
                mvd_wave: w64,
                ..base
            },
            hc,
        ),
        (
            "shared",
            Shapes {
                dedup: true,
                ..base
            },
            hc,
        ),
    ];
    let narrow = |var: &str, default: &str| Shapes {
        narrow: parse_rules(&std::env::var(var).unwrap_or_else(|_| default.to_string())),
        narrow_cols: 4,
        ..base
    };
    let k5: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("hc_xp", base, HcShape { xp: true, ..hc }),
        ("rpg4", base, HcShape { down_rpg: 4, ..hc }),
        ("rpg5", base, HcShape { down_rpg: 5, ..hc }),
        (
            "narrowA",
            narrow("AB_NARROW_A", "q8_0/2048/8192=8x256,q8_0/2048/512=16x64"),
            hc,
        ),
        (
            "narrowB",
            narrow(
                "AB_NARROW_B",
                "q8_0/2048/8192=4x256,q8_0/2048/512=8x64,q8_0/512/2048=4x256",
            ),
            hc,
        ),
    ];
    // K5 second run: base = the process's mixer shape (run with HC_DOWN_RPG=4), 3 rows per workgroup
    let k5b: Vec<(&str, Shapes, HcShape)> = vec![
        k5[0],
        k5[1],
        ("rpg3", base, HcShape { down_rpg: 3, ..hc }),
        k5[4],
        k5[5],
    ];
    let mvr = |lut: u32, q4b: bool| Shapes {
        mvr_lut: lut,
        mvr_q4b: q4b,
        ..base
    };
    let k10: Vec<(&str, Shapes, HcShape)> = vec![
        ("base", base, hc),
        ("old", mvr(0, false), hc),
        ("lut1", mvr(1, true), hc),
        ("lut", mvr(2, false), hc),
        ("lut2", mvr(2, true), hc),
        ("q4b", mvr(0, true), hc),
    ];
    let configs = match std::env::var("AB_SET").as_deref() {
        Ok("k10") => k10,
        Ok("k6") => k6,
        Ok("k5b") => k5b,
        _ => k5,
    };
    let rounds: usize =
        std::env::var("AB_ROUNDS").map_or(ROUNDS, |v| v.parse().expect("AB_ROUNDS"));
    let n_cfg = configs.len();
    // t[config][cols - 1][round] = that round's windows
    let mut t = vec![vec![vec![Vec::new(); rounds]; 4]; n_cfg];
    for round in 0..rounds {
        // the context grows by 60 tokens per config: every other round runs them in reverse order
        let mut order: Vec<usize> = (0..n_cfg).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for ci in order {
            dec.set_mv_shapes(configs[ci].1).unwrap();
            dec.set_hc_shape(configs[ci].2).unwrap();
            for cols in 1..=4usize {
                run(&mut dec, cols);
                for _ in 0..N {
                    t[ci][cols - 1][round].push(run(&mut dec, cols));
                }
            }
        }
    }
    dec.set_mv_shapes(base).unwrap();
    dec.set_hc_shape(hc).unwrap();
    println!(
        "A/B, GPU µs per window: median of {} windows; (median over {rounds} rounds of the difference to base in the same round)",
        rounds * N
    );
    println!(
        "config        1 col            2 col            3 col            4 col            4th column"
    );
    for ci in 0..n_cfg {
        let mut line = format!("AB {:<8}", configs[ci].0);
        let mut med = [0f64; 4];
        for c in 0..4 {
            med[c] = median(t[ci][c].concat());
            let d: Vec<f64> = (0..rounds)
                .map(|r| median(t[ci][c][r].clone()) - median(t[0][c][r].clone()))
                .collect();
            line += &format!("  {:7.0} ({:+5.0})", med[c], median(d));
        }
        println!("{line}  {:7.0}", med[3] - med[2]);
    }
    println!("context at the end of the A/B: {pos} tokens");

    // 2. ablation
    dec.flush().unwrap();
    let all = FAMILIES.join(",");
    let skips: Vec<(&str, &str)> = [("full", "")]
        .into_iter()
        .chain(FAMILIES.iter().map(|f| (*f, *f)))
        .chain([("all", all.as_str())])
        .collect();
    let mut cost = vec![[0f64; 4]; skips.len()];
    for cols in 1..=4usize {
        let mut v: Vec<Vec<f64>> = vec![Vec::new(); skips.len()];
        for i in 0..REPS {
            let q = pos - 4 * (i + 1);
            let pl = ples(q, cols);
            for (j, (_, skip)) in skips.iter().enumerate() {
                dec.set_skip(skip).unwrap();
                let (_, tm) = dec
                    .window(&ids[q..q + cols], q as u32, &pl, &vec![greedy; cols])
                    .unwrap();
                dec.accept(0);
                v[j].push(tm.unwrap().total_us);
            }
        }
        for (j, v) in v.into_iter().enumerate() {
            cost[j][cols - 1] = median(v);
        }
    }
    dec.set_skip("").unwrap();
    println!(
        "ablation, GPU µs per window (median of {REPS}): family = full − window without it; `all` = what stays with every family out"
    );
    println!("family        1 col    2 col    3 col    4 col   2nd col  3rd col  4th col");
    for (j, (name, _)) in skips.iter().enumerate() {
        let c: [f64; 4] = std::array::from_fn(|i| {
            if j == 0 || *name == "all" {
                cost[j][i]
            } else {
                cost[0][i] - cost[j][i]
            }
        });
        println!(
            "ABL {name:<8} {:7.0}  {:7.0}  {:7.0}  {:7.0}   {:7.0}  {:7.0}  {:7.0}",
            c[0],
            c[1],
            c[2],
            c[3],
            c[1] - c[0],
            c[2] - c[1],
            c[3] - c[2]
        );
    }
    dec.destroy();
    dw.free(&g);
}

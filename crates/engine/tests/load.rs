//! Weight placement (CPU) and the full upload + verification on the GPU (ignored by default:
//! `cargo test -p engine --release --test load -- --ignored --nocapture`).

use engine::weights::{load, plan, verify};
use gguf::Model;
use gpu::{ARENA_MAX, Gpu, Heap, gib};
use std::path::Path;

fn model() -> Model {
    let default =
        Path::new(env!("HOME")).join("fast-models/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf");
    Model::open(std::env::var_os("AMD_ENGINE_MODEL").map_or(default, Into::into)).unwrap()
}

#[test]
fn placement_plan() {
    let m = model();
    let p = plan(&m);
    // 911 shard-1 tensors, all placed; the shard-2 PLE table is not
    assert_eq!(p.placements.len(), 911);
    assert!(
        p.placements
            .iter()
            .all(|pl| m.tensors()[pl.tensor].shard == 0)
    );
    let bar: Vec<_> = p
        .placements
        .iter()
        .filter(|pl| pl.heap == Heap::Bar)
        .collect();
    assert_eq!(bar.len(), 1);
    assert_eq!(m.tensors()[bar[0].tensor].name, "token_embd.weight");
    for a in &p.arenas {
        assert!(a.1 <= ARENA_MAX && a.1 % 256 == 0);
    }
    // no overlaps inside an arena
    let mut by_arena: Vec<Vec<(u64, u64)>> = vec![Vec::new(); p.arenas.len()];
    for pl in &p.placements {
        assert_eq!(pl.offset % 256, 0);
        by_arena[pl.arena].push((pl.offset, pl.offset + pl.bytes));
    }
    for v in &mut by_arena {
        v.sort();
        for w in v.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
    }
    let file: u64 = m
        .tensors()
        .iter()
        .filter(|t| t.shard == 0)
        .map(|t| t.n_bytes())
        .sum();
    let placed = p.bytes(Heap::Device) + p.bytes(Heap::Bar);
    println!(
        "arenas {}  device {:.3} GiB  bar {:.3} GiB  padding {} KiB",
        p.arenas.len(),
        gib(p.bytes(Heap::Device)),
        gib(p.bytes(Heap::Bar)),
        (placed - file) / 1024
    );
    assert!(placed - file < 1 << 20, "alignment waste too large");
}

#[test]
#[ignore = "needs the GPU"]
fn upload_and_verify_all() {
    let m = model();
    let g = Gpu::new().unwrap();
    let (w, r) = load(&g, &m, 1 << 30).unwrap();
    println!(
        "loaded {} tensors in {} arenas: device {:.3} GiB, bar {:.3} GiB in {:.2} s = {:.2} GB/s",
        r.tensors,
        r.arenas,
        gib(r.device_bytes),
        gib(r.bar_bytes),
        r.upload_s,
        (r.device_bytes + r.bar_bytes) as f64 / r.upload_s / 1e9
    );
    let b = g.budget(Heap::Device).unwrap();
    println!(
        "heap 0 after load: usage {:.3} GiB, free {:.3} GiB",
        gib(b.usage),
        gib(b.free())
    );
    let v = verify(&g, &m, &w).unwrap();
    println!(
        "verified {} tensors, {:.3} GiB: GPU hash {:.3} s ({:.0} GB/s), CPU hash {:.2} s, mismatches {:?}",
        v.checked,
        gib(v.bytes),
        v.gpu_s,
        v.bytes as f64 / v.gpu_s / 1e9,
        v.cpu_s,
        v.mismatches
    );
    assert!(v.mismatches.is_empty());
    let t = w.get("blk.0.ffn_down_exps.weight").unwrap();
    assert_eq!(t.addr % 256, 0);
    w.free(&g);
}

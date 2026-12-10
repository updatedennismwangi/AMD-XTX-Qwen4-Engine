//! Weight placement and upload (TODO 4.3, `research/05-memory-plan.md` §2).
//!
//! - Every shard-1 tensor goes to the device in the file's native block format, in file order
//!   (which keeps each layer's tensors together), packed into arenas of ≤ 2 GiB, 256-byte aligned.
//! - `token_embd.weight` goes to the BAR heap (device memory, read by the MTP draft chain) when that heap
//!   has room, else to the device heap.
//! - The PLE n-gram table (shard 2) stays on the host (mmap).
//! - [`verify`] hashes every tensor on the GPU and compares with the same hash of the mmapped file.

use gguf::{GgmlType, Model};
use gpu::{ALIGN, ARENA_MAX, Arena, Args, Gpu, Heap, Result, Staging, kernels};
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

/// Tensors that never go to the GPU.
pub const HOST_ONLY: &[&str] = &["per_layer_token_embd.weight"];
/// Tensors placed in the BAR heap.
pub const BAR: &[&str] = &["token_embd.weight"];
/// BAR bytes that must stay free after the weights for [`load`] to use that heap.
const BAR_KEEP: u64 = 64 << 20;

#[derive(Clone, Debug)]
pub struct Placement {
    /// Index into `Model::tensors()`.
    pub tensor: usize,
    pub heap: Heap,
    /// Index into the arena list of that heap's plan.
    pub arena: usize,
    pub offset: u64,
    pub bytes: u64,
}

/// Arena sizes and tensor placements; pure function of the tensor directory.
#[derive(Clone, Debug)]
pub struct Plan {
    pub placements: Vec<Placement>,
    /// (heap, size) per arena, sizes rounded up to [`ALIGN`].
    pub arenas: Vec<(Heap, u64)>,
}

impl Plan {
    pub fn bytes(&self, heap: Heap) -> u64 {
        self.arenas
            .iter()
            .filter(|a| a.0 == heap)
            .map(|a| a.1)
            .sum()
    }
}

pub fn plan(model: &Model) -> Plan {
    plan_with(model, true)
}

/// [`plan`]; with `bar` false the [`BAR`] tensors go to the device heap as well (no kernel or host code
/// depends on where a weight lives: the 1 GiB window is shared with the desktop and can be full).
pub fn plan_with(model: &Model, bar: bool) -> Plan {
    let ts = model.tensors();
    let mut order: Vec<usize> = (0..ts.len())
        .filter(|&i| ts[i].shard == 0 && !HOST_ONLY.contains(&ts[i].name.as_str()))
        .collect();
    order.sort_by_key(|&i| ts[i].offset);
    let mut arenas: Vec<(Heap, u64)> = Vec::new();
    let mut placements = Vec::new();
    for heap in [Heap::Device, Heap::Bar] {
        let mut cur: Option<usize> = None;
        for &i in &order {
            let t = &ts[i];
            let h = if bar && BAR.contains(&t.name.as_str()) {
                Heap::Bar
            } else {
                Heap::Device
            };
            if h != heap {
                continue;
            }
            let bytes = t.n_bytes();
            assert!(bytes <= ARENA_MAX, "{} does not fit one arena", t.name);
            let a = match cur {
                Some(a) if arenas[a].1.next_multiple_of(ALIGN) + bytes <= ARENA_MAX => a,
                _ => {
                    arenas.push((heap, 0));
                    arenas.len() - 1
                }
            };
            cur = Some(a);
            let offset = arenas[a].1.next_multiple_of(ALIGN);
            arenas[a].1 = offset + bytes;
            placements.push(Placement {
                tensor: i,
                heap,
                arena: a,
                offset,
                bytes,
            });
        }
    }
    for a in &mut arenas {
        a.1 = a.1.next_multiple_of(ALIGN);
    }
    Plan { placements, arenas }
}

/// A tensor resident on the GPU.
#[derive(Clone, Debug)]
pub struct DeviceTensor {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    pub bytes: u64,
    pub heap: Heap,
    pub arena: usize,
    pub offset: u64,
    /// Device address of the first byte.
    pub addr: u64,
}

pub struct DeviceWeights {
    pub arenas: Vec<Arena>,
    pub tensors: Vec<DeviceTensor>,
    index: HashMap<String, usize>,
}

impl DeviceWeights {
    pub fn get(&self, name: &str) -> Option<&DeviceTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
    pub fn free(self, gpu: &Gpu) {
        for a in self.arenas {
            gpu.free(a.buffer);
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadReport {
    pub device_bytes: u64,
    pub bar_bytes: u64,
    pub tensors: usize,
    pub arenas: usize,
    /// Wall time of allocation + upload (until the last copy landed).
    pub upload_s: f64,
    /// Seconds spent reading the host-only tensors into the page cache before the upload; 0 when
    /// [`load`] left that to its background thread.
    pub host_read_s: f64,
    /// Bytes of host-only tensors read by [`load_sync`].
    pub host_bytes: u64,
}

/// Allocates the arenas of [`plan`] and uploads every tensor. Fails before allocating anything if
/// either heap's budget lacks `reserve` bytes of headroom on top of the weights.
pub fn load(gpu: &Gpu, model: &Model, reserve: u64) -> Result<(DeviceWeights, LoadReport)> {
    load_inner(gpu, model, reserve, false)
}

/// [`load`] for the server: reads every host-only tensor into the page cache **on this thread** and
/// only then uploads the weights. The caller pins the table before serving (`Model::lock`). From a
/// cold cache this adds one sequential pass over the table to the load time, but a request never
/// faults a PLE row in from disk.
pub fn load_sync(gpu: &Gpu, model: &Model, reserve: u64) -> Result<(DeviceWeights, LoadReport)> {
    load_inner(gpu, model, reserve, true)
}

fn load_inner(
    gpu: &Gpu,
    model: &Model,
    reserve: u64,
    sync_host: bool,
) -> Result<(DeviceWeights, LoadReport)> {
    let mut host_read_s = 0.0;
    let mut host_bytes = 0;
    if sync_host {
        let t0 = Instant::now();
        for t in model.tensors() {
            if HOST_ONLY.contains(&t.name.as_str()) {
                host_bytes += t.n_bytes();
                model
                    .prefetch_sync(t)
                    .map_err(|e| gpu::Error::Io(format!("{}: {e}", t.name)))?;
            }
        }
        host_read_s = t0.elapsed().as_secs_f64();
        if host_bytes > 0 {
            let gib = host_bytes as f64 / (1u64 << 30) as f64;
            eprintln!(
                "engine: n-gram table read {gib:.2} GiB into RAM in {host_read_s:.2} s ({:.2} GiB/s)",
                gib / host_read_s.max(1e-9)
            );
        }
    } else {
        // The n-gram table is read by row on the host for every token; from a cold page cache that is
        // one disk read per row (0.4–0.7 ms per token measured 2026-12-06 with 1.7 of 10.7 GiB cached,
        // against 0.02 ms warm). Read the whole table into the page cache in the background.
        for t in model.tensors() {
            if HOST_ONLY.contains(&t.name.as_str()) {
                model.prefetch(t);
            }
        }
    }
    let (dw, mut report) = load_planned(gpu, model, reserve)?;
    report.host_read_s = host_read_s;
    report.host_bytes = host_bytes;
    Ok((dw, report))
}

/// Fills `out` with a tensor's bytes from `at` by file reads on [`gguf::READ_LANES`] parallel streams
/// (not through the mmap: see [`Model::read_at`]).
fn read(model: &Model, t: &gguf::TensorInfo, at: u64, out: &mut [u8]) -> Result<()> {
    let part = out.len().div_ceil(gguf::READ_LANES).max(1 << 20);
    out.par_chunks_mut(part)
        .enumerate()
        .try_for_each(|(k, c)| model.read_at(t, at + (k * part) as u64, c, k))
        .map_err(|e| gpu::Error::Io(format!("{}: {e}", t.name)))
}

fn load_planned(gpu: &Gpu, model: &Model, reserve: u64) -> Result<(DeviceWeights, LoadReport)> {
    let mut p = plan(model);
    // The BAR heap also holds the step and prefill input buffers: keep BAR_KEEP free for them, else place
    // everything in the device heap.
    if gpu
        .check_budget(Heap::Bar, p.bytes(Heap::Bar), BAR_KEEP)
        .is_err()
    {
        p = plan_with(model, false);
    }
    gpu.check_budget(Heap::Device, p.bytes(Heap::Device), reserve)?;
    let t0 = Instant::now();
    let mut arenas = Vec::with_capacity(p.arenas.len());
    for &(heap, size) in &p.arenas {
        match gpu.arena(heap, size) {
            Ok(a) => arenas.push(a),
            Err(e) => {
                for a in arenas {
                    gpu.free(a.buffer);
                }
                return Err(e);
            }
        }
    }
    let mut st = Staging::new(gpu, 64 << 20)?;
    // `LOAD_MMAP=1`: copy from the mapping as before 2026-12-08, for the A/B of the two paths.
    let mmap = std::env::var_os("LOAD_MMAP").is_some();
    let ts = model.tensors();
    let mut tensors = Vec::with_capacity(p.placements.len());
    let mut index = HashMap::new();
    for pl in &p.placements {
        let t = &ts[pl.tensor];
        let a = &mut arenas[pl.arena];
        if mmap {
            st.upload(gpu, &a.buffer, pl.offset, model.data(t))?;
        } else {
            st.upload_with(gpu, &a.buffer, pl.offset, t.n_bytes(), |at, out| {
                read(model, t, at, out)
            })?;
        }
        a.used = a.used.max(pl.offset + pl.bytes);
        index.insert(t.name.clone(), tensors.len());
        tensors.push(DeviceTensor {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
            bytes: pl.bytes,
            heap: pl.heap,
            arena: pl.arena,
            offset: pl.offset,
            addr: a.buffer.addr + pl.offset,
        });
    }
    st.flush(gpu)?;
    st.destroy(gpu);
    let report = LoadReport {
        device_bytes: p.bytes(Heap::Device),
        bar_bytes: p.bytes(Heap::Bar),
        tensors: tensors.len(),
        arenas: arenas.len(),
        upload_s: t0.elapsed().as_secs_f64(),
        host_read_s: 0.0,
        host_bytes: 0,
    };
    Ok((
        DeviceWeights {
            arenas,
            tensors,
            index,
        },
        report,
    ))
}

/// Order-independent hash of a byte range; identical to `kernels/checksum.comp`.
pub fn cpu_hash(bytes: &[u8]) -> [u32; 2] {
    let (mut a, mut b) = (0u32, 0u32);
    let mut i = 0u32;
    let mut it = bytes.chunks_exact(4);
    for w in &mut it {
        let w = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        a = a.wrapping_add(w.wrapping_mul(i.wrapping_mul(0x9E37_79B1) | 1));
        b = b.wrapping_add(w ^ i.wrapping_mul(0x85EB_CA77));
        i = i.wrapping_add(1);
    }
    let r = it.remainder();
    if !r.is_empty() {
        let mut t = [0u8; 4];
        t[..r.len()].copy_from_slice(r);
        let w = u32::from_le_bytes(t);
        a = a.wrapping_add(w.wrapping_mul(i.wrapping_mul(0x9E37_79B1) | 1));
        b = b.wrapping_add(w ^ i.wrapping_mul(0x85EB_CA77));
    }
    [a, b]
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HashArgs {
    src: u64,
    dst: u64,
    nbytes: u32,
    slot: u32,
}
unsafe impl Args for HashArgs {}

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub checked: usize,
    pub bytes: u64,
    /// Names of tensors whose device hash differs from the file.
    pub mismatches: Vec<String>,
    pub gpu_s: f64,
    pub cpu_s: f64,
}

/// Hashes every resident tensor on the GPU and compares with the mmapped file.
pub fn verify(gpu: &Gpu, model: &Model, w: &DeviceWeights) -> Result<VerifyReport> {
    let n = w.tensors.len();
    let out = gpu.buffer(Heap::Bar, (n * 8) as u64)?;
    let k = gpu.kernel("checksum", kernels::CHECKSUM, 32, &[])?;
    let t0 = Instant::now();
    let r = gpu.once(|r| {
        r.fill(&out, 0, (n * 8) as u64, 0);
        r.barrier();
        for (slot, t) in w.tensors.iter().enumerate() {
            let words = t.bytes.div_ceil(4) as u32;
            let groups = words.div_ceil(256).min(96 * 8);
            r.dispatch(
                &k,
                [groups, 1, 1],
                &HashArgs {
                    src: t.addr,
                    dst: out.addr,
                    nbytes: t.bytes as u32,
                    slot: slot as u32,
                },
            );
        }
        r.barrier_host();
    });
    let gpu_s = t0.elapsed().as_secs_f64();
    let mut got = vec![0u8; n * 8];
    let r = r.and_then(|_| gpu.download(&out, 0, &mut got));
    gpu.destroy_kernel(k);
    gpu.free(out);
    r?;
    let t1 = Instant::now();
    let want: Vec<[u32; 2]> = w
        .tensors
        .par_iter()
        .map(|t| cpu_hash(model.data(model.tensor(&t.name).expect("tensor"))))
        .collect();
    let cpu_s = t1.elapsed().as_secs_f64();
    let mut mismatches = Vec::new();
    for (i, t) in w.tensors.iter().enumerate() {
        let g = [
            u32::from_le_bytes(got[8 * i..8 * i + 4].try_into().unwrap()),
            u32::from_le_bytes(got[8 * i + 4..8 * i + 8].try_into().unwrap()),
        ];
        if g != want[i] {
            mismatches.push(t.name.clone());
        }
    }
    Ok(VerifyReport {
        checked: n,
        bytes: w.tensors.iter().map(|t| t.bytes).sum(),
        mismatches,
        gpu_s,
        cpu_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_tail_and_order() {
        assert_eq!(cpu_hash(&[]), [0, 0]);
        // a 5-byte input equals the 8-byte input with three zero bytes appended
        assert_eq!(
            cpu_hash(&[1, 2, 3, 4, 5]),
            cpu_hash(&[1, 2, 3, 4, 5, 0, 0, 0])
        );
        assert_ne!(
            cpu_hash(&[1, 2, 3, 4, 5, 6, 7, 8]),
            cpu_hash(&[5, 6, 7, 8, 1, 2, 3, 4])
        );
    }
}

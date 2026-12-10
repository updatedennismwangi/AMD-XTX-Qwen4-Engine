//! Chunked prefill (TODO 7.1–7.4): run a batch of prompt tokens through the trunk layer by layer.
//!
//! Dense projections run as f16 GEMMs ([`crate::gemm`]) — a different number format from the decode step,
//! so the result is close to, not equal to, token-by-token decoding (gate: `--test prefill`). Everything
//! else keeps the step's formulas in f32: the per-token kernels of the verify window run with grid y =
//! token, and the sequential parts (GDN delta rule, conv windows, PLE history) run over the chunk in order
//! and advance the state directly (a chunk is always part of the sequence; there is nothing to reject).
//!
//! Per-token buffers are token-major f32, as in the verify window; inputs of a GEMM also exist as f16 tiles.
//! Routed expert GEMMs group the tokens by expert and dequantize weights in shared memory.
//!
//! The command buffer is recorded for every chunk (≈ 1,500 dispatches): grids that depend on the position
//! (indexer scores) are sized for the chunk instead of the whole context.

use super::*;
use crate::attn::{CHUNK, N_CHUNKS, PrepArgs, ScoreArgs, SparseArgs, TOP_BLOCKS};
use crate::gdn::{GdnState, NormArgs as GnormArgs};
use crate::gemm::{self, Gemm};
use crate::moe::{CombineArgs as MoeCombineArgs, FF, N_USED, RouteArgs, SwigluArgs};

mod run;

mod layout;
use layout::*;
mod attn;
mod build;
pub use build::PrefillPlan;
mod gdn;
mod image;
mod mixer;
mod moe;
mod mtp;
mod ple;

/// Hard limit on the configured prefill chunk size.
pub const PF_MAX: u32 = 2048;

/// Largest chunk of this process. `PF_MAX_TOK` sets a multiple of 64 up to [`PF_MAX`].
/// The default fits the serving configuration beside the desktop.
pub fn pf_max() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let n = std::env::var("PF_MAX_TOK")
            .ok()
            .map_or(1024u32, |v| v.parse().expect("PF_MAX_TOK"));
        assert!(
            n.is_multiple_of(64) && (64..=PF_MAX).contains(&n),
            "PF_MAX_TOK = {n}"
        );
        n
    })
}
/// Number format of the prefill products (TODO F7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillFormat {
    /// Operands in two f16 parts (about 22 bits): two or three products per multiply.
    Split,
    /// Dense products on single f16 operands, routed experts in two products.
    Dense,
    /// Single f16 operands everywhere: one product per multiply.
    F16,
}

impl PrefillFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "0" | "split" => Some(Self::Split),
            "dense" => Some(Self::Dense),
            "1" | "f16" => Some(Self::F16),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Dense => "dense",
            Self::F16 => "f16",
        }
    }
}

static PF_FORMAT: std::sync::OnceLock<PrefillFormat> = std::sync::OnceLock::new();

/// Sets this process's format where `PF_F16` does not name one; before the first use, once.
pub fn set_prefill_format(f: PrefillFormat) {
    PF_FORMAT.set(f).expect("the prefill format is already set");
}

/// The format of this process: `PF_F16` (`0` / `split`, `dense`, `1` / `f16`), else what
/// [`set_prefill_format`] gave (the server: `f16`), else split (tests, gates, benchmarks).
pub fn prefill_format() -> PrefillFormat {
    match std::env::var("PF_F16") {
        Ok(v) => PrefillFormat::parse(&v).unwrap_or_else(|| panic!("PF_F16 = {v}")),
        Err(_) => PF_FORMAT.get().copied().unwrap_or(PrefillFormat::Split),
    }
}

/// Attention columns scored / attended per round (bounds the per-column scratch: scores, partial sums).
const ATT_ROUND: u32 = 64;
/// Bytes of one half of the decoded-weight scratch (largest set: GDN qkvz + beta/alpha).
const W_BYTES: u64 = 49 << 20;
/// `pstep` layout: word 0 = position of token 0, words 1.. = token ids; from byte `PS_ROUND` one position
/// word per attention round (16 bytes apart).
const PS_ROUND: u64 = (4 * (1 + PF_MAX as u64)).next_multiple_of(16);
/// Largest chunk of the exact mode (`PF_EXACT=1`).
const EXACT_MAX: u32 = 64;
/// MTP fills its own cache in tiles after the trunk has finished the outer chunk.
const MTP_TILE: u32 = 1024;

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct $name { $($f: $t),* }
        unsafe impl Args for $name {}
    };
}
args!(PreArgs {
    res: u64,
    outv: u64,
    inj: u64,
    gamma: u64,
    res_out: u64,
    xn: u64,
    scale: u64,
    xn32: u64,
    xn_lo: u64,
    eps: f32,
    pad: u32
});
args!(MidArgs {
    li: u64,
    lo: u64,
    inj: u64,
    lo32: u64,
    lo_lo: u64,
    stride: u32,
    nseg: u32,
    seg: u32,
    pad: u32
});
args!(PostArgs {
    res: u64,
    scale: u64,
    gamma: u64,
    g: u64,
    mixed: u64,
    mixed16: u64,
    mixed_lo: u64
});
args!(UpMixArgs {
    a: u64,
    b: u64,
    res: u64,
    scale: u64,
    gamma: u64,
    mixed: u64,
    mixed16: u64,
    n: u32,
    n_pad: u32
});
args!(ExpGuArgs {
    wg: u64,
    wu: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    h: u64,
    row_bytes: u32,
    k: u32,
    rows: u32,
    pad: u32
});
args!(CombArgs {
    res: u64,
    outv: u64,
    inj: u64
});
args!(ConvArgs {
    qkv: u64,
    w: u64,
    win: u64,
    outv: u64,
    eps: f32,
    stride: u32
});
args!(DeltaArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32
});
args!(PleMixArgs {
    key: u64,
    value: u64,
    res: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    vs: u64,
    xs: u64,
    eps: f32,
    pad: u32
});
args!(PleConvArgs {
    xs: u64,
    vs: u64,
    cw: u64,
    res: u64
});
args!(SortArgs {
    ids: u64,
    pair_of_slot: u64,
    slot_of_pair: u64,
    items: u64,
    slots: u32,
    max_pairs: u32,
    max_items: u32,
    pad: u32
});
args!(GatherArgs {
    x: u64,
    slot_of_pair: u64,
    dst: u64,
    lo: u64,
    stride: u32,
    pairs: u32,
    kg: u32,
    pad: u32
});
args!(ExpArgs {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64
});
args!(ExpIArgs {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64,
    s: u64
});
args!(DqIArgs {
    w: u64,
    dst: u64,
    par: u64,
    row_bytes: u32,
    rows: u32,
    rows_pad: u32,
    kg: u32,
    r: u32,
    pad: u32
});
args!(MulIArgs {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
    par: u64,
    b_lo: u64,
    s: u64
});
args!(SubsumArgs {
    x: u64,
    dst: u64,
    stride: u32,
    pairs: u32,
    nb: u32,
    pad: u32
});
args!(MtpInArgs {
    tok: u64,
    emb: u64,
    enorm: u64,
    hnorm: u64,
    h: u64,
    cat: u64,
    eps: f32,
    pad: u32,
    first_h: u64,
    cat_lo: u64
});

/// Scratch addresses. The sublayer families share one region (only one of them is alive at a time).
struct Addrs {
    res: u64,
    xn16: u64,
    scale: u64,
    li: u64,
    lo16: u64,
    g: u64,
    mixed: u64,
    mixed16: u64,
    inj: [u64; 2],
    out: u64,
    wd: u64,
    wu: u64,
    wbig: u64,
    fam: u64,
    fam_bytes: u64,
    /// Exact mode only: f32 copies of the mixer's GEMM inputs for up to [`EXACT_MAX`] tokens.
    xn32: u64,
    lo32: u64,
    /// Lo parts of the f16 tiles (split GEMM).
    xn16_lo: u64,
    lo16_lo: u64,
    mixed16_lo: u64,
    /// f32[8192]: hidden row of the position before the chunk (MTP pass).
    hc: u64,
    /// f16[token][16][16]: sub-block means of a dense product's input (`pf_subsum`, K ≤ 4096).
    dsum: u64,
}

pub(super) struct Prefill {
    gemm: Gemm,
    pre: Kernel,
    mid: Kernel,
    post: Kernel,
    /// The mixer's up product and `post` in one kernel (`pf_hc_upmix.comp`, TODO F14) with its shape —
    /// waves per workgroup, token tiles and element tiles per wave, grid x along the elements:
    /// `PF_HC_FUSE=WG.TN.TI.XI` (`WG.TN` = TI 1, XI 0), single f16 only; `None` = the two kernels.
    upmix: Option<(Kernel, [u32; 4])>,
    /// Gate + up + SwiGLU of the routed experts in one kernel (`gemm_expgu_iq*.comp`, TODO F13):
    /// the default with single f16 where gate and up share an IQ2/IQ3 type; `PF_EXP_GU=0`, split or
    /// exact mode = two products and `swiglu_pack16`. Keyed by the weight type shared by gate and up.
    exp_gu: Vec<(GgmlType, Kernel)>,
    comb: Kernel,
    conv: Kernel,
    delta: Kernel,
    ple_mix: Kernel,
    ple_conv: Kernel,
    mtp_in_batch: Option<Kernel>,
    sort: Kernel,
    gather: Kernel,
    /// The indexer scores of a round as one WMMA product (`pf_attn_score.comp`, TODO F6) with split
    /// queries (the default: the gates read the same as with `attn_score`) or single-f16 queries
    /// (`PF_ATTN_SCORE=f16`: misses `prefill_vs_steps`); `None` (`PF_ATTN_SCORE=0`, exact mode) = the
    /// step's `attn_score`, a grid row per column.
    score_mm: Option<bool>,
    /// Expert GEMM by weight type.
    exp: Vec<(GgmlType, Kernel)>,
    /// The same kernels without the lo products, for `PF_SINGLE=exp_gu` / `exp_down` (TODO F18).
    exp1: Vec<(GgmlType, Kernel)>,
    /// Routed experts with exact weights in two products (TODO X1), the default with split operands;
    /// `None` (`PF_INT2=0`, or `PF_F16=1`) = the three split products / one f16 product of `exp`.
    exp_int: Option<ExpInt>,
    /// Dense Q5_K products of the families that ask for it take `exp_int`'s two-product kernels
    /// (`PF_INT2_OFF=dense` turns it off).
    dense2: bool,
    /// `PF_MOE_MV=1` or exact mode: routed experts through the f32 mat-vec.
    moe_mv: bool,
    /// The routed experts' inputs have lo tiles, and the scratch is laid out for split operands. Differs
    /// from `gemm.split` only with `PF_F16=dense`.
    exp_split: bool,
    pub(super) buf: Buffer,
    /// Debug (`PF_EXACT=1`): every GEMM runs as exact f32 mat-vecs (4 tokens per dispatch) instead, so
    /// the chunk differs from token-by-token decoding only by the order of f32 sums.
    exact: bool,
    /// Position and token ids (BAR).
    pstep: Buffer,
    /// f32[PF_MAX][2048] host-gathered PLE embeddings (BAR).
    ple_emb: Buffer,
    a: Addrs,
    /// Image cells (TODO V6): built with the first image chunk; `img_on` = the chunk being recorded has some.
    img: Option<image::PfImg>,
    img_on: bool,
}

/// Kernels of the two-product expert GEMMs.
struct ExpInt {
    /// Q4_K (down): integers per super-block and a min term (`inc/gemm_expi.glsl`).
    q4_k: Kernel,
    /// Sub-block sums for the min term (`pf_subsum.comp`).
    subsum: Kernel,
    /// Dense Q5_K products: integer tiles with their scales (`dqi_q5_k.comp`) and the two-product GEMM
    /// (`gemm_f16i.comp`) for the wave tiles of [`DENSE_TILES`].
    dq5: Kernel,
    mul5: [Kernel; 3],
}
/// Wave tiles [`gemm::wave_tile`] can give a split product.
const DENSE_TILES: [(u32, u32); 3] = [(2, 4), (2, 2), (1, 1)];

/// One product of a chunk: weights (type, address, K, rows), their decoded tiles `wt`, the input as f16
/// tiles `x16` and as f32 `x32` (`xs` floats per token), the output `c` (`cs` floats per token).
/// `role` is the label of its `gemm_f16` dispatch in a timed recording.
struct Prod {
    role: &'static str,
    ty: GgmlType,
    w: u64,
    k: u32,
    rows: u32,
    wt: u64,
    x16: u64,
    x16_lo: u64,
    x32: u64,
    xs: u32,
    c: u64,
    cs: u32,
}

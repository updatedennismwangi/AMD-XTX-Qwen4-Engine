//! Attention kernels and their recording.

use super::*;

pub struct AttnKernels {
    pub(crate) prep: Kernel,
    pub(crate) score: Kernel,
    /// `attn_score_win` for 1 … 4 columns (TODO Q6): the scores of a decode window in one grid.
    pub(crate) score_win: [Kernel; 4],
    /// `pf_iq16` / `pf_attn_score` (TODO F6): the scores of a prefill round as one WMMA product,
    /// `[single f16 queries, split queries]`.
    pub(crate) iq16: [Kernel; 2],
    pub(crate) score_mm: [Kernel; 2],
    pub(crate) topk: Kernel,
    /// `attn_topk_wide` (TODO Q7): the top-k of any number of blocks in one workgroup: the slow, simple
    /// form the sliced one is tested against.
    pub(crate) topk_wide: Kernel,
    /// `attn_topk_wide1` / `attn_topk_wide2` (TODO Q7): the top-k of more than 32,768 blocks (contexts
    /// above 131072) as a top-k per slice of 32,768 blocks and a merge. Consumes the score array.
    pub(crate) topk_sliced: [Kernel; 2],
    pub(crate) sparse: Kernel,
    pub(crate) combine: Kernel,
    /// `ATTN_XP=1` (TODO K4): `topk` / `combine` are the first forms (`kernels/xp_attn_*.comp`), the same
    /// bits (`--test attn attn_xp_same_bits`); only the time differs.
    pub xp: bool,
    /// `ATTN_SCORE_WIN=1` (TODO Q6): decode windows score with `attn_score_win`, the same bits
    /// (`--test attn attn_score_same_bits`). Off until it is gated and timed on the card.
    pub win_score: bool,
    /// 0, or the ring size of the tiered caches served (TODO T2, [`AttnKernels::set_hot`]): `ring` then
    /// holds `[prep, sparse]` built with that `HOT`; `prep` / `sparse` stay the plain forms.
    pub hot: u32,
    pub(crate) ring: Option<[Kernel; 3]>,
    /// Tiered caches only (TODO T3): record the plain forms, which are the same bits while the cells
    /// read and written lie below [`shallow_limit`]. Set by `Decoder::tier_before`.
    pub shallow: bool,
    /// `KV_SHALLOW=0`: the ring forms at every depth.
    pub shallow_off: bool,
    /// Sequences with images (TODO V6, [`AttnKernels::set_mrope`]): address of the positions `u32
    /// [cell][4]` = (t, y, x, -) that `attn_prep` rotates by; 0 = the cell index (text, the kernels as built
    /// without it).
    pub mpos: u64,
}

/// `pf_attn_score`: pairs of key tiles a workgroup scores (32 blocks each). 1 is the fastest of 1–16 at
/// every depth (F6b, split, ms per 1,024 tokens at 1.5K / 16K / 30.7K blocks: 1.0 / 5.3 / 8.6 against
/// 3.7 / 6.4 / 10.6 with 4).
pub const SCORE_MM_KT: u32 = 1;
/// Columns `pf_attn_score` scores in one dispatch.
pub const SCORE_MM_COLS: u32 = 64;

/// Step-buffer word that holds the position of the token being decoded.
pub const STEP_POS: u64 = 0;

impl AttnKernels {
    pub fn new(gpu: &Gpu) -> Result<AttnKernels> {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v != "0");
        let mut k = Self::with_forms(gpu, on("ATTN_XP"))?;
        k.win_score = on("ATTN_SCORE_WIN");
        Ok(k)
    }

    pub fn with_xp(gpu: &Gpu, xp: bool) -> Result<AttnKernels> {
        Self::with_forms(gpu, xp)
    }

    /// `xp`: the first forms of top-k and combine.
    pub fn with_forms(gpu: &Gpu, xp: bool) -> Result<AttnKernels> {
        let (sname, sspv) = ("attn_sparse", kernels::ATTN_SPARSE);
        let (topk, combine) = if xp {
            (
                gpu.kernel("xp_attn_topk", kernels::XP_ATTN_TOPK, 32, &[])?,
                gpu.kernel("xp_attn_combine", kernels::XP_ATTN_COMBINE, 32, &[])?,
            )
        } else {
            (
                gpu.kernel("attn_topk", kernels::ATTN_TOPK, 32, &[])?,
                gpu.kernel("attn_combine", kernels::ATTN_COMBINE, 32, &[])?,
            )
        };
        Ok(AttnKernels {
            prep: gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[0, 0])?,
            score: gpu.kernel("attn_score", kernels::ATTN_SCORE, 32, &[])?,
            score_win: [
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[1])?,
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[2])?,
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[3])?,
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[4])?,
            ],
            iq16: [
                gpu.kernel("pf_iq16", kernels::PF_IQ16, 32, &[0])?,
                gpu.kernel("pf_iq16", kernels::PF_IQ16, 32, &[1])?,
            ],
            score_mm: [
                Self::score_mm_kernel(gpu, false, SCORE_MM_KT)?,
                Self::score_mm_kernel(gpu, true, SCORE_MM_KT)?,
            ],
            topk,
            topk_wide: gpu.kernel("attn_topk_wide", kernels::ATTN_TOPK_WIDE, 32, &[])?,
            topk_sliced: [
                gpu.kernel("attn_topk_wide1", kernels::ATTN_TOPK_WIDE1, 32, &[])?,
                gpu.kernel("attn_topk_wide2", kernels::ATTN_TOPK_WIDE2, 32, &[])?,
            ],
            sparse: gpu.kernel(sname, sspv, 32, &[0, 0])?,
            combine,
            xp,
            win_score: false,
            hot: 0,
            ring: None,
            shallow: false,
            shallow_off: false,
            mpos: 0,
        })
    }

    /// The indexer scores of `cols` columns (column c at position `step word 0 + c`, queries
    /// `iq + c · 512` floats) over the pooled keys: `score + c · blocks` (f32). `win`: `attn_score_win`
    /// (1 … 4 columns, one grid); otherwise `attn_score`, a grid row per column. The same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn record_score(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        iq: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        cols: u32,
        win: bool,
    ) {
        self.record_score_grid(r, step, iq, pooled, score, blocks, blocks, cols, win)
    }

    /// [`Self::record_score`] with a grid over the first `scan` blocks only (the columns' score arrays
    /// stay `blocks` apart).
    #[allow(clippy::too_many_arguments)]
    pub fn record_score_grid(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        iq: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        scan: u32,
        cols: u32,
        win: bool,
    ) {
        let args = ScoreArgs {
            step,
            iq,
            pooled,
            score,
            scale: 1.0 / (128f32).sqrt(),
            stride: blocks,
        };
        if win {
            assert!((1..=4).contains(&cols), "attn_score_win: 1..=4 columns");
            let k = &self.score_win[cols as usize - 1];
            r.dispatch(k, [scan.div_ceil(64), 1, 1], &args);
        } else {
            r.dispatch(&self.score, [scan.div_ceil(64), cols, 1], &args);
        }
    }

    /// The indexer queries of `cols` columns (`iq`: f32 `[col][512]`) become the f16 tiles of
    /// [`Self::record_score_mm`], in place (8 KB per 4 columns; the last tile is converted whole).
    pub fn record_iq16(&self, r: &mut Recorder<'_>, iq: u64, cols: u32, split: bool) {
        r.dispatch(
            &self.iq16[split as usize],
            [cols.div_ceil(4), 1, 1],
            &Iq16Args { iq },
        );
    }

    /// The scores of [`Self::record_score_grid`] for a prefill round of up to 64 columns as one
    /// product (`pf_attn_score`): `iq16` = the tiles of [`Self::record_iq16`] from the round's
    /// column 0 (a multiple of 4 columns into the chunk). Close to `attn_score`, not the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn record_score_mm(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        iq16: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        scan: u32,
        cols: u32,
        split: bool,
    ) {
        let k = &self.score_mm[split as usize];
        Self::record_score_mm_k(
            r,
            k,
            SCORE_MM_KT,
            step,
            iq16,
            pooled,
            score,
            blocks,
            scan,
            cols,
        )
    }

    /// `pf_attn_score` built with [`Self::score_mm_kernel`] for `kt` pairs of key tiles per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn record_score_mm_k(
        r: &mut Recorder<'_>,
        k: &Kernel,
        kt: u32,
        step: u64,
        iq16: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        scan: u32,
        cols: u32,
    ) {
        assert!(
            (1..=SCORE_MM_COLS).contains(&cols),
            "pf_attn_score: 1..=64 columns"
        );
        r.dispatch(
            k,
            [scan.div_ceil(32 * kt).max(1), 1, 1],
            &ScoreMmArgs {
                step,
                iq16,
                pooled,
                score,
                scale: 1.0 / (128f32).sqrt(),
                stride: blocks,
                cols,
                pad: 0,
            },
        );
    }

    /// `pf_attn_score` with split or single-f16 queries and `kt` pairs of key tiles per workgroup.
    pub fn score_mm_kernel(gpu: &Gpu, split: bool, kt: u32) -> Result<Kernel> {
        gpu.kernel(
            "pf_attn_score",
            kernels::PF_ATTN_SCORE,
            32,
            &[split as u32, kt],
        )
    }

    /// The indexer top-k of `cols` columns (column c at position `step word 0 + c`): scores
    /// `score + c · stride` (f32), selection `sel + c · (TOP_BLOCKS + 4)` words, its count `nsel` at the
    /// same column stride. `stride` = blocks of the context; above 32,768 (context 131072) the sliced
    /// form, which overwrites the scores.
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
    ) {
        if stride > 32768 {
            self.record_topk_sliced(r, step, score, sel, nsel, stride, cols);
        } else {
            self.record_topk_form(r, step, score, sel, nsel, stride, cols, false);
        }
    }

    /// The top-k of `stride` > 32,768 blocks (a multiple of 32,768, at most 16 slices): a top-k per
    /// slice, a barrier, the merge. The same selection as [`Self::record_topk_form`]; the score array
    /// holds the slices' candidates afterwards.
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk_sliced(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
    ) {
        let slices = stride / 32768;
        assert!(
            stride.is_multiple_of(32768) && (1..=16).contains(&slices),
            "attn_topk_wide1/2: 1 … 16 slices of 32,768 blocks"
        );
        let args = TopkArgs {
            step,
            score,
            sel,
            nsel,
            k: TOP_BLOCKS,
            stride,
        };
        r.dispatch(&self.topk_sliced[0], [cols, slices, 1], &args);
        r.barrier();
        r.dispatch(&self.topk_sliced[1], [cols, 1, 1], &args);
    }

    /// [`Self::record_topk`] with the form named: `wide` = `attn_topk_wide` (any number of blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk_form(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
        wide: bool,
    ) {
        assert!(
            wide || stride <= 32768,
            "attn_topk holds at most 32 keys per thread"
        );
        r.dispatch(
            if wide { &self.topk_wide } else { &self.topk },
            [cols, 1, 1],
            &TopkArgs {
                step,
                score,
                sel,
                nsel,
                k: TOP_BLOCKS,
                stride,
            },
        );
    }

    /// Records one attention layer for the token whose position is word 0 of `step`: reads `x` [2048],
    /// appends to `cache`, writes `out` [2048]. `rope_base` is `rope.freq_base`. Ends with the `out`
    /// write; the caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        cache: &AttnCache,
        eps: f32,
        rope_base: f32,
        step: u64,
        x: u64,
        out: u64,
    ) {
        self.record_cols(r, mv, w, s, cache, eps, rope_base, step, x, out, 1)
    }

    /// [`AttnKernels::record`] for a verify window of `cols` columns (1..=4, TODO 6.3): column c is the
    /// token at position `step word 0 + c`; `x` / `out` are [cols][2048] and every scratch buffer holds
    /// `cols` copies back to back. All columns append their K/V cells, raw keys and closed blocks first;
    /// column c then scores only the blocks complete at its position and attends only cells up to it, so
    /// each column is bit-identical to decoding the tokens one by one. Nothing needs undoing when later
    /// columns are rejected: their cells are rewritten before any accepted token can read them.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        cache: &AttnCache,
        eps: f32,
        rope_base: f32,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert!((1..=4).contains(&cols), "1..=4 columns");
        assert_eq!(cache.ctx % 256, 0);
        assert_eq!(
            cache.spec_hot(),
            self.hot,
            "kernels built for another ring size"
        );
        let blocks = cache.ctx / 4;
        let proj = |r: &mut Recorder<'_>, m: &Mat, rows: u32, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                2048,
                rows,
                x,
                y,
                &Batch::cols(cols, 2048, rows),
            )
        };
        // same expression as `reference::ops::rope_cache` (n_rot = 64)
        let rope_scale = rope_base.powf(-2.0 / 64.0);
        proj(r, &w.q, 8192, s.qf);
        proj(r, &w.k, 512, s.kf);
        proj(r, &w.v, 512, s.vf);
        proj(r, &w.ik, 128, s.ikf);
        proj(r, &w.iq, 512, s.iqf);
        r.barrier();
        r.dispatch(
            self.prep_k(),
            [23, cols, 1],
            &PrepArgs {
                step: step + STEP_POS,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: s.ikf,
                iqf: s.iqf,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: w.iq_norm,
                ikn: w.ik_norm,
                q: s.q,
                iq: s.iq,
                kc: cache.k(),
                vc: cache.v(),
                ring: cache.ring(),
                pooled: cache.pooled(),
                eps,
                rope_scale,
                mpos: self.mpos,
            },
        );
        r.barrier();
        let scan = if self.shallow() {
            blocks.min(32768)
        } else {
            blocks
        };
        let (iq, sc) = (s.iq, s.score);
        let st = step + STEP_POS;
        self.record_score_grid(
            r,
            st,
            iq,
            cache.pooled(),
            sc,
            blocks,
            scan,
            cols,
            self.win_score,
        );
        r.barrier();
        self.record_topk_tier(r, step + STEP_POS, s.score, s.sel, s.nsel(), blocks, cols);
        r.barrier();
        // slot cache (TODO T3): the selected cold blocks get their slots before they are read
        let deep_slots = cache.slots != 0 && !self.shallow();
        if deep_slots {
            self.record_promote(r, st, s.sel, s.nsel(), cache, cols);
            r.barrier();
        }
        self.record_sparse_at(
            r,
            st,
            s.sel,
            s.nsel(),
            s.q,
            (cache.k(), cache.v()),
            (cache.hk(), cache.hv()),
            if deep_slots {
                cache.slot_args()
            } else {
                (0, 0, 0)
            },
            s.part,
            cols,
        );
        r.barrier();
        self.record_combine(r, s.part, s.qf, s.o, cols);
        r.barrier();
        mv.record_batch(
            r,
            w.out.ty,
            w.out.addr,
            4096,
            2048,
            s.o,
            out,
            &Batch::cols(cols, 4096, 2048),
        );
    }
}

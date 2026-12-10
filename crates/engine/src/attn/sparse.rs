//! The kernel forms for tiered caches (TODO T2, T3), the sparse attention dispatch and the cache append.

use super::slots::SLOTS_MIN;
use super::*;

/// The highest end (position + cells written) of a submission whose kernels may be the plain forms on
/// a tiered cache with a ring of `hot` cells (TODO T3). Up to there no cell is cold by the ring forms'
/// rule (`cell + HOT < position of column 0 + HOT_AHEAD`), every cell's ring slot is its index, and
/// `attn_topk` holds the blocks (≤ 32,768): the plain forms read and write the same bytes.
pub fn shallow_limit(hot: u32) -> u32 {
    hot.saturating_sub(HOT_AHEAD).min(131072)
}

/// Whether the submission that ends at cell `end` records the plain forms, given what the last one did.
/// The ring forms are right at every depth, so the way back waits until the sequence is [`HOT_MIN`]
/// cells below the limit: trunk and MTP positions a few cells apart must not flip the recordings.
pub fn shallow_next(now: bool, hot: u32, end: u32) -> bool {
    let limit = shallow_limit(hot);
    if now {
        end <= limit
    } else {
        end + HOT_MIN <= limit
    }
}

impl AttnKernels {
    /// Builds the forms of `prep` and `sparse` for tiered caches whose planes on the card are rings of
    /// `hot` cells ([`AttnCache::spec_hot`]; 0 = untiered, as built). `KV_SHALLOW=0`: they are used at
    /// every depth; otherwise the plain forms while [`AttnKernels::shallow`] is set.
    /// `slots`: the caches' slot cache (TODO T3, [`kv_slots`]; 0 = none): `sparse` reads slots and
    /// `attn_promote` is built.
    pub fn set_hot(&mut self, gpu: &Gpu, hot: u32, slots: u32) -> Result<()> {
        if hot == self.hot {
            return Ok(());
        }
        for k in self.ring.take().into_iter().flatten() {
            gpu.destroy_kernel(k);
        }
        if hot != 0 {
            let prep = gpu.kernel(
                "attn_prep",
                kernels::ATTN_PREP,
                32,
                &[hot, (self.mpos != 0) as u32],
            )?;
            let sparse = gpu.kernel("attn_sparse", kernels::ATTN_SPARSE, 32, &[hot, slots])?;
            // built without a slot cache too (never recorded then)
            let promote = gpu.kernel(
                "attn_promote",
                kernels::ATTN_PROMOTE,
                32,
                &[hot, slots.max(SLOTS_MIN)],
            )?;
            self.ring = Some([prep, sparse, promote]);
        }
        self.hot = hot;
        self.shallow_off = std::env::var("KV_SHALLOW").is_ok_and(|v| v == "0");
        self.shallow = !self.shallow_off;
        Ok(())
    }

    /// Switches `attn_prep` to its M-RoPE form reading the positions at `mpos` (TODO V6). Call it before
    /// [`AttnKernels::set_hot`] and before anything is recorded.
    pub fn set_mrope(&mut self, gpu: &Gpu, mpos: u64) -> Result<()> {
        assert!(self.ring.is_none() && mpos != 0);
        let prep = gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[0, 1])?;
        gpu.destroy_kernel(std::mem::replace(&mut self.prep, prep));
        self.mpos = mpos;
        Ok(())
    }

    /// Whether the recordings take the plain forms on tiered caches now (TODO T3).
    pub fn shallow(&self) -> bool {
        self.hot != 0 && self.shallow
    }

    fn form(&self, i: usize) -> &Kernel {
        match &self.ring {
            Some(ring) if !self.shallow() => &ring[i],
            _ => [&self.prep, &self.sparse][i],
        }
    }

    /// `attn_prep` for the caches served: the ring form, or the plain one (untiered, shallow).
    pub(crate) fn prep_k(&self) -> &Kernel {
        self.form(0)
    }

    /// `attn_sparse`, as [`AttnKernels::prep_k`].
    pub(crate) fn sparse_k(&self) -> &Kernel {
        self.form(1)
    }

    /// [`AttnKernels::record_topk`] for the caches served: while shallow, `attn_topk` over score arrays
    /// `stride` apart (at most 32,768 blocks are visible then), the same selection as the sliced form.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_topk_tier(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
    ) {
        if !self.shallow() {
            return self.record_topk(r, step, score, sel, nsel, stride, cols);
        }
        let args = TopkArgs {
            step,
            score,
            sel,
            nsel,
            k: TOP_BLOCKS,
            stride,
        };
        r.dispatch(&self.topk, [cols, 1, 1], &args);
    }

    /// The sparse attention of `cols` columns over the selection `sel` / `nsel` (column stride
    /// `TOP_BLOCKS + 4` words) and the cache cells at `kc` / `vc` (`q8`: Q8_0 cells): partials into
    /// `part` [cols][16][N_CHUNKS][258].
    #[allow(clippy::too_many_arguments)]
    pub fn record_sparse(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        sel: u64,
        nsel: u64,
        q: u64,
        (kc, vc): (u64, u64),
        part: u64,
        cols: u32,
    ) {
        assert_eq!(self.hot, 0, "kernels built for tiered caches");
        self.record_sparse_at(
            r,
            step,
            sel,
            nsel,
            q,
            (kc, vc),
            (0, 0),
            (0, 0, 0),
            part,
            cols,
        )
    }

    /// [`AttnKernels::record_sparse`] with the host planes `kh` / `vh` of a tiered cache (0, 0 otherwise)
    /// and its slot map and planes ([`AttnCache::slot_args`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_sparse_at(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        sel: u64,
        nsel: u64,
        q: u64,
        (kc, vc): (u64, u64),
        (kh, vh): (u64, u64),
        (smap, sk, sv): (u64, u64, u64),
        part: u64,
        cols: u32,
    ) {
        r.dispatch(
            self.sparse_k(),
            [N_CHUNKS, 2 * cols, 1],
            &SparseArgs {
                step,
                sel,
                nsel,
                q,
                kc,
                vc,
                part,
                scale: 1.0 / 16.0,
                chunk: CHUNK,
                sel_stride: TOP_BLOCKS + 4,
                pad: 0,
                kh,
                vh,
                smap,
                sk,
                sv,
            },
        );
    }

    /// Merges `attn_sparse`'s partials `part` [cols][16][N_CHUNKS][258] and gates with `qf` [cols][8192]
    /// into `o` [cols][4096].
    pub fn record_combine(&self, r: &mut Recorder<'_>, part: u64, qf: u64, o: u64, cols: u32) {
        const { assert!(N_CHUNKS <= 256) };
        r.dispatch(
            &self.combine,
            [16, cols, 1],
            &CombineArgs {
                part,
                qf,
                o,
                nch: N_CHUNKS,
                pad: 0,
            },
        );
    }

    /// Only the cache append of [`AttnKernels::record`] (TODO Q3): K / V / raw-key projections and the
    /// prep kernel, whose cache writes (workgroups 16, 17, 22) read nothing else — the query workgroups
    /// write scratch nobody reads then. For the MTP block's catch-up cells, whose attention output is
    /// thrown away. Ends with a barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn record_append(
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
    ) {
        // the same calls as the full path's, so the cells are bit-identical
        for (m, rows, y) in [(&w.k, 512, s.kf), (&w.v, 512, s.vf), (&w.ik, 128, s.ikf)] {
            let b = crate::matvec::Batch::cols(1, 2048, rows);
            mv.record_batch(r, m.ty, m.addr, 2048, rows, x, y, &b);
        }
        r.barrier();
        assert_eq!(
            cache.spec_hot(),
            self.hot,
            "kernels built for another ring size"
        );
        r.dispatch(
            self.prep_k(),
            [23, 1, 1],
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
                rope_scale: rope_base.powf(-2.0 / 64.0),
                mpos: self.mpos,
            },
        );
        r.barrier();
    }

    pub fn destroy(self, gpu: &Gpu) {
        let (ring, win, sliced) = (self.ring, self.score_win, self.topk_sliced);
        let mm = self.iq16.into_iter().chain(self.score_mm);
        let ring = ring.into_iter().flatten();
        let one = [self.score, self.topk, self.topk_wide, self.combine];
        for k in ring
            .chain([self.prep])
            .chain([self.sparse])
            .chain(one)
            .chain(win)
            .chain(sliced)
            .chain(mm)
        {
            gpu.destroy_kernel(k);
        }
    }
}

//! Attention layer of a chunk.

use super::*;

impl<'g> Decoder<'g> {
    /// Attention layer of a chunk: `mixed` → `out`; K/V cells, raw keys and pooled keys of the chunk's
    /// positions are appended first, then every token attends up to its own position.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_attn(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &AttnW,
        cache: &AttnCache,
        n: u32,
        nr: u32,
        pos0: u32,
    ) {
        let a = &pf.a;
        let (s, bytes) = attn_s(a.fam, pf_max() as u64, self.ctx);
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        let blocks = cache.ctx / 4;
        // decoded weights, back to back
        let mut wb = Bump(a.wbig);
        let mats = [
            (&w.q, 8192u32, s.qf, "gemm_f16:attn_q"),
            (&w.k, 512, s.kf, "gemm_f16:attn_k"),
            (&w.v, 512, s.vf, "gemm_f16:attn_v"),
            (&w.ik, 128, s.ikf, "gemm_f16:attn_ik"),
            (&w.iq, 512, s.iqf, "gemm_f16:attn_iq"),
        ];
        let wa: Vec<u64> = mats
            .iter()
            .map(|m| wb.take(pf.gemm.w_scratch(m.1, 2048)))
            .collect();
        assert!(wb.0 - a.wbig <= W_BYTES * if g.split { 2 } else { 1 });
        let prods: Vec<Prod> = mats
            .iter()
            .zip(&wa)
            .map(|(m, &d)| Prod {
                role: m.3,
                ty: m.0.ty,
                w: m.0.addr,
                k: 2048,
                rows: m.1,
                wt: d,
                x16: a.mixed16,
                x16_lo: a.mixed16_lo,
                x32: a.mixed,
                xs: 2048,
                c: m.2,
                cs: m.1,
            })
            .collect();
        let out = Prod {
            role: "gemm_f16:attn_out",
            ty: w.out.ty,
            w: w.out.addr,
            k: 4096,
            rows: 2048,
            wt: a.wbig,
            x16: s.o16,
            x16_lo: s.o16_lo,
            x32: s.o,
            xs: 4096,
            c: a.out,
            cs: 2048,
        };
        for p in &prods {
            self.pf_dec(r, pf, p);
        }
        r.barrier();
        for p in &prods {
            self.pf_mul(r, pf, p, n);
        }
        r.barrier();
        // Input projections have consumed their weights. Decode the output projection
        // into the same scratch while the attention input preparation runs.
        self.pf_dec(r, pf, &out);
        let step = pf.pstep.addr;
        let rope_scale = self.rope_base.powf(-2.0 / 64.0);
        r.dispatch(
            self.k.attn.prep_k(),
            [23, nr, 1],
            &PrepArgs {
                step,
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
                eps: self.eps,
                rope_scale,
                mpos: self.k.attn.mpos,
            },
        );
        r.barrier();
        if let Some(split) = pf.score_mm {
            // the rounds read the indexer queries as f16 tiles (nothing else reads them)
            self.k.attn.record_iq16(r, s.iq, nr, split);
            r.barrier();
        }
        // only the real tokens wrote cells and attend (the padding's rows keep whatever they held)
        for b in 0..nr.div_ceil(ATT_ROUND) {
            let cols = ATT_ROUND.min(nr - b * ATT_ROUND);
            let c0 = (b * ATT_ROUND) as u64;
            let rstep = step + PS_ROUND + 16 * b as u64;
            // complete blocks at the round's last position
            let nv = (pos0 + b * ATT_ROUND + cols) / 4;
            if let Some(split) = pf.score_mm {
                self.k.attn.record_score_mm(
                    r,
                    rstep,
                    s.iq + c0 * 512 * 4,
                    cache.pooled(),
                    s.score,
                    blocks,
                    nv,
                    cols,
                    split,
                );
            } else {
                r.dispatch(
                    &self.k.attn.score,
                    [nv.div_ceil(64).max(1), cols, 1],
                    &ScoreArgs {
                        step: rstep,
                        iq: s.iq + c0 * 512 * 4,
                        pooled: cache.pooled(),
                        score: s.score,
                        scale: 1.0 / (128f32).sqrt(),
                        stride: blocks,
                    },
                );
            }
            r.barrier();
            self.k.attn.record_topk_tier(
                r,
                rstep,
                s.score,
                s.sel,
                s.sel + TOP_BLOCKS as u64 * 4,
                blocks,
                cols,
            );
            r.barrier();
            assert_eq!(CHUNK, 64);
            let sparse = self.k.attn.sparse_k();
            let slot = if cache.slots != 0 && !self.k.attn.shallow() {
                cache.slot_args()
            } else {
                (0, 0, 0)
            };
            r.dispatch(
                sparse,
                [N_CHUNKS, 2 * cols, 1],
                &SparseArgs {
                    step: rstep,
                    sel: s.sel,
                    nsel: s.sel + TOP_BLOCKS as u64 * 4,
                    q: s.q + c0 * 4096 * 4,
                    kc: cache.k(),
                    vc: cache.v(),
                    part: s.part,
                    scale: 1.0 / 16.0,
                    chunk: CHUNK,
                    sel_stride: TOP_BLOCKS + 4,
                    pad: 0,
                    kh: cache.hk(),
                    vh: cache.hv(),
                    // the ring form of `attn_sparse` reads slots; `pf_attn_q8` has no such fields
                    smap: slot.0,
                    sk: slot.1,
                    sv: slot.2,
                },
            );
            r.barrier();
            self.k
                .attn
                .record_combine(r, s.part, s.qf + c0 * 8192 * 4, s.o + c0 * 4096 * 4, cols);
            r.barrier();
        }
        g.record_pack(r, s.o, 4096, 4096, n, s.o16, s.o16_lo);
        r.barrier();
        self.pf_mul(r, pf, &out, n);
    }
}

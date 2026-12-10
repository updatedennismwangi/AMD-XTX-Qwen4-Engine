//! Allocation of the per-sequence memory and the kernels.

use super::*;

impl<'g> Decoder<'g> {
    /// Allocates all per-sequence memory for `ctx` cells (F16 KV) and records the step.
    pub fn new(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
    ) -> Result<Decoder<'g>> {
        Self::with_tier(gpu, w, ctx, eps, rope_base, timed, crate::attn::kv_hot(ctx))
    }

    /// [`Decoder::new`] with the cells per K/V plane on the card: `hot` = `ctx` keeps every cell
    /// there; less makes the planes rings of `hot` cells with the whole history in host memory (TODO T2;
    /// [`crate::attn::kv_hot`] is the default).
    #[allow(clippy::too_many_arguments)]
    pub fn with_tier(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        hot: u32,
    ) -> Result<Decoder<'g>> {
        Self::with_vision(gpu, w, ctx, eps, rope_base, timed, hot, false)
    }

    /// [`Decoder::with_tier`] for sequences with images (TODO V6): with `vision`, attention rotates by
    /// the positions set with [`Decoder::set_positions`] (4 MiB of BAR memory at 262144 cells) instead of
    /// the cell index, and prefill chunks take embedding rows ([`Decoder::prefill_cells`]). A text
    /// sequence gets the same bits either way; without `vision` the kernels are the ones built before
    /// vision existed.
    #[allow(clippy::too_many_arguments)]
    pub fn with_vision(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        hot: u32,
        vision: bool,
    ) -> Result<Decoder<'g>> {
        assert!(
            hot == ctx || (hot < ctx && hot >= crate::attn::HOT_MIN && hot.is_multiple_of(1024)),
            "ring of {hot} cells"
        );
        let mut attn = AttnKernels::new(gpu)?;
        let mpos = if vision {
            let mut b = gpu.buffer(Heap::Bar, u64::from(ctx) * 16)?;
            // SAFETY: nothing runs yet
            for (cell, w) in unsafe { b.bytes_mut() }.chunks_exact_mut(16).enumerate() {
                for a in 0..3 {
                    w[4 * a..4 * a + 4].copy_from_slice(&(cell as u32).to_le_bytes());
                }
            }
            attn.set_mrope(gpu, b.addr)?;
            Some(b)
        } else {
            None
        };
        let kv_slots = crate::attn::kv_slots(ctx, hot);
        if hot < ctx {
            attn.set_hot(gpu, hot, kv_slots)?;
            gpu.check_budget(
                Heap::Host,
                11 * AttnCache::host_bytes(ctx),
                HOST_KEEP,
            )?;
        }
        let k = Kernels {
            mv: MatVec::new(gpu)?,
            hc: Hc::new(gpu)?,
            hcf: HcFused::new(gpu)?,
            gdn: GdnKernels::new(gpu)?,
            moe: MoeKernels::new(gpu)?,
            attn,
            smp: Sampler::new(gpu)?,
            ple: PleKernels::new(gpu)?,
            mtp_in: gpu.kernel("mtp_in", kernels::MTP_IN, 32, &[])?,
            gather: gpu.kernel("gather_rows", kernels::GATHER_ROWS, 32, &[])?,
        };
        let step = gpu.buffer(Heap::Bar, STEP_BYTES)?;

        let ab = AttnScratch::bytes(ctx);
        let mut sizes: Vec<u64> = Vec::new();
        sizes.extend(HcFusedScratch::BYTES);
        sizes.extend(GdnScratch::BYTES);
        sizes.extend(ab);
        sizes.extend(MoeScratch::BYTES);
        sizes.extend([
            8192 * 4,
            8192 * 4,
            2048 * 4,
            16,
            16,
            2048 * 4,
            8192 * 4,
            2048 * 4,
            N_VOCAB as u64 * 4,
            cand_bytes(N_VOCAB),
            WIN_BYTES,
            8192 * 4,
            8192 * 4,
            4 * 4096 * 4,
        ]);
        sizes.extend(HcScratch::BYTES);
        let total: u64 = sizes.iter().map(|s| s.next_multiple_of(256)).sum();
        let mut scratch = gpu.arena(Heap::Device, total)?;
        let mut a = |n: u64| scratch.alloc(n).map(|s| s.addr);
        let hcf = HcFusedScratch {
            part: a(HcFusedScratch::BYTES[0])?,
            counter: a(HcFusedScratch::BYTES[1])?,
            fin: a(HcFusedScratch::BYTES[2])?,
        };
        let gb = GdnScratch::BYTES;
        let gdn = GdnScratch {
            qkvz: a(gb[0])?,
            ba: a(gb[1])?,
            qkv: a(gb[2])?,
            o: a(gb[3])?,
            y: a(gb[4])?,
        };
        let attn = AttnScratch {
            qf: a(ab[0])?,
            kf: a(ab[1])?,
            vf: a(ab[2])?,
            ikf: a(ab[3])?,
            iqf: a(ab[4])?,
            q: a(ab[5])?,
            iq: a(ab[6])?,
            score: a(ab[7])?,
            sel: a(ab[8])?,
            part: a(ab[9])?,
            o: a(ab[10])?,
        };
        let mb = MoeScratch::BYTES;
        let moe = MoeScratch {
            logits: a(mb[0])?,
            ids: a(mb[1])?,
            wts: a(mb[2])?,
            g: a(mb[3])?,
            u: a(mb[4])?,
            h: a(mb[5])?,
            ys: a(mb[6])?,
            sg: a(mb[7])?,
            su: a(mb[8])?,
            sh: a(mb[9])?,
            sy: a(mb[10])?,
            sgate: a(mb[11])?,
        };
        let s = Scratch {
            hcf,
            gdn,
            attn,
            moe,
            res: [a(8192 * 4)?, a(8192 * 4)?],
            mixed: a(2048 * 4)?,
            inj: [a(16)?, a(16)?],
            out: a(2048 * 4)?,
            ple: PleScratch {
                key: a(PleScratch::BYTES[0])?,
                value: a(PleScratch::BYTES[1])?,
            },
            logits: a(N_VOCAB as u64 * 4)?,
            cand: a(cand_bytes(N_VOCAB))?,
            m_res: [0, 0],
            m_cat: 0,
            hc: HcScratch {
                xn: 0,
                li: 0,
                lo: 0,
                g: 0,
            },
        };
        let ple_win = a(WIN_BYTES)?;
        let (m_res, m_cat) = ([a(8192 * 4)?, a(8192 * 4)?], a(4 * 4096 * 4)?);
        let hc = HcScratch {
            xn: a(HcScratch::BYTES[0])?,
            li: a(HcScratch::BYTES[1])?,
            lo: a(HcScratch::BYTES[2])?,
            g: a(HcScratch::BYTES[3])?,
        };

        let n_gdn = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
        let mut states = gpu.arena(Heap::Device, n_gdn * GdnState::BYTES.next_multiple_of(256))?;
        let mut caches = Vec::new();
        let mut hosts = Vec::new();
        let mut slotbufs = Vec::new();
        // one cache: its block on the card and, tiered, its host block
        let mut cache = |caches: &mut Vec<Buffer>| -> Result<AttnCache> {
            let b = gpu.buffer(Heap::Device, AttnCache::bytes_hot(ctx, hot))?;
            let mut c = AttnCache {
                ctx,
                base: b.addr,
                hot,
                host: 0,
                slots: kv_slots,
                slot: 0,
            };
            caches.push(b);
            if hot < ctx {
                let h = gpu.buffer(Heap::Host, AttnCache::host_bytes(ctx))?;
                c.host = h.addr;
                hosts.push(h);
            }
            if kv_slots != 0 {
                let sb = gpu.buffer(Heap::Device, AttnCache::slot_bytes(ctx, kv_slots))?;
                c.slot = sb.addr;
                slotbufs.push(sb);
            }
            Ok(c)
        };
        let mut layers = Vec::with_capacity(N_LAYER);
        for il in 0..N_LAYER {
            let mixer = if is_attn(il) {
                Mixer::Attn(AttnW::from_weights(w, il), cache(&mut caches)?)
            } else {
                Mixer::Gdn(
                    GdnW::from_weights(w, il),
                    states.alloc(GdnState::BYTES)?.addr,
                )
            };
            layers.push(Layer {
                hc_attn: MixerW::from_weights(w, &format!("blk.{il}.hc_attn")),
                hc_ffn: MixerW::from_weights(w, &format!("blk.{il}.hc_ffn")),
                mixer,
                moe: MoeW::from_weights(w, &format!("blk.{il}")),
            });
        }
        let ple = PleW::from_weights(w);
        let mut s = s;
        s.m_res = m_res;
        s.m_cat = m_cat;
        s.hc = hc;
        let t = |n: &str| w.get(n).unwrap_or_else(|| panic!("{n}"));
        let eh = t("blk.40.nextn.eh_proj.weight");
        assert_eq!(eh.dims, vec![4096, 2048]);
        let f32v = |n: &str, len: u64| {
            let x = t(n);
            assert_eq!((x.ty, x.dims.clone()), (GgmlType::F32, vec![len]), "{n}");
            x.addr
        };
        let mcache = cache(&mut caches)?;
        let mtp = Mtp {
            eh_ty: eh.ty,
            eh: eh.addr,
            enorm: f32v("blk.40.nextn.enorm.weight", 2048),
            hnorm: f32v("blk.40.nextn.hnorm.weight", 8192),
            hc_attn: MixerW::from_weights(w, "blk.40.hc_attn"),
            hc_ffn: MixerW::from_weights(w, "blk.40.hc_ffn"),
            attn: AttnW::from_weights(w, 40),
            moe: MoeW::from_weights(w, "blk.40"),
            head: MixerW::from_weights(w, "blk.40.nextn.hc_head"),
            cache: mcache,
        };
        // verify-window memory: every per-token buffer × MAX_COLS, plus the per-layer commit stores
        let mut total = 0u64;
        Scratch::alloc(ctx, MAX_COLS as u64, &mut |n| {
            total += n.next_multiple_of(256);
            Ok(0)
        })?;
        let store_bytes: u64 = GdnStore::BYTES
            .iter()
            .map(|b| b.next_multiple_of(256))
            .sum();
        total += n_gdn * store_bytes + STORE_BYTES;
        let mut wscratch = gpu.arena(Heap::Device, total)?;
        let ws = Scratch::alloc(ctx, MAX_COLS as u64, &mut |n| {
            wscratch.alloc(n).map(|s| s.addr)
        })?;
        let mut gdn_stores = Vec::with_capacity(N_LAYER);
        for il in 0..N_LAYER {
            gdn_stores.push(if is_attn(il) {
                None
            } else {
                Some(GdnStore {
                    raw: wscratch.alloc(GdnStore::BYTES[0])?.addr,
                    qkv: wscratch.alloc(GdnStore::BYTES[1])?.addr,
                    ba: wscratch.alloc(GdnStore::BYTES[2])?.addr,
                })
            });
        }
        let ple_store = wscratch.alloc(STORE_BYTES)?.addr;
        let mut d = Decoder {
            mpos,
            mpos_tail: (0, 0),
            gpu,
            k,
            layers,
            head: HeadW::from_weights(w),
            ple,
            s,
            ple_win,
            eps,
            rope_base,
            ctx,
            kv_hot: hot,
            hosts,
            host_spare: Vec::new(),
            tier: Default::default(),
            kv_slots,
            slotbufs,
            // the maps are emptied by the first submission
            slot_top: [u32::MAX; 2],
            step,
            scratch,
            states,
            caches,
            cmd: None,
            timed,
            span: false,
            skip: std::env::var("DECODE_SKIP").unwrap_or_default(),
            snap: None,
            sections: Vec::new(),
            res_final: 0,
            mtp,
            mtp_full_cell: std::env::var("MTP_FULL_CELL").is_ok_and(|v| v == "1"),
            cmd_mtp: None,
            ws,
            wscratch,
            gdn_stores,
            ple_store,
            cmd_win: [None, None, None, None],
            cmd_winq: [None, None, None, None],
            commit: 0,
            awaiting: 0,
            host: HostTimes::default(),
            elog: None,
            win_last: (0, 0),
            cmd_flush: None,
            h_src: HSrc::Zero,
            win_pos: 0,
            mtp_pos: 0,
            cmd_draft: HashMap::new(),
            cmd_quiet: None,
            short: None,
            slots: Vec::new(),
            slot_free: Vec::new(),
            ckpt_slots: checkpoint_slots(ctx),
            progress: None,
            pf: None,
            pf_last: (0, 0),
        };
        {
            // greedy parameters for the drafts (llama.cpp drafts with the top-1 candidate)
            let b = unsafe { d.step.bytes_mut() };
            let g = SampleParams::greedy();
            let o = STEP_MTP_PARAMS as usize;
            b[o..o + g.as_bytes().len()].copy_from_slice(g.as_bytes());
        }
        d.rerecord()?;
        let (sb, ctr) = (&d.scratch.buffer, d.s.hcf.counter);
        gpu.once(|r| r.fill(sb, ctr - sb.addr, 16, 0))?;
        let wb = &d.wscratch.buffer;
        gpu.once(|r| r.fill(wb, 0, wb.size, 0))?;
        d.reset()?;
        Ok(d)
    }
}

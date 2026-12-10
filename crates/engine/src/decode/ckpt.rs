//! Checkpoints of the sequence state and parking in host memory.

use super::*;

/// Fewest checkpoint slots per sequence (66 MB of host memory each). At 200K tokens this is one
/// checkpoint per roughly 8K tokens, the tuning that worked before 524K.
pub const CKPT_SLOTS_MIN: usize = 24;
/// Most checkpoint slots per sequence. 48 x 66 MB is about 3.1 GiB; with the 8 GiB parked-sequence
/// budget it leaves the host heap room for one full 524K sequence plus the 4 GiB safety margin.
pub const CKPT_SLOTS_MAX: usize = 48;
/// Checkpoint slots for a sequence: one per 8K tokens, clamped to [`CKPT_SLOTS_MIN`] and
/// [`CKPT_SLOTS_MAX`]. The decoder starts at the context maximum; a request lowers it to its own
/// prompt + output length, so a 200K conversation does not pay for the 524K maximum.
pub fn checkpoint_slots(tokens: u32) -> usize {
    ((tokens as usize) / 8192).clamp(CKPT_SLOTS_MIN, CKPT_SLOTS_MAX)
}
/// Host memory left free by checkpoints, parked sequences and the host blocks of a tiered cache.
pub(super) const HOST_KEEP: u64 = 4 << 30;

/// One checkpoint: the copies of [`Decoder::ckpt_parts`] and the bookkeeping that goes with them.
pub(super) struct Slot {
    len: u32,
    h_src: HSrc,
    mtp_pos: u32,
    pub(super) buf: Buffer,
}

/// A sequence moved out of the decoder ([`Decoder::park`]). Give it back to [`Decoder::unpark`] or
/// [`Decoder::unpark_drop`]: it owns host memory.
pub struct Parked {
    len: u32,
    /// Per cache: K cells, V cells and pooled keys — handed over: the pooled keys alone.
    kv: Vec<Buffer>,
    /// The sequence was longer than the ring of a tiered cache and took the decoder's host blocks
    /// along instead of a copy of its cells (TODO T5).
    handed: bool,
    /// Those host blocks, as [`Decoder`]'s `hosts`; empty when the decoder already runs on them
    /// again ([`Decoder::park_for`]).
    host: Vec<Buffer>,
    slots: Vec<Slot>,
}

impl Parked {
    /// Positions held.
    pub fn len(&self) -> u32 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }
    /// Number of checkpoints held.
    pub fn checkpoint_count(&self) -> usize {
        self.slots.len()
    }
    /// Whether the sequence holds host blocks of the tiered cache instead of a copy of its cells.
    pub fn handed(&self) -> bool {
        self.handed
    }
    /// Bytes of the host blocks a handed-over sequence holds (whole planes, whatever its length).
    pub fn host_bytes(&self) -> u64 {
        self.host.iter().map(|b| b.size).sum()
    }
    /// Host bytes held, without the host blocks of a handed-over sequence
    /// ([`Parked::host_bytes`]).
    pub fn bytes(&self) -> u64 {
        self.kv
            .iter()
            .chain(self.slots.iter().map(|s| &s.buf))
            .map(|b| b.size)
            .sum()
    }
}

impl<'g> Decoder<'g> {
    /// Checkpoint slots this decoder keeps (one per 8K sequence tokens, 24 to 48).
    pub fn ckpt_slots(&self) -> usize {
        self.ckpt_slots
    }

    /// Sets the checkpoint cap for the sequence about to run.
    pub fn set_ckpt_slots(&mut self, tokens: u32) {
        self.ckpt_slots = checkpoint_slots(tokens);
    }

    /// (source buffer, offset, bytes) of everything that cannot be cut back to an earlier sequence
    /// length: GDN states + conv windows, the PLE conv history, the final residual (the MTP block's
    /// hidden row of the last position) and the raw-key ring of every attention cache (trunk + MTP).
    /// K/V cells and pooled indexer keys need no copy: what lies beyond the sequence is rewritten
    /// before it is read, and a pooled key is rebuilt from the ring when its block closes.
    pub(super) fn ckpt_parts(&self) -> Vec<(&Buffer, u64, u64)> {
        let sc = &self.scratch.buffer;
        let mut v = vec![
            (&self.states.buffer, 0, self.states.buffer.size),
            (sc, self.ple_win - sc.addr, WIN_BYTES),
            (sc, self.res_final - sc.addr, 8192 * 4),
        ];
        let c = self.cache_layout();
        for b in &self.caches {
            v.push((b, c.ring(), 8 * 128 * 2));
        }
        v
    }

    /// Saves the recurrent state of the sequence as it is now (TODO 7.0 / 7.6) in a checkpoint slot
    /// (66 MB of host memory, one GPU copy). `len` = the sequence length, i.e. the position the next step
    /// decodes. [`Decoder::restore`] brings the decoder back to this point however far the sequence has
    /// grown since. At most [`Decoder::ckpt_slots`] are kept: when they are full, the one whose loss leaves the
    /// smallest gap goes (never the newest).
    ///
    /// Works after a reset, a step, a prefill chunk or an accepted window. The decoder is left in the
    /// form a plain step leaves it in — window columns committed, the hidden row of position `len - 1`
    /// in the step's final residual — which is also what `restore` re-creates, so decoding continues
    /// the same way from here whether or not a restore happened in between. After a window the MTP cache
    /// is one catch-up behind: `mtp_tok` = the token at position `len` if the MTP cache is in use (its
    /// cell is written as a by-product and rewritten by the next draft), `None` if it is not.
    pub fn checkpoint(&mut self, len: u32, mtp_tok: Option<u32>) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        let sc = &self.scratch.buffer;
        let dst = self.res_final - sc.addr;
        match self.h_src {
            HSrc::Zero => assert_eq!(len, 0),
            HSrc::Plain { next } => assert_eq!(len, next, "checkpoint at the sequence end"),
            HSrc::Chunk { next } => {
                assert_eq!(len, next, "checkpoint at the sequence end");
                let pf = self.pf.as_ref().unwrap();
                let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4 - pf.buf.addr;
                self.gpu.once(|r| r.copy(&pf.buf, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next };
            }
            HSrc::Win { pos0, n } => {
                assert_eq!(len, pos0 + n, "checkpoint at the sequence end");
                if let Some(tok) = mtp_tok {
                    self.draft(tok, len, 0)?;
                    self.mtp_pos = len;
                }
                let (sc, ws) = (&self.scratch.buffer, &self.wscratch.buffer);
                let src = self.win_last.1 + (n as u64 - 1) * 8192 * 4 - ws.addr;
                self.gpu.once(|r| r.copy(ws, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next: len };
            }
            // no hidden row (a chunk without MTP cells): fine as long as nobody drafts
            HSrc::Lost => {}
        }
        self.flush()?;
        let buf = match self.slots.iter().position(|s| s.len == len) {
            Some(i) => self.slots.remove(i).buf,
            None => {
                if self.slots.len() >= self.ckpt_slots {
                    // the slot whose removal joins the two smallest neighbouring gaps
                    let l = |i: usize| self.slots[i].len;
                    let i = (0..self.slots.len() - 1)
                        .min_by_key(|&i| l(i + 1) - if i == 0 { 0 } else { l(i - 1) })
                        .unwrap();
                    let b = self.slots.remove(i).buf;
                    self.slot_free.push(b);
                }
                match self.slot_free.pop() {
                    Some(b) => b,
                    None => {
                        let n: u64 = self.ckpt_parts().iter().map(|p| p.2).sum();
                        self.gpu.check_budget(Heap::Host, n, HOST_KEEP)?;
                        self.gpu.buffer(Heap::Host, n)?
                    }
                }
            }
        };
        let parts = self.ckpt_parts();
        let r = self.gpu.once(|r| {
            let mut o = 0;
            for (b, off, n) in &parts {
                r.copy(b, *off, &buf, o, *n);
                o += n;
            }
        });
        if let Err(e) = r {
            self.slot_free.push(buf);
            return Err(e);
        }
        let s = Slot {
            len,
            h_src: self.h_src,
            mtp_pos: self.mtp_pos,
            buf,
        };
        let at = self.slots.partition_point(|x| x.len < len);
        self.slots.insert(at, s);
        Ok(())
    }

    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }

    /// Sequence lengths of the checkpoints held, ascending.
    pub fn checkpoints(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.len).collect()
    }

    /// Number of checkpoints held.
    pub fn checkpoint_count(&self) -> usize {
        self.slots.len()
    }

    /// Drops the checkpoints beyond `len` (with `at`: the one at `len` too): call it when the sequence
    /// leaves the old one at `len`, they are no longer prefixes of it.
    pub fn checkpoint_trim(&mut self, len: u32, at: bool) {
        let keep = self
            .slots
            .partition_point(|s| s.len < len || (!at && s.len == len));
        for s in self.slots.drain(keep..) {
            self.slot_free.push(s.buf);
        }
    }

    /// Drops the checkpoint at `len`, if there is one.
    pub fn checkpoint_drop(&mut self, len: u32) {
        if let Some(i) = self.slots.iter().position(|s| s.len == len) {
            let b = self.slots.remove(i).buf;
            self.slot_free.push(b);
        }
    }

    /// Cuts the sequence back to the checkpoint at `len` ([`Decoder::checkpoint_at`]): the next step
    /// decodes that position, exactly as if the later tokens had never been decoded (pending window
    /// columns are dropped). Checkpoints stay; drop the later ones with [`Decoder::checkpoint_trim`] if
    /// the sequence continues differently.
    pub fn restore(&mut self, len: u32) -> Result<()> {
        let s = self
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// [`Decoder::restore`] from a checkpoint of a sequence that was just parked: the decoder still
    /// holds its cells, so a new sequence that shares the first `len` tokens can start there. (Of a
    /// sequence that was handed over it holds the ring only: the cells below `len` are copied from
    /// the parked host blocks, host → host.)
    pub fn restore_from(&mut self, p: &Parked, len: u32) -> Result<()> {
        let s = p
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        if p.handed {
            // the cells went with the parked sequence: the prefix that is kept is copied back
            // (the ring holds the cells it held)
            assert!(
                !p.host.is_empty(),
                "the decoder runs on this sequence's blocks"
            );
            let c = self.cache_layout();
            let n = u64::from(len) * crate::attn::KV_CELL_BYTES;
            self.gpu.once(|r| {
                for (src, dst) in p.host.iter().zip(&self.hosts) {
                    r.copy(src, c.hk(), dst, c.hk(), n);
                    r.copy(src, c.hv(), dst, c.hv(), n);
                }
            })?;
            self.tier_prefix(len);
        }
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    pub(super) fn restore_slot(gpu: &Gpu, parts: &[(&Buffer, u64, u64)], s: &Slot) -> Result<()> {
        gpu.once(|r| {
            let mut o = 0;
            for (b, off, n) in parts {
                r.copy(&s.buf, o, b, *off, *n);
                o += n;
            }
        })
    }

    /// Bytes per sequence position that [`Decoder::park`] copies (K/V cells and pooled keys of all
    /// caches; the pooled keys alone, 64 B per cache, when the sequence is handed over).
    pub fn park_bytes_per_token(&self) -> u64 {
        self.caches.len() as u64 * (2 * crate::attn::KV_CELL_BYTES + 64)
    }

    fn parked_cache_layout(&self, len: u32) -> (u64, u64) {
        (
            u64::from(len) * crate::attn::KV_CELL_BYTES,
            u64::from(len).div_ceil(4) * 256,
        )
    }

    /// Whether [`Decoder::park`] hands the host blocks over at this length instead of copying the
    /// cells: a tiered cache and a sequence longer than its ring (TODO T5).
    pub fn parks_handed(&self, len: u32) -> bool {
        self.kv_hot < self.ctx && len > self.kv_hot
    }

    /// Host bytes [`Decoder::park`] takes for the first `len` positions, without the host blocks
    /// of a handed-over sequence.
    pub(crate) fn park_size(&self, len: u32) -> u64 {
        let (cells, pooled) = self.parked_cache_layout(len);
        let cells = if self.parks_handed(len) { 0 } else { cells };
        (2 * cells + pooled) * self.caches.len() as u64
            + self
                .slots
                .iter()
                .filter(|s| s.len <= len)
                .map(|s| s.buf.size)
                .sum::<u64>()
    }

    /// Copies everything the decoder holds of the first `len` positions into host memory (TODO 7.6): the
    /// K/V cells and pooled indexer keys of every attention cache (trunk and MTP, 12.7 KB per position
    /// with Q8_0 cells) — and hands over the checkpoints up to `len`, which carry the rest (recurrent
    /// state, raw-key rings). The decoder keeps its state but has no checkpoints afterwards. A parked
    /// sequence can be resumed at any of its checkpoints, so take one at `len` first if its end matters.
    /// Fails with `OutOfBudget` when host memory is short; nothing is changed then.
    ///
    /// A sequence longer than the ring of a tiered cache is handed over instead (TODO T5): it takes
    /// the decoder's host blocks along, which hold all its cells, and only the pooled keys are
    /// copied. The decoder goes on with the spare host blocks or new ones (`OutOfBudget` as above)
    /// and keeps of the sequence what the ring holds: go on with [`Decoder::restore_from`],
    /// [`Decoder::reset`] or [`Decoder::unpark`].
    pub fn park(&mut self, len: u32) -> Result<Parked> {
        self.park_for(len, None)
    }

    /// [`Decoder::park`] when `next` is the parked sequence that [`Decoder::unpark`] brings back
    /// right after it: if both are handed over, the decoder takes `next`'s host blocks at once and
    /// needs no others in between.
    pub fn park_for(&mut self, len: u32, next: Option<&mut Parked>) -> Result<Parked> {
        assert!(len > 0);
        if self.parks_handed(len) {
            return self.park_handed(len, next);
        }
        let c = self.cache_layout();
        let (cells, pooled) = self.parked_cache_layout(len);
        let n = 2 * cells + pooled;
        self.gpu
            .check_budget(Heap::Host, n * self.caches.len() as u64, HOST_KEEP)?;
        let mut kv = Vec::new();
        for _ in &self.caches {
            match self.gpu.buffer(Heap::Host, n) {
                Ok(b) => kv.push(b),
                Err(e) => {
                    for b in kv {
                        self.gpu.free(b);
                    }
                    return Err(e);
                }
            }
        }
        // tiered: the cells come from host memory, which is made to hold all of them first
        let synced = if c.tiered() {
            self.tier_sync(len)
        } else {
            Ok(())
        };
        let r = synced.and_then(|_| {
            self.gpu.once(|r| {
                for (i, (src, dst)) in self.caches.iter().zip(&kv).enumerate() {
                    if c.tiered() {
                        r.copy(&self.hosts[i], c.hk(), dst, 0, cells);
                        r.copy(&self.hosts[i], c.hv(), dst, cells, cells);
                    } else {
                        r.copy(src, c.k(), dst, 0, cells);
                        r.copy(src, c.v(), dst, cells, cells);
                    }
                    r.copy(src, c.pooled(), dst, 2 * cells, pooled);
                }
            })
        });
        if let Err(e) = r {
            for b in kv {
                self.gpu.free(b);
            }
            return Err(e);
        }
        self.checkpoint_trim(len, false);
        Ok(Parked {
            len,
            kv,
            handed: false,
            host: Vec::new(),
            slots: std::mem::take(&mut self.slots),
        })
    }

    /// `n` host buffers of `size` bytes, or none.
    fn host_buffers(&self, size: u64, n: usize) -> Result<Vec<Buffer>> {
        let mut v = Vec::new();
        for _ in 0..n {
            match self.gpu.buffer(Heap::Host, size) {
                Ok(b) => v.push(b),
                Err(e) => {
                    for b in v {
                        self.gpu.free(b);
                    }
                    return Err(e);
                }
            }
        }
        Ok(v)
    }

    /// [`Decoder::park`] by handing the host blocks over.
    fn park_handed(&mut self, len: u32, next: Option<&mut Parked>) -> Result<Parked> {
        let c = self.cache_layout();
        let n = self.caches.len();
        let (_, pooled) = self.parked_cache_layout(len);
        // the blocks the decoder goes on with: those of the sequence that comes back, the spare
        // ones, or new ones
        let next = next.filter(|p| p.handed && !p.host.is_empty());
        let fresh = next.is_none() && self.host_spare.is_empty();
        let block = AttnCache::host_bytes(self.ctx);
        let need = (pooled + if fresh { block } else { 0 }) * n as u64;
        self.gpu.check_budget(Heap::Host, need, HOST_KEEP)?;
        let kv = self.host_buffers(pooled, n)?;
        let free = |g: &Gpu, v: Vec<Buffer>| v.into_iter().for_each(|b| g.free(b));
        let mut set = Vec::new();
        if fresh {
            match self.host_buffers(block, n) {
                Ok(s) => set = s,
                Err(e) => {
                    free(self.gpu, kv);
                    return Err(e);
                }
            }
        }
        let r = self.tier_sync(len).and_then(|_| {
            self.gpu.once(|r| {
                for (src, dst) in self.caches.iter().zip(&kv) {
                    r.copy(src, c.pooled(), dst, 0, pooled);
                }
            })
        });
        if let Err(e) = r {
            free(self.gpu, kv);
            free(self.gpu, set);
            return Err(e);
        }
        let came_back = match next {
            Some(p) => {
                set = std::mem::take(&mut p.host);
                Some(p.len)
            }
            None if !fresh => {
                set = std::mem::take(&mut self.host_spare);
                None
            }
            None => None,
        };
        let host = self.hosts_swap(set);
        match came_back {
            // host memory holds the other sequence, as `unpark` will find it
            Some(l) => self.tier_replaced(l),
            None => self.tier_handed(),
        }
        self.checkpoint_trim(len, false);
        let p = Parked {
            len,
            kv,
            handed: true,
            host,
            slots: std::mem::take(&mut self.slots),
        };
        match self.rerecord_all() {
            Ok(()) => Ok(p),
            Err(e) => {
                self.unpark_drop(p);
                Err(e)
            }
        }
    }

    /// Puts a parked sequence back in place of the current one, whose checkpoints are dropped. The
    /// decoder then stands nowhere: [`Decoder::restore`] one of the parked checkpoints next.
    pub fn unpark(&mut self, p: Parked) -> Result<()> {
        let len = p.len;
        self.unpark_prefix(p, len)
    }

    pub(crate) fn unpark_prefix(&mut self, mut p: Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let c = self.cache_layout();
        let (stride, full_pooled) = self.parked_cache_layout(p.len);
        let (cells, pooled) = self.parked_cache_layout(len);
        assert_eq!(p.kv.len(), self.caches.len());
        if p.handed {
            // Handed over (TODO T5): its host blocks take the place of the decoder's, which become
            // the spare ones. Nothing but the pooled keys is copied; the cells come back into the
            // ring when the next submission asks for them (`tier_before`).
            assert!(c.tiered(), "parked by another decoder");
            assert_eq!(p.kv[0].size, full_pooled, "parked by another decoder");
            let mut r = Ok(());
            if !p.host.is_empty() {
                let old = self.hosts_swap(std::mem::take(&mut p.host));
                if self.host_spare.is_empty() {
                    self.host_spare = old;
                } else {
                    for b in old {
                        self.gpu.free(b);
                    }
                }
                r = self.rerecord_all();
            }
            let r = r.and_then(|_| {
                self.gpu.once(|r| {
                    for (dst, src) in self.caches.iter().zip(&p.kv) {
                        r.copy(src, 0, dst, c.pooled(), pooled);
                    }
                })
            });
            return self.unparked(p, len, r);
        }
        assert_eq!(
            p.kv[0].size,
            2 * stride + full_pooled,
            "parked by another decoder"
        );
        let r = self.gpu.once(|r| {
            for (i, (dst, src)) in self.caches.iter().zip(&p.kv).enumerate() {
                if c.tiered() {
                    r.copy(src, 0, &self.hosts[i], c.hk(), cells);
                    r.copy(src, stride, &self.hosts[i], c.hv(), cells);
                } else {
                    r.copy(src, 0, dst, c.k(), cells);
                    r.copy(src, stride, dst, c.v(), cells);
                }
                r.copy(src, 2 * stride, dst, c.pooled(), pooled);
            }
        });
        self.unparked(p, len, r)
    }

    /// The end of [`Decoder::unpark`]: `r` = how its copies went.
    fn unparked(&mut self, p: Parked, len: u32, r: Result<()>) -> Result<()> {
        if self.kv_hot < self.ctx {
            // whatever the copy did, the rings hold nothing of the sequence in host memory
            self.tier_replaced(len);
        }
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.awaiting = 0;
        self.h_src = HSrc::Lost;
        for b in p.kv {
            self.gpu.free(b);
        }
        self.slots = p.slots;
        // A failed copy can leave a mixture of the two sequences in VRAM.
        self.checkpoint_trim(if r.is_ok() { len } else { 0 }, r.is_err());
        self.trim_free_slots();
        r
    }

    /// Releases the memory of a parked sequence that will not come back.
    /// The host blocks of a handed-over sequence become the spare ones if there are none.
    pub fn unpark_drop(&mut self, p: Parked) {
        for b in p.kv {
            self.gpu.free(b);
        }
        if self.host_spare.is_empty() {
            self.host_spare = p.host;
        } else {
            for b in p.host {
                self.gpu.free(b);
            }
        }
        self.slot_free.extend(p.slots.into_iter().map(|s| s.buf));
        self.trim_free_slots();
    }

    fn trim_free_slots(&mut self) {
        while self.slot_free.len() + self.slots.len() > self.ckpt_slots {
            let b = self.slot_free.pop().unwrap();
            self.gpu.free(b);
        }
    }
}

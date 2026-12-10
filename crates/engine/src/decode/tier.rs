//! Tiered K/V cache (TODO T2): the planes on the card are rings of `kv_hot` cells, host memory holds
//! every cell, and the kernels read a cell from host memory once it lies `kv_hot` − [`HOT_AHEAD`]
//! positions behind the position of their column 0 (`attn_sparse.comp`). This file keeps both sides
//! valid for that rule: cells are copied card → host before the ring can overwrite them, and ring slots
//! are filled back from host memory when the sequence is cut back.
//!
//! Per cache group (the 10 trunk caches, which are written together, and the MTP cache, which has its
//! own position): host memory holds the sequence's cells `< m`; the ring holds the cells `lo .. hi`
//! (cell `c` in slot `c % hot`), at most `hot` of them. Before a kernel runs at `pos` and writes `n`
//! cells ([`Decoder::tier_before`]), with `t = pos + HOT_AHEAD − hot`:
//!
//! - the ring must hold `t .. pos`. It does while positions only grow. After a cut back the cells below
//!   `lo` are missing (later cells took their slots) and `t .. lo` is filled back from host memory;
//! - host memory must hold the cells below `t`. Kept by mirroring in grains of 1,024 cells, so that
//!   `m > pos − 1024`, with a ring of at least [`crate::attn::HOT_MIN`] = 4,096 cells.
//!
//! The write of `pos .. pos + n` then takes the slots of the cells below `pos + n − hot`, which are
//! below `m` for `n` ≤ 1,088 (a padded chunk), so `lo ≤ m` always: what leaves the ring is in host
//! memory.
//!
//! The kernels are the plain ones while a submission ends at or below [`crate::attn::shallow_limit`]
//! (TODO T3): no cell is cold by the rule above and cell `c` is in slot `c` there, so nothing changes
//! for this file.
//!
//! Parking (TODO T5): a sequence longer than the ring is parked by handing its host blocks over
//! ([`Decoder::park`]) — the cells are not copied. The decoder goes on with other host blocks (the
//! spare ones, new ones, or those of the sequence that comes back), which hold nothing: `m` = 0 with
//! the ring as it was, until a restore inside the parked sequence copies the prefix it keeps
//! ([`Decoder::restore_from`]), a reset empties the sequence, or a parked sequence takes its place
//! ([`Decoder::tier_replaced`]: its cells come back into the ring by the refill above).

use super::*;
use crate::attn::HOT_AHEAD;

/// See the module text.
#[derive(Clone, Copy, Default)]
pub(super) struct Tier {
    m: u32,
    lo: u32,
    hi: u32,
}

/// A range of cells to copy.
type Cells = Option<(u32, u32)>;

impl Tier {
    /// The copies to make before kernels run at `pos ..` and write `pos .. pos + n`: (host → ring,
    /// ring → host), in that order. The state is advanced as if they and the write were made.
    fn before(&mut self, hot: u32, pos: u32, n: u32) -> (Cells, Cells) {
        if self.hi > pos {
            // cut back: the ring's cells from `pos` on are not the sequence's
            self.lo = self.lo.min(pos);
        } else if self.hi < pos {
            // nothing of the sequence's end is in the ring (after `tier_replaced`)
            self.lo = pos;
        }
        self.hi = pos;
        let t = (pos + HOT_AHEAD).saturating_sub(hot);
        let mut refill = None;
        if self.lo > t {
            refill = Some((t, self.lo));
            self.lo = t;
        }
        let grain = pos / GRAIN * GRAIN;
        let mut mirror = None;
        if grain > self.m.max(self.lo) {
            mirror = Some((self.m.max(self.lo), grain));
        }
        self.m = grain;
        self.hi = pos + n;
        self.lo = self.lo.max(self.hi.saturating_sub(hot));
        (refill, mirror)
    }

    /// The ring → host copy after which host memory holds the cells below `len` (those of them the
    /// ring has: the others were never written).
    fn sync(&mut self, len: u32) -> Cells {
        let r = (self.m.max(self.lo), len.min(self.hi));
        self.m = self.m.max(len);
        (r.0 < r.1).then_some(r)
    }

    /// Host memory holds the cells below `len` of a sequence and the ring nothing of it.
    fn replaced(len: u32) -> Tier {
        Tier {
            m: len,
            lo: 0,
            hi: 0,
        }
    }

    /// The host blocks went away with a parked sequence: the new ones hold nothing, the ring is as
    /// it was. The sequence cannot go on from here (its cold cells are gone) until [`Tier::prefix`].
    fn handed(&mut self) {
        self.m = 0;
    }

    /// Host memory was given the sequence's cells below `len` again, and the sequence is cut back
    /// to `len` or below.
    fn prefix(&mut self, len: u32) {
        self.m = len;
    }
}

pub(super) const TRUNK: usize = 0;
pub(super) const MTP: usize = 1;
const GRAIN: u32 = 1024;

impl<'g> Decoder<'g> {
    /// Cells per K/V plane on the card: the ring of a tiered cache, `None` when every cell is there.
    pub fn kv_hot(&self) -> Option<u32> {
        (self.kv_hot < self.ctx).then_some(self.kv_hot)
    }

    /// The layout of every cache, relative to its buffers (`base` = 0; host offsets from `hk` / `hv`).
    pub(super) fn cache_layout(&self) -> AttnCache {
        AttnCache {
            ctx: self.ctx,
            base: 0,
            hot: self.kv_hot,
            host: 0,
            slots: self.kv_slots,
            slot: 0,
        }
    }

    /// Slot cache (TODO T3): empties the maps of the group's caches — no block has a slot then.
    fn slots_clear(&self, which: usize) -> Result<()> {
        let c = self.cache_layout();
        let n = self.slotbufs.len();
        let group = if which == TRUNK { 0..n - 1 } else { n - 1..n };
        self.gpu.once(|r| {
            for b in &self.slotbufs[group] {
                r.fill(b, 0, 16, 0);
                r.fill(b, 16, c.s_head_bytes() - 16, u32::MAX);
            }
        })
    }

    /// Copies the K and V cells `from .. to` (at most a ring) of the group's caches between ring and
    /// host memory.
    fn tier_copy(&self, which: usize, from: u32, to: u32, to_host: bool) -> Result<()> {
        if from >= to {
            return Ok(());
        }
        let (hot, c) = (self.kv_hot, self.cache_layout());
        assert!(to - from <= hot, "more cells than the ring holds");
        let cell = crate::attn::KV_CELL_BYTES;
        // (first cell, cells) of the pieces that are contiguous in the ring
        let mut pieces = Vec::new();
        let mut at = from;
        while at < to {
            let n = (to - at).min(hot - at % hot);
            pieces.push((at, n));
            at += n;
        }
        let n = self.caches.len();
        let group = if which == TRUNK { 0..n - 1 } else { n - 1..n };
        self.gpu.once(|r| {
            for i in group {
                let (card, host) = (&self.caches[i], &self.hosts[i]);
                for (co, ho) in [(c.k(), c.hk()), (c.v(), c.hv())] {
                    for &(at, n) in &pieces {
                        let (a, b) = (co + u64::from(at % hot) * cell, ho + u64::from(at) * cell);
                        if to_host {
                            r.copy(card, a, host, b, u64::from(n) * cell);
                        } else {
                            r.copy(host, b, card, a, u64::from(n) * cell);
                        }
                    }
                }
            }
        })
    }

    /// Call before a submission whose attention kernels of group `which` run at positions `pos ..` and
    /// write the cells `pos .. pos + n` (the sequence holds the cells below `pos`). No-op when the
    /// cache is not tiered.
    pub(super) fn tier_before(&mut self, which: usize, pos: u32, n: u32) -> Result<()> {
        if self.kv_hot == self.ctx {
            return Ok(());
        }
        // TODO T3: the plain kernels while they are the same bits; a change of form drops the recordings
        let a = &mut self.k.attn;
        let shallow = !a.shallow_off && crate::attn::shallow_next(a.shallow, self.kv_hot, pos + n);
        if shallow != a.shallow {
            a.shallow = shallow;
            self.rerecord_all()?;
        }
        if self.kv_slots != 0 {
            // A slot holds a block of the sequence it was filled on. Blocks get slots only when they are
            // whole below `position of column 0 + HOT_AHEAD − ring`; `slot_top` is the highest such
            // bound so far. A cut back to a position at or above it rewrites no cell that has a slot;
            // one below it (or another sequence in host memory, `tier_replaced`) empties the map.
            if pos < self.slot_top[which] {
                self.slots_clear(which)?;
                self.slot_top[which] = 0;
            }
            let top = (pos + n + HOT_AHEAD).saturating_sub(self.kv_hot);
            self.slot_top[which] = self.slot_top[which].max(top);
        }
        let mut t = self.tier[which];
        let (refill, mirror) = t.before(self.kv_hot, pos, n);
        if let Some((from, to)) = refill {
            self.tier_copy(which, from, to, false)?;
        }
        if let Some((from, to)) = mirror {
            self.tier_copy(which, from, to, true)?;
        }
        self.tier[which] = t;
        Ok(())
    }

    /// Host memory then holds the cells below `len` of every cache (for [`Decoder::park`]).
    pub(super) fn tier_sync(&mut self, len: u32) -> Result<()> {
        for which in [TRUNK, MTP] {
            let mut t = self.tier[which];
            if let Some((from, to)) = t.sync(len) {
                self.tier_copy(which, from, to, true)?;
            }
            self.tier[which] = t;
        }
        Ok(())
    }

    /// Host memory was given the cells below `len` of another sequence ([`Decoder::unpark`]): the
    /// rings hold nothing of it.
    pub(super) fn tier_replaced(&mut self, len: u32) {
        // the slots hold blocks of the sequence that was replaced: the next submission empties the maps
        self.slot_top = [u32::MAX; 2];
        self.tier = [Tier::replaced(len); 2];
    }

    /// The host blocks were handed over with the sequence ([`Decoder::park`]) and the ones in
    /// their place hold nothing.
    pub(super) fn tier_handed(&mut self) {
        for t in &mut self.tier {
            t.handed();
        }
    }

    /// The host blocks were given the cells below `len` of the sequence that was handed over
    /// ([`Decoder::restore_from`]), which is cut back to `len`.
    pub(super) fn tier_prefix(&mut self, len: u32) {
        for t in &mut self.tier {
            t.prefix(len);
        }
    }

    /// Puts `set` in place of the host blocks and gives back the old ones. Every cache gets its
    /// block's address; the recorded command buffers still hold the old ones, so
    /// [`Decoder::rerecord_all`] has to follow.
    pub(super) fn hosts_swap(&mut self, set: Vec<Buffer>) -> Vec<Buffer> {
        assert_eq!(
            set.len(),
            self.hosts.len(),
            "host blocks of another decoder"
        );
        let old = std::mem::replace(&mut self.hosts, set);
        let mut at = self.hosts.iter().map(|b| b.addr);
        for l in &mut self.layers {
            if let Mixer::Attn(_, c) = &mut l.mixer {
                c.host = at.next().unwrap();
            }
        }
        self.mtp.cache.host = at.next().unwrap();
        assert!(at.next().is_none());
        old
    }

    /// Bytes of the spare host blocks: a set that a parked sequence left behind when it came back,
    /// kept for the next sequence that is handed over.
    pub fn host_spare_bytes(&self) -> u64 {
        self.host_spare.iter().map(|b| b.size).sum()
    }

    /// Releases the spare host blocks.
    pub fn host_spare_drop(&mut self) {
        for b in self.host_spare.drain(..) {
            self.gpu.free(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (the sequence, its cells in host memory, handed over)
    type Parked = (Vec<u32>, Vec<(u32, u32)>, bool);

    /// A cache as the kernels see it: ring slots and host cells hold (cell, version); `seq[c]` = the
    /// version of cell `c` of the sequence.
    struct Model {
        hot: u32,
        t: Tier,
        seq: Vec<u32>,
        ring: Vec<(u32, u32)>,
        host: Vec<(u32, u32)>,
        version: u32,
        /// Cells read from host memory, refills, mirrors, cells read by the plain kernels, changes
        /// of form.
        seen: [u64; 5],
        /// The plain kernels run (TODO T3): slot = cell, nothing read from host memory.
        shallow: bool,
    }

    impl Model {
        fn copy(&mut self, r: Option<(u32, u32)>, to_host: bool) {
            let Some((from, to)) = r else { return };
            assert!(to - from <= self.hot);
            for c in from..to {
                let slot = (c % self.hot) as usize;
                if to_host {
                    self.host[c as usize] = self.ring[slot];
                } else {
                    self.ring[slot] = self.host[c as usize];
                }
            }
        }

        /// One submission at `pos`: `n` cells written, then columns at `pos + col` (col < `n`) read
        /// every cell up to their own position by the kernels' rule with column 0 at `base`.
        fn run(&mut self, pos: u32, n: u32, bases: &[u32]) {
            assert_eq!(self.seq.len() as u32, pos);
            let next = crate::attn::shallow_next(self.shallow, self.hot, pos + n);
            self.seen[4] += (next != self.shallow) as u64;
            self.shallow = next;
            assert!(!next || (pos + n <= self.hot && pos + n <= 131072));
            let (refill, mirror) = self.t.before(self.hot, pos, n);
            self.seen[1] += refill.is_some() as u64;
            self.seen[2] += mirror.is_some() as u64;
            self.copy(refill, false);
            self.copy(mirror, true);
            for c in pos..pos + n {
                self.version += 1;
                self.seq.push(self.version);
                self.ring[(c % self.hot) as usize] = (c, self.version);
            }
            for &base in bases {
                assert!(base >= pos && base < pos + n);
                // a round of the kernel covers columns base .. base + 63
                let last = (base + 63).min(pos + n - 1);
                for c in 0..=last {
                    let got = if self.shallow {
                        self.seen[3] += 1;
                        self.ring[c as usize]
                    } else if c + self.hot < base + HOT_AHEAD {
                        self.seen[0] += 1;
                        self.host[c as usize]
                    } else {
                        self.ring[(c % self.hot) as usize]
                    };
                    assert_eq!(
                        got,
                        (c, self.seq[c as usize]),
                        "cell {c} read at base {base}"
                    );
                }
            }
        }

        /// The sequence is cut back to `len` (rejected columns, a restore).
        fn cut(&mut self, len: u32) {
            self.seq.truncate(len as usize);
        }
    }

    #[test]
    fn ring_and_host_hold_what_the_kernels_read() {
        let mut seed = 3u32;
        let mut rnd = move |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % n
        };
        for hot in [4096u32, 8192] {
            let ctx = 40_000u32;
            let mut m = Model {
                hot,
                t: Tier::default(),
                seq: Vec::new(),
                ring: vec![(u32::MAX, 0); hot as usize],
                host: vec![(u32::MAX, 0); ctx as usize],
                version: 0,
                seen: [0; 5],
                shallow: true,
            };
            let mut parked: Option<Parked> = None;
            // handovers, of which: the decoder went on inside the parked sequence
            let mut handed = [0u32; 2];
            for _ in 0..6000 {
                let pos = m.seq.len() as u32;
                match rnd(100) {
                    // prefill chunk of 1 … 1024 tokens, rounds of 64 columns
                    0..=9 if pos + 1100 < ctx => {
                        let n = 1 + rnd(1024);
                        let bases: Vec<u32> = (0..n).step_by(64).map(|b| pos + b).collect();
                        m.run(pos, n, &bases);
                    }
                    // window of 1 … 4 columns, some rejected
                    10..=69 if pos + 4 < ctx => {
                        let cols = 1 + rnd(4);
                        m.run(pos, cols, &[pos]);
                        m.cut(pos + rnd(cols + 1));
                    }
                    // restore to an earlier length, near or far
                    70..=74 if pos > 0 => {
                        let back = if rnd(2) == 0 {
                            rnd(pos + 1)
                        } else {
                            rnd(300.min(pos + 1))
                        };
                        m.cut(pos - back);
                    }
                    // park the sequence, or bring the parked one back at a prefix
                    75..=79 if pos > 0 => match parked.take() {
                        None => {
                            let r = m.t.sync(pos);
                            m.copy(r, true);
                            if rnd(2) == 0 {
                                // handed over (TODO T5; the decoder does it above `hot` cells, the
                                // rule holds at any length): the decoder goes on with host blocks
                                // that hold nothing, from a prefix of the parked sequence or from 0
                                let blank = vec![(u32::MAX, 0); ctx as usize];
                                let cells = std::mem::replace(&mut m.host, blank);
                                m.t.handed();
                                handed[0] += 1;
                                let keep = if rnd(2) == 0 { rnd(pos + 1) } else { 0 };
                                if keep > 0 {
                                    let k = keep as usize;
                                    m.host[..k].copy_from_slice(&cells[..k]);
                                    m.t.prefix(keep);
                                    handed[1] += 1;
                                }
                                parked = Some((m.seq.clone(), cells, true));
                                m.cut(keep);
                            } else {
                                parked =
                                    Some((m.seq.clone(), m.host[..pos as usize].to_vec(), false));
                            }
                        }
                        Some((seq, cells, true)) => {
                            // its host blocks take the place of the decoder's
                            m.host = cells;
                            m.t = Tier::replaced(seq.len() as u32);
                            m.seq = seq;
                            let keep = rnd(m.seq.len() as u32 + 1);
                            m.cut(keep);
                        }
                        Some((seq, cells, false)) => {
                            m.host[..cells.len()].copy_from_slice(&cells);
                            m.t = Tier::replaced(cells.len() as u32);
                            m.seq = seq;
                            let keep = rnd(m.seq.len() as u32 + 1);
                            m.cut(keep);
                        }
                    },
                    _ if pos + 1 < ctx => m.run(pos, 1, &[pos]),
                    _ => m.cut(0),
                }
            }
            let forms = hot == 4096 || (m.seen[3] > 10_000 && m.seen[4] > 4);
            assert!(
                m.seen[0] > 10_000 && m.seen[1] > 20 && m.seen[2] > 100 && forms,
                "the run did not exercise the tier: {:?}",
                m.seen
            );
            assert!(
                handed[0] > 10 && handed[1] > 3,
                "the run handed no host blocks over: {handed:?}"
            );
            println!("ring {hot}: {:?}, handed over {handed:?}", m.seen);
        }
    }
}

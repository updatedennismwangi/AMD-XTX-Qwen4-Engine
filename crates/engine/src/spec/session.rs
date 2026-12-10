//! What the decoder holds between requests: the live sequence, its checkpoints, parked sequences.

use super::*;

/// What the decoder still holds from the last requests (TODO 7.0 / 7.6): give the same one to every
/// [`generate_in`] call on a decoder and a request whose prompt starts like an earlier one only decodes
/// the rest.
///
/// A request resumes from the end of the last sequence (prompt + produced tokens) when its prompt
/// contains all of it, otherwise from the latest of the decoder's checkpoints inside the common prefix.
/// Checkpoints are taken at the end of every prompt (all but its final token), every
/// [`Config::ckpt_every`] prompt tokens and every [`Config::ckpt_gen`] produced tokens. They matter
/// because the recurrent state (GDN, conv windows, PLE history) cannot be cut back, and the normal next
/// request does leave the old sequence early: the chat template re-renders an assistant turn with its
/// thinking and content trimmed.
///
/// Besides the live sequence the session keeps up to [`Config::park`] older ones in host memory
/// ([`Decoder::park`]): when a request shares little with the live sequence (another conversation, a
/// sub-agent, a rewritten history) the live one is parked instead of lost, and a request that
/// continues a parked one gets it back for the cost of a copy.
///
/// With a tiered K/V cache (contexts above 131072) a live sequence longer than the ring is not
/// copied: it takes the decoder's host blocks along and gives them back when it returns (TODO T5,
/// [`Decoder::park`]), for the cost of a ring refill. Such blocks are whole planes (2,992 MiB for
/// the 11 caches at 262144) whatever the sequence's length, so the shelf holds one sequence of this
/// kind at most, outside the byte budget below: the engine then has two sets of host blocks, the
/// decoder's and the parked one's (or a spare set once the parked one is back).
#[derive(Default)]
pub struct Session {
    /// Every token of the last sequence with a known id.
    pub(super) seq: Vec<u32>,
    /// The decoder holds the state of `seq[..fed]`.
    pub(super) fed: usize,
    /// The MTP cache was kept in step (speculation on).
    pub(super) spec: bool,
    /// Length of the last prompt.
    pub(super) np: usize,
    pub(super) shelf: Vec<Shelved>,
    pub(super) clock: u64,
}

/// A sequence in host memory.
pub(super) struct Shelved {
    /// The tokens whose state is parked.
    pub(super) seq: Vec<u32>,
    pub(super) spec: bool,
    pub(super) p: Parked,
    pub(super) used: u64,
}

impl Shelved {
    pub(super) fn bytes(&self) -> u64 {
        self.p.bytes() + self.seq.capacity() as u64 * 4
    }
}

/// A parked sequence must reach this much further into the prompt than the live one to be swapped in,
/// and a live sequence must lose this many tokens to be worth parking (a swap costs two copies of
/// 12.7 KB per token; a prefill chunk decodes about 2,400 tokens per second).
pub(super) const SWAP_MIN: usize = 1024;

// Includes parked token IDs, checkpoint buffers and the packed attention caches (of a handed-over
// sequence the pooled keys); not the host blocks of a handed-over sequence, of which the shelf
// holds one set. Eight GiB holds one full 524K sequence (K/V + 48 checkpoints) or two to three
// shorter ones; the fast all-KV prefill makes an evicted sequence cheap to rebuild.
const PARK_BUDGET: u64 = 8 << 30;

/// One parked conversation for the management console.
#[derive(Clone, Debug)]
pub struct ParkedInfo {
    pub tokens: usize,
    pub used: u64,
    pub spec: bool,
    /// K/V + checkpoint bytes; excludes handed-over host planes.
    pub bytes: u64,
    pub host_bytes: u64,
    pub checkpoints: usize,
}

impl Session {
    /// Parked conversations, oldest first.
    pub fn parked_info(&self) -> Vec<ParkedInfo> {
        self.shelf
            .iter()
            .map(|s| ParkedInfo {
                tokens: s.seq.len(),
                used: s.used,
                spec: s.spec,
                bytes: s.bytes(),
                host_bytes: s.p.host_bytes(),
                checkpoints: s.p.checkpoint_count(),
            })
            .collect()
    }

    /// Releases every parked conversation and keeps the live sequence.
    pub fn clear_parked(&mut self, dec: &mut Decoder) {
        for s in self.shelf.drain(..) {
            dec.unpark_drop(s.p);
        }
    }

    pub(super) fn make_room(
        &mut self,
        dec: &mut Decoder,
        limit: usize,
        bytes: u64,
        keep: Option<u64>,
        handed: bool,
    ) -> bool {
        let protected = self.shelf.iter().find(|s| Some(s.used) == keep);
        if bytes + protected.map_or(0, Shelved::bytes) > PARK_BUDGET {
            return false;
        }
        // One handed-over sequence at most: an older one goes, and its host blocks are the spare
        // ones the decoder goes on with.
        while handed
            && let Some(i) = (self.shelf.iter()).position(|s| s.p.handed() && Some(s.used) != keep)
        {
            dec.unpark_drop(self.shelf.remove(i).p);
        }
        // The protected sequence is about to leave the shelf.
        while self.parked_bytes() + bytes > PARK_BUDGET
            || self.shelf.len() >= limit.saturating_add(usize::from(keep.is_some()))
        {
            let i = self
                .shelf
                .iter()
                .position(|s| Some(s.used) != keep)
                .unwrap();
            dec.unpark_drop(self.shelf.remove(i).p);
        }
        true
    }

    /// Forgets the live sequence: the next request decodes its whole prompt (or resumes a parked one).
    pub fn clear(&mut self) {
        self.seq.clear();
        self.fed = 0;
        self.np = 0;
    }

    /// Releases the parked sequences. Call it before the decoder is destroyed.
    pub fn destroy(mut self, dec: &mut Decoder) {
        for s in self.shelf.drain(..) {
            dec.unpark_drop(s.p);
        }
    }

    /// Host bytes of the parked sequences, without the host blocks of a handed-over one
    /// ([`Session::parked_host_bytes`]).
    pub fn parked_bytes(&self) -> u64 {
        self.shelf.iter().map(Shelved::bytes).sum()
    }

    /// Bytes of the host blocks that handed-over sequences hold (TODO T5).
    pub fn parked_host_bytes(&self) -> u64 {
        self.shelf.iter().map(|s| s.p.host_bytes()).sum()
    }
}

/// [`Decoder::checkpoint`] with the bookkeeping; a checkpoint that finds no host memory is skipped.
/// When the slots are full, the checkpoint whose loss joins the two smallest neighbouring gaps makes
/// room — but never the one at `pin` (the end of this request's prompt: the most likely place for the
/// next request to resume) and never the newest.
pub(super) fn checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    pin: usize,
) -> Result<()> {
    let t = Instant::now();
    let l = dec.checkpoints();
    if l.len() >= dec.ckpt_slots() && !l.contains(&(len as u32)) {
        let gone = (0..l.len() - 1)
            .filter(|&i| l[i] as usize != pin)
            .min_by_key(|&i| l[i + 1] - if i == 0 { 0 } else { l[i - 1] });
        if let Some(i) = gone {
            dec.checkpoint_drop(l[i]);
        }
    }
    match dec.checkpoint(len as u32, mtp_tok) {
        Ok(()) => st.ckpts += 1,
        Err(gpu::Error::OutOfBudget { .. }) => {}
        Err(e) => return Err(e),
    }
    st.ckpt_s += t.elapsed().as_secs_f64();
    Ok(())
}

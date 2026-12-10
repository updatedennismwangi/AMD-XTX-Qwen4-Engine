//! The generation loop.

use super::*;

/// [`generate`] that decodes only the part of `prompt` the decoder does not hold yet (see [`Session`]).
/// `sess` must be the session of the last call on `dec` (a fresh one = start from an empty sequence).
/// The result is the same as from an empty sequence: every resumed state is the state those tokens
/// leave behind.
pub fn generate_in(
    w: &model::Weights,
    dec: &mut Decoder,
    sess: &mut Session,
    prompt: &[u32],
    mut rng: Option<&mut Mt19937>,
    mut cfg: Config,
) -> Result<Generated> {
    let t0 = Instant::now();
    assert!(!prompt.is_empty() && cfg.n > 0);
    cfg.depth.check();
    assert!(cfg.params.n_hist as usize <= crate::sample::MAX_HIST);
    let ple = |seq: &[u32], cur: u32| {
        let n = seq.len();
        let prev = [
            n.checked_sub(1).map(|i| seq[i]),
            n.checked_sub(2).map(|i| seq[i]),
        ];
        model::ple::embedding(w, &model::ple::rows(&w.cfg, cur, prev))
    };
    let spec = cfg.depth.drafts() > 0;
    let mut st = Stats::default();
    let mut drafts_log = Vec::new();
    let mut first_logits = None;
    let np = prompt.len();
    // TODO C2 / C3 / C7: request-local suffix index, built over the prompt beside the prompt's GPU work
    let index = cfg.suffix.map(|_| {
        let p = prompt.to_vec();
        std::thread::spawn(move || suffix::SuffixIndex::over(p))
    });
    let plan = images::Plan::new(prompt, cfg.images);
    let start = resume(dec, sess, &mut st, plan.ident(prompt), spec, cfg.park)?;
    // Checkpoint memory follows the actual sequence, not the configured maximum: a 200K chat does
    // not pay for the 524K server's 48 checkpoint slots.
    let seq_len = (np + cfg.n).min(dec.ctx as usize) as u32;
    dec.set_ckpt_slots(seq_len);
    plan.place(dec, start, np, cfg.prefill);
    // whatever is in the context is likely to be produced again: make it draftable
    for &t in prompt {
        dec.shortlist_add(t);
    }
    // No prediction is read from a prompt token but the last: no LM head, no sampler. Whole groups of
    // MAX_COLS tokens go through one quiet window (TODO 7.1: every weight read once per group, columns
    // bit-identical to steps); the rest, and always the last of them, through quiet steps, which leave
    // the state committed and the MTP cache level with the sequence for the checkpoint below.
    let mut pos = start;
    let mut last_ck = start;
    // The chunk at `pos`: everything up to the last prompt token, at most PF_MAX. About 74 ms of a chunk
    // do not depend on its size (expert and dense weight decode, TODO 7.7), so few large chunks beat many
    // small, and below CHUNK_MIN tokens the quiet windows are cheaper (≈ 2.3 ms per token).
    const CHUNK_MIN: usize = 40;
    let chunk_at = |pos: usize| (np - 1).saturating_sub(pos).min(pf_max() as usize);
    let gather = |pos: usize, n: usize| -> Vec<f32> {
        (pos..pos + n)
            .into_par_iter()
            .flat_map_iter(|i| ple(&prompt[..i], prompt[i]))
            .collect()
    };
    // PLE rows of the next chunk, gathered on the host while the GPU runs the current one
    let mut ahead: Option<(usize, usize, Vec<f32>)> = None;
    let gone = || {
        cfg.cancel
            .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    };
    while pos < np - 1 {
        dec.report_progress(pos, np);
        if gone() {
            // Each completed iteration leaves the decoder at pos. Keep the next
            // token too, as parking a speculative window can need it for catch-up.
            plan.keep(sess, prompt, pos, spec);
            st.prompt_s = t0.elapsed().as_secs_f64();
            return Ok(Generated {
                tokens: Vec::new(),
                eog: false,
                stats: st,
                drafts: drafts_log,
                first_logits,
                cancelled: true,
            });
        }
        // Prefill chunks first (TODO 7.1), of any size (7.7). A chunk with MTP cells needs the hidden
        // row of the position before it: after a window (a resumed sequence) one quiet step comes first.
        let left = np - 1 - pos;
        let chunk = chunk_at(pos);
        let fits = cfg.prefill && dec.prefill_fits(pos as u32, chunk as u32);
        let (rows, want_chunk) = plan.chunk(pos, chunk, fits, CHUNK_MIN);
        if want_chunk && (!spec || dec.prefill_ready(pos as u32)) {
            let ples = match ahead.take() {
                Some((p, n, v)) if p == pos && n == chunk => v,
                _ => gather(pos, chunk),
            };
            let next = (pos + chunk, chunk_at(pos + chunk));
            let (r, v) = std::thread::scope(|s| {
                let h = (next.1 >= CHUNK_MIN).then(|| s.spawn(|| gather(next.0, next.1)));
                let r =
                    dec.prefill_cells(&prompt[pos..pos + chunk], pos as u32, &ples, spec, &rows);
                (r, h.map(|h| h.join().unwrap()))
            });
            r?;
            ahead = v.map(|v| (next.0, next.1, v));
            pos += chunk;
            if plan.due(cfg.ckpt_every, pos, last_ck, np) {
                checkpoint(dec, &mut st, pos, None, np - 1)?;
                last_ck = pos;
            }
            continue;
        }
        if spec {
            dec.draft(prompt[pos], pos as u32, 0)?;
        }
        if cfg.prompt_window && !want_chunk && left > MAX_COLS {
            let mut ples = Vec::with_capacity(MAX_COLS * 2048);
            for i in pos..pos + MAX_COLS {
                ples.extend(ple(&prompt[..i], prompt[i]));
            }
            dec.window_quiet(&prompt[pos..pos + MAX_COLS], pos as u32, &ples)?;
            dec.accept(MAX_COLS as u32);
            pos += MAX_COLS;
        } else {
            dec.step_quiet(prompt[pos], pos as u32, &ple(&prompt[..pos], prompt[pos]))?;
            pos += 1;
        }
        if plan.due(cfg.ckpt_every, pos, last_ck, np) {
            checkpoint(dec, &mut st, pos, spec.then(|| prompt[pos]), np - 1)?;
            last_ck = pos;
        }
    }
    // The next request's history will differ from this sequence somewhere after the prompt: keep the
    // state of this point (unless the request resumed exactly here from a checkpoint).
    if dec.checkpoint_at(np as u32 - 1) != Some(np as u32 - 1) {
        checkpoint(dec, &mut st, np - 1, spec.then(|| prompt[np - 1]), np - 1)?;
    }
    // committed tokens are fed before each proposal; the region starts where the prompt ends
    let mut index = index.map_or_else(Default::default, |h| h.join().unwrap());
    let mut region = cfg.suffix.map_or(suffix::Region::Answer, |p| {
        p.track(suffix::Region::Answer, prompt)
    });
    dec.report_progress(np - 1, np);
    st.prompt_s = t0.elapsed().as_secs_f64();

    // seq = every token with a known id; seq[pos0] = id_last is the next one the trunk decodes
    let mut seq = prompt.to_vec();
    let mut pos0 = np - 1;
    let mut eog = false;
    let t_gen = Instant::now();
    let mut last_ck = np - 1;
    let mut cancelled = false;
    // host timeline (TODO B4): decoder calls are booked by a Probe; `lap` = seconds since `t`,
    // restarting `t`
    let mut tl = Timeline::default();
    let lap = |t: &mut Instant| {
        let now = Instant::now();
        let d = (now - *t).as_secs_f64();
        *t = now;
        d
    };
    while seq.len() - np < cfg.n && !eog {
        if cancelled || gone() {
            cancelled = true;
            break;
        }
        let t_round = Instant::now();
        let id_last = seq[pos0];
        // ... and somewhere inside the answer: keep points there too
        if cfg.ckpt_gen > 0 && pos0 - last_ck >= cfg.ckpt_gen {
            let t = Instant::now();
            checkpoint(dec, &mut st, pos0, spec.then_some(id_last), np - 1)?;
            tl.ckpt_s += t.elapsed().as_secs_f64();
            last_ck = pos0;
        }
        let left = cfg.n - (seq.len() - np);
        let room = dec.ctx as usize - pos0;
        assert!(room > 0, "context full");
        let depth = cfg.depth.drafts().min(left - 1).min(room - 1);
        let mut gpu_us = 0f64;
        if depth == 0 {
            let mut draft_s = 0.0;
            if spec {
                let pr = Probe::start(dec);
                let (_, tm) = dec.draft(id_last, pos0 as u32, 0)?;
                draft_s = pr.end(dec, Side::Draft, &mut tl);
                st.draft_s += draft_s;
                gpu_us += tm.map_or(0.0, |t| t.total_us);
            }
            let mut t = Instant::now();
            let e = ple(&seq[..pos0], id_last);
            let d = lap(&mut t);
            st.ple_s += d;
            tl.ple_s += d;
            let rnd = rng.as_mut().map_or(0.0, |r| r.uniform());
            let p = with_hist(cfg.params, rnd, &seq, &[]);
            tl.params_s += lap(&mut t);
            let pr = Probe::start(dec);
            let (o, tm) = dec.step(id_last, pos0 as u32, &e, &p)?;
            let trunk_s = pr.end(dec, Side::Trunk, &mut tl);
            st.trunk_s += trunk_s;
            t = Instant::now();
            st.gpu_s += 1e-6 * (gpu_us + tm.map_or(0.0, |t| t.total_us));
            st.plain_steps += 1;
            if seq.len() == np {
                st.first_s = t0.elapsed().as_secs_f64();
                if cfg.first_logits {
                    first_logits = Some(dec.logits()?);
                }
                lap(&mut t);
            }
            seq.push(o.token);
            dec.shortlist_add(o.token);
            eog = cfg.eog.contains(&o.token);
            pos0 += 1;
            tl.commit_s += lap(&mut t);
            if let Some(f) = cfg.on_tokens.as_mut() {
                cancelled = !f(&[o.token]);
            }
            tl.stream_s += lap(&mut t);
            let round_s = t_round.elapsed().as_secs_f32();
            st.round_s.push(round_s);
            if cfg.round_log {
                st.log.push(RoundLog {
                    pos: (pos0 - 1) as u32,
                    source: DraftSource::None,
                    drafted: 0,
                    verified: 0,
                    accepted: 0,
                    match_k: 0,
                    region: None,
                    margins: Vec::new(),
                    short_miss: false,
                    draft_ms: (1e3 * draft_s) as f32,
                    verify_ms: (1e3 * trunk_s) as f32,
                    round_ms: 1e3 * round_s,
                });
            }
            continue;
        }
        // TODO C3: a long enough earlier match proposes the drafts instead of the MTP block
        let proposal = cfg.suffix.and_then(|pol| {
            region = pol.track(region, &seq[index.len()..]);
            index.feed(&seq[index.len()..]);
            let kmin = pol.min_k[region as usize]?;
            let cap = (MAX_COLS - 1).min(left - 1).min(room - 1);
            index.propose(cap).filter(|p| p.k >= kmin)
        });
        let source = match proposal {
            Some(_) => DraftSource::Suffix,
            None => DraftSource::Mtp,
        };
        let match_k = proposal.as_ref().map_or(0, |p| p.k as u8);
        let pr = Probe::start(dec);
        // with a proposal the MTP cache still takes this position's cell (and the last window's
        // accepted columns), so that a later MTP round finds it level with the sequence
        let n_mtp = if proposal.is_some() { 0 } else { depth };
        let (d, tm) = dec.draft(id_last, pos0 as u32, n_mtp)?;
        let draft_s = pr.end(dec, Side::Draft, &mut tl);
        st.draft_s += draft_s;
        gpu_us += tm.map_or(0.0, |t| t.total_us);
        let mut t = Instant::now();
        let mut mg = [0f32; MAX_COLS - 1];
        let (mut drafts, drafted, n_margins, depth) = match proposal {
            Some(p) => {
                let n = p.tokens.len();
                st.suffix_rounds += 1;
                (p.tokens, n, 0, n)
            }
            None => {
                let drafts: Vec<u32> = d.iter().map(|o| o.token).collect();
                drafts_log.push((pos0 as u32, drafts.clone()));
                for (m, o) in mg.iter_mut().zip(&d) {
                    *m = o.margin;
                }
                // a doubtful draft is not worth its window column
                (drafts, depth, d.len(), cfg.depth.verify(&mg[..d.len()]))
            }
        };
        let margins = &mg[..n_margins];
        drafts.truncate(depth);
        if let Some(f) = cfg.tamper.as_mut() {
            f(st.rounds, &mut drafts);
            assert_eq!(drafts.len(), depth);
        }
        tl.compare_s += lap(&mut t);
        // window [id_last, d_1..d_n]
        let mut toks = vec![id_last];
        toks.extend(&drafts);
        // the PLE lookup reads the two predecessors only: carry those, not a copy of the whole prefix
        let mut ctx_seq = seq[pos0.saturating_sub(2)..pos0].to_vec();
        let mut ples = Vec::with_capacity(toks.len() * 2048);
        for &tk in &toks {
            ples.extend(ple(&ctx_seq, tk));
            ctx_seq.push(tk);
        }
        let dp = lap(&mut t);
        st.ple_s += dp;
        tl.ple_s += dp;
        // one random draw per column from a copy of the stream; only the taken ones are consumed
        // column c samples the token after toks[c]: its penalty history ends with the drafts before it
        let params: Vec<SampleParams> = column_draws(rng.as_deref(), toks.len())
            .into_iter()
            .enumerate()
            .map(|(c, rnd)| with_hist(cfg.params, rnd, &seq, &drafts[..c]))
            .collect();
        tl.params_s += lap(&mut t);
        let pr = Probe::start(dec);
        let (outs, tm) = dec.window(&toks, pos0 as u32, &ples, &params)?;
        let trunk_s = pr.end(dec, Side::Trunk, &mut tl);
        st.trunk_s += trunk_s;
        t = Instant::now();
        let experts = dec.take_expert_ids();
        st.gpu_s += 1e-6 * (gpu_us + tm.map_or(0.0, |t| t.total_us));
        if seq.len() == np {
            st.first_s = t0.elapsed().as_secs_f64();
            if cfg.first_logits {
                first_logits = Some(dec.window_logits(0)?);
            }
            lap(&mut t);
        }
        let samples: Vec<u32> = outs.iter().map(|o| o.token).collect();
        let v = verdict(&drafts, &samples, cfg.eog);
        for n in &mut st.drafted_at[..v.taken.len().min(depth)] {
            *n += 1;
        }
        for n in &mut st.accepted_at[..v.confirmed] {
            *n += 1;
        }
        // the shortlist is still the one the drafts came from: the ring takes new tokens below
        let short_miss = source == DraftSource::Mtp
            && v.rejected
                .is_some_and(|tk| dec.in_shortlist(tk) == Some(false));
        st.short_miss += short_miss as usize;
        let taken = v.taken;
        tl.compare_s += lap(&mut t);
        // columns that became part of the sequence: id_last and the confirmed drafts before the last sample
        let n_cols = taken.len();
        dec.accept(n_cols as u32);
        commit_draws(rng.as_deref_mut(), n_cols);
        st.rounds += 1;
        st.drafted += depth;
        st.accepted += n_cols - 1;
        if source == DraftSource::Suffix {
            st.suffix_accepted += n_cols - 1;
        }
        eog = v.eog;
        for &t in &taken {
            dec.shortlist_add(t);
        }
        seq.extend(&taken);
        pos0 += n_cols;
        tl.commit_s += lap(&mut t);
        if let Some(f) = cfg.on_tokens.as_mut() {
            cancelled = !f(&taken);
        }
        tl.stream_s += lap(&mut t);
        let round_s = t_round.elapsed().as_secs_f32();
        st.round_s.push(round_s);
        if cfg.round_log {
            st.log.push(RoundLog {
                pos: (pos0 - n_cols) as u32,
                source,
                drafted: drafted as u8,
                verified: depth as u8,
                accepted: (n_cols - 1) as u8,
                match_k,
                region: cfg.suffix.map(|_| region),
                margins: margins.to_vec(),
                short_miss,
                draft_ms: (1e3 * draft_s) as f32,
                verify_ms: (1e3 * trunk_s) as f32,
                round_ms: 1e3 * round_s,
            });
        }
        if let Some(e) = experts {
            st.experts.push(ExpertRound {
                cols: e.cols as u8,
                taken: n_cols as u8,
                distinct: e.distinct(),
                trunk_s: trunk_s as f32,
                round_s,
            });
        }
    }
    st.gen_s = t_gen.elapsed().as_secs_f64();
    st.host = tl;
    sess.fed = pos0;
    sess.seq = seq.clone();
    plan.mark(&mut sess.seq);
    sess.spec = spec;
    sess.np = np;
    Ok(Generated {
        tokens: seq[np..].to_vec(),
        eog,
        stats: st,
        drafts: drafts_log,
        first_logits,
        cancelled,
    })
}

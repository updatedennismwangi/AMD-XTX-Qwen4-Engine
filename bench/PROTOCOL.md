# Benchmark protocol (engine vs. llama.cpp baseline)

Written 2026-12-04 from the upstream baseline sweeps (`bench-aggressive.sh`, `bench_request.py`, the
`QWEN4-stage3-vk` sweep rows and the 2026-12-04 result TSVs; raw files are not in this repository) so that
engine numbers compare 1:1 with the baseline.

## What the baseline measured

| Item | Value |
|---|---|
| Route | `qwen4-35b` in `~/.config/llm/llama-swap.yaml` (row P1 of `QWEN4-stage3-vk.rows`) |
| Server | llama.cpp a4e5552db, Vulkan0, `-fa on -c 131072 -np 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`, MTP `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 128`, `--load-mode mmap --lazy-mode on --moe-cache-mib 1024 -fitt 256` |
| GPU clocks | `power_dpm_force_performance_level = high` (set by `amdgpu-perf-high.service`, which `llm up` starts and `llm down` stops) |
| CPU | `energy_performance_preference = balance_performance` |
| Request | `POST /v1/chat/completions`, one user message = the prompt file, `max_tokens 512`, `temperature 1.0`, `top_p 0.95`, `top_k 20`, `seed = rep number (1, 2, …)`, `cache_prompt false`. No `reasoning_effort` sent → template default `high` (thinking on) |
| Warm-up | one request with `prompts/novel.txt`, 64 tokens, discarded |
| Prompts | the baseline prompt set: `copy.txt` (1,307 tokens), `long.txt` (19,505 tokens, "20K"), `reason.txt` (407 tokens), `long80k.txt` (65,291 tokens; the "80K depth" check) |
| Metrics | server `timings.predicted_per_second` (decode tok/s), `timings.prompt_per_second` (prefill tok/s), `draft_n`, `draft_n_accepted` |
| Result | decode 136 / 143 / 147 tok/s (copy / long / reason), 131 at 80K depth; prefill ~2,200 tok/s |

## Rules for engine numbers

1. Card: VRAM holds only the desktop (check `/sys/class/drm/card1/device/mem_info_vram_used`); `llm down` first.
2. Clocks pinned: `systemctl start amdgpu-perf-high.service` (a local polkit rule allows it
   without a password) and record `power_dpm_force_performance_level` with every result. Spike finding: at `auto`, Vulkan
   small-kernel decode is up to 40 % slower.
3. Same context (131072), same KV precision class (q8_0 or a format that passes the KL gate), MTP depth as tuned.
4. Same request shape as above, sent through the engine's OpenAI endpoint with `bench-endpoint` (since 2026-12-07,
   TODO B1: `cargo run -p benchrun --release --bin bench-endpoint -- --model amd-engine`; warm-up, prompts copy / long /
   reason, seeds 1–5, JSONL with the environment block; `--model qwen4-35b` for the baseline route; more workloads
   with `--prompts`: populated depth up to `long128k` and replayed Qwen Code requests, see `bench/workloads/README.md`,
   TODO B3). Before that:
   `BENCH_MODEL=amd-engine python3 bench_request.py PORT PROMPT 512 1.0 SEED`. The engine must report
   `timings.predicted_per_second`, `prompt_per_second`, `prompt_n`, `predicted_n`, `draft_n`, `draft_n_accepted`
   in the same JSON shape as llama-server.
5. Warm-up request as above, then at least **5 reps per prompt** (seeds 1–5), report min / median / max and the
   acceptance rate. Decode tok/s depends on acceptance, so always compare at equal sampling (temp 1.0).
6. Also record: VRAM used by the engine, GTT delta (spill detector), engine git commit, kernel/driver versions.
   Both runners (`bench-endpoint`, `examples/bench.rs`) write these into the first JSONL line themselves
   (`crates/benchrun`; `bench-env` prints the block alone).
7. Micro-benchmarks (kernels): GPU timestamps, 1 s warm-up minimum, ≥ 7 samples, fresh process per group,
   clocks pinned (see `spike/RESULTS.md` for the harness).

## Frozen baseline (TODO B7)

`bash tools/bench-b7.sh` after `llm down` (it refuses a running llama-swap or more than 3 GiB of VRAM; it
pins the clock level to `high` and returns it to `auto` afterwards). One fresh server per configuration on
port 18090 (`B7_PORT`), results under `bench/results/B7-<stamp>/`: the serving config (depth 2, margins 0.5 /
1, round log) on every B3 workload plus the two-turn mode (`bench/workloads/README.md`) on `reason` and
`qwen-toolcall`; then speculation off (with `long80k`), depth 1, depth 2 without margins and depth 3 on copy /
long / reason. Every cold request (all but turn 2) must report zero cached tokens and the rendered count of its workload. Later
speed work compares against this run.

Since 2026-12-07 (TODO M1) the run to compare against is `bench/results/B7-20261207-181856/`: build c119e61
with Qwen's updated MTP block (shard 1 SHA-256 `9ac1d6d2…`). `B7-20261207-184119/` is the same build on the
old block (`AMD_ENGINE_MODEL=~/fast-models/Qwen4-35B-A3B-mtp-20261204/…-00001-of-00002.gguf`), and
`B7-20261207-150000/` the original baseline on the old block. A run records its shard hashes in the
environment line; check them before comparing.

`bench-endpoint --warm` (TODO M2) sends `cache_prompt: true`: after a workload's first seed the prompt is
reused and a request is nearly all decode. For comparisons between rounds or configurations on the same
tokens (rows carry `text_hash`); protocol numbers stay cold.

## Prefill baseline and MTP comparison

Run `bash tools/bench-prefill.sh` when the card is idle, after the VRAM and clock checks above. It starts
its own loopback endpoint on port 18090 (`PREFILL_BENCH_PORT` overrides it) and runs one configuration
at a time. It warms the PLE shard in the host file cache before the first run. Results and binary
hashes go under `bench/results/prefill-<stamp>/`. The endpoint runner
requires zero cached tokens and the expected rendered count for each request in this matrix.

- `long` compares 512 and 1,024 token chunks with speculation off and at serving depth 2 with margins
  0.5 and 1. The 1,024-token serving run also measures `copy`, `long80k`, and `long128k`. Each case
  runs seeds 1–5 after the server's warm-up request. The server keeps 131,072 context and Q8_0 KV.
- The direct profile uses the same long corpus for both MTP modes and samples the same chunk positions.
  `PF_SAMPLE_AT` lists target depths, rounded down to chunk boundaries. `PF_OUT` saves untimed wall
  samples, PLE gather time, per-kernel GPU samples from a separate pass, MTP cache-construction time,
  and sampled VRAM/GTT. The environment line records the scratch plan. The test warms up one chunk
  and resets between passes.
- Use endpoint medians to compare prefill, TTFT, and committed decode. `first_decode_ms` measures the
  engine interval between the end of prompt handling and the first committed token. Compare MTP on/off
  at matched depths for the batch setup cost. Rank the routed GEMMs, dense GEMMs and weight decode,
  GDN recurrence, and sparse attention phases around 19.5K and 126K using the profile's kernel labels.
  Keep per-dispatch GPU timings separate from untimed wall time because timestamps affect scheduling.

For larger-chunk candidates, run the server with `PF_MAX_TOK=2048` and use the same `long` protocol
and five seeds. The allocator checks the device budget at load. Compare against 1,024 on the same
build to isolate chunk size from other changes. The default stays at 1,024. To test the candidate's
MTP transition, run `prefill_mtp` with `PF_MTP_CHUNK=2048`, `PF_MTP_PROMPT=2176`, and `PF_MAX_TOK=2048`.
`PF_MTP_BATCH=1` packs MTP inputs directly into GEMM tiles. This is the default above 1,024 tokens.
Set it to `0` to use the original MTP input path for comparison.

`PF_DENSE_CORRECTION` and `PF_EXPERT_CORRECTION` select `both`, `weight`, or `activation` independently.
`both` is the serving arithmetic. `weight` and `activation` retain one low-part product each for
quality and throughput experiments. For a quality comparison, an `e`-prefixed `Q91B_ENGINE_LABEL` writes each candidate
to its own logits directories without replacing the existing reference dumps.

## Before the server exists (Phases 4–7)

Rule 4 needs the HTTP endpoint of old 8.1 (`TODO-history.md`). Until then, engine numbers come from an in-process runner with the same
prompt files, chat template (thinking on, `high`), sampling, seeds, 512 generated tokens, warm-up and pinned clocks.
It reports wall-clock decode tok/s, prefill tok/s, prompt/predicted counts, draft counts, and GPU time per kernel
family. Those numbers are comparable with the baseline for planning; the official comparison (G4 in `TODO.md`, old 9.3) goes through
the endpoint.

## Targets (from `TODO.md`)

Decode ≥ 140 (M1) → ≥ 200 (M2) → ≥ 250 (M3) → **≥ 300 (M4)** tok/s; prefill ≥ 2,200 → 3,500 → 6,000 tok/s on `long.txt`.

A milestone passes when the **median over seeds 1–5 reaches the target on each prompt** (copy, long, reason),
not on the average. For G4 (old 9.3) the baseline is rerun with the same 5 seeds (the 2026-12-04 file has 2 reps per prompt).

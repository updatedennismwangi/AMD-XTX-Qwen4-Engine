# AMD Engine performance checkup

**7 December 2026 · Qwen Code through llama-swap · Radeon RX 7900 XTX**

> Upstream development record (Maggus407/AMD-XTX-Qwen4-Engine), kept for provenance. It
> describes that machine and the UD-IQ4_XS build; this fork's Ora 3.5bpw serving numbers are in
> `README.md` and `bench/results/NEEDLE-20261210.md`.


The saved endpoint runs delivered **242–246 generated tokens/s** at the median. On the first 19,505-token request, the loaded engine spent **8.28 s processing the prompt** and **2.23 s generating 512 tokens**. For coding turns with long histories, keeping reusable prompt state is the fastest way to avoid that wait. For sustained decode, the clearest GPU opportunity is sharing expert work across speculative verification columns. [Raw endpoint results](bench/results/server-20261206/endpoint-spec2-margins-q8-high.jsonl) · [Benchmark notes](TODO-history.md#L469)

| Workload | Median generated tokens/s | First prompt processing time |
| --- | ---: | ---: |
| Copy, 1,307 tokens | 245.7 | 0.60 s |
| Long, 19,505 tokens | 243.2 | 8.28 s |
| Reasoning, 407 tokens | 242.1 | 0.25 s |

The saved runs used a 131,072-token context, Q8_0 K/V, two MTP drafts with the margin gate, and GPU clocks set to `high`. The llama-swap route launches the server with the same context and takes the remaining options from the serving defaults. [Serving defaults](crates/server/src/engine_worker.rs#L34) · [Endpoint benchmark configuration](TODO-history.md#L472) · [Router integration](TODO-history.md#L495)

## 1. Cancelling prompt processing loses reusable state

`generate_in` clears the live session before decoding the rest of the prompt. If the client disconnects during that work, the cancellation branch returns without recording the prompt prefix or the last completed checkpoint in the session. A retry can therefore redo the whole prompt. The saved 65,291-token prefill took about **29 s**, which gives the scale of work a late cancellation can discard. Retaining the last completed checkpoint and its matching token prefix would let a retry resume there. This is a code-path finding. The saved endpoint run exercised cancellation during generation. [Session reset and cancellation](crates/engine/src/spec.rs#L372) · [Checkpointing after a chunk](crates/engine/src/spec.rs#L430) · [65K run and cancellation notes](TODO-history.md#L473)

## 2. Parked conversations accumulate host memory and copy unused cache data

The endpoint keeps up to **three parked conversations** and **24 checkpoints per conversation**. A checkpoint holds **63.15 MiB** of recurrent state and related buffers. Parked Q8_0 K/V and pooled keys add **12,672 bytes per token**. Three parked 100K-token conversations plus a live conversation with all checkpoint slots filled can hold **9.46 GiB** of host buffers for this cache. The saved endpoint run reached **3,479 MiB of GTT** while VRAM stayed near **23,700 MiB including the desktop**. [Serving checkpoint policy](crates/engine/src/spec.rs#L235) · [Slot count and host reserve](crates/engine/src/decode.rs#L303) · [Checkpoint contents](crates/engine/src/decode.rs#L872) · [Parked cache layout](crates/engine/src/decode.rs#L1049) · [Recorded memory](TODO-history.md#L473)

On a cache hit, `unpark` copies the whole parked sequence back to VRAM before the request restores the checkpoint it will actually use. A request that shares only an early prefix pays to transfer the later K/V cells as well. A byte budget for parked conversations would bound the host footprint, and restoring only through the chosen checkpoint would reduce transfer work on partial hits. [Selecting the resume point](crates/engine/src/spec.rs#L298) · [Full-cache transfer](crates/engine/src/decode.rs#L1107)

## 3. Prefill scratch can release 94 MiB of VRAM

The default 1,024-token split-F16 prefill reserves separate regions for the packed routed-expert inputs (`x16p` and `x16p_lo`) and the routed down-projection output (`ys`). The gate and up GEMMs finish reading both input regions before the down GEMM writes `ys`. Their lifetimes allow the same storage to serve both stages. At 12,032 padded pair positions, `ys` occupies `12,032 × 2,048 × 4` bytes, or **94 MiB**. MoE remains the largest scratch region after that reuse, so the full saving would come off the prefill allocation. The figure is calculated from the layout and dispatch order. [Pair capacity and scratch layout](crates/engine/src/decode/prefill.rs#L251) · [MoE buffers](crates/engine/src/decode/prefill.rs#L386) · [Dispatch order](crates/engine/src/decode/prefill.rs#L1220)

## 4. Tokenizing long unbroken text can stall request preparation

The BPE loop rescans all remaining adjacent pairs after each merge and clones both strings for every lookup. I timed the release server's request preparation with the installed model tokenizer, using five repetitions per input. The test excluded JSON parsing and GPU work. [Request preparation](crates/server/src/api.rs#L208) · [BPE merge loop](crates/tokenizer/src/lib.rs#L331)

| Input | Median preparation time |
| --- | ---: |
| Normal benchmark prompt, 65,291 tokens | 12.39 ms |
| Synthetic unbroken lowercase text, 2 KiB | 51.93 ms |
| Synthetic unbroken lowercase text, 4 KiB | 210.80 ms |
| Synthetic unbroken lowercase text, 8 KiB | 876.39 ms |
| Synthetic unbroken lowercase text, 16 KiB | 3,622.11 ms |

Doubling the unbroken fragment roughly quadrupled the time. This can add seconds before the GPU sees a request containing an unusually long text fragment. A ranked queue of adjacent pairs could reuse the work across merges while preserving the existing leftmost tie-break. [Pretokenizer letter runs](crates/tokenizer/src/lib.rs#L82) · [BPE merge loop](crates/tokenizer/src/lib.rs#L331)

## 5. Speculative verification repeats routed-expert work

Verification runs the top eight routed experts per column. The dispatch uses a separate slot for each column–expert pair, so two columns choosing the same expert issue separate workgroups that unpack the same weights. Sharing that unpack across matching columns could reduce GPU work while keeping each column's computation intact. At the saved endpoint rate, reaching **300 tokens/s** requires about **18% less wall time per generated token**. The gain from expert reuse remains unmeasured and depends on how often columns share experts on real coding turns. [Routed dispatches](crates/engine/src/moe.rs#L248) · [Indexed matvec kernel](kernels/inc/matvec.glsl#L52) · [Saved verification profiles](TODO-history.md#L294)

## Measurement limits

The endpoint benchmark sent `cache_prompt: false`, but the server still reused prompt state. The first long run processed all 19,505 tokens and the other four processed one token each. The 8.28 s prefill figure comes from a single uncached prompt, and the five-seed median applies to decode. The audit used saved GPU runs because the Vulkan device was unavailable in the review environment. The CPU timing was reproduced locally, and all 17 server tests passed with `cargo test --locked --offline -p server`. This review changed no engine code or serving configuration. [Endpoint rows](bench/results/server-20261206/endpoint-spec2-margins-q8-high.jsonl) · [Cache behavior in the benchmark](TODO-history.md#L472)

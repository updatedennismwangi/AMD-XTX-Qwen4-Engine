# 03 — Prior art: the Strata inference engine (MIT)

Scope: engineering knowledge from Strata that is relevant to a new Rust + GPU-kernel engine for exactly one model
(Qwen4-35B-A3B, GGUF arch `qwen4exp`, Unsloth UD-IQ4_XS) on exactly one GPU (RX 7900 XTX, gfx1100, Linux, ROCm 7.x).

## 0. Sources, method, and what was NOT covered

- Source tree: `~/strata-Qwen/repo`, ref `origin/main` = `781d7d55a` (v0.2.25, 2026-12-03). All `path:line`
  citations are at that ref unless prefixed `PR:`.
- `PR:` = ref `origin/pr-7790` (head `d11b822d1`, 5 commits on top of `origin/main`; fetched successfully into a separate
  ref, working tree untouched). Diffstat: 18 files, +815 / -109.
- "PR text" = the description and 19 comments of GitHub PR #7790, read through the public GitHub API on 2026-12-04. This
  text is not in the git tree, so it has no `path:line`. Every measured number for Qwen4-35B-A3B comes from there.
- Nothing was built or run. No GPU workload was started. All statements are from reading source and docs.
- Method limits. The tree is large (8,456 files; `generate.cpp` 1.8 MB, `prefill.cpp` 660 KB, `iq_kernels.cu` 437 KB).
  I read headers, design comments and the decode-window recorder in full detail, and the rest by targeted search.
  Topics that were only skimmed are marked **(shallow)**. Items I looked for and did not find are marked **not found**.
- Statements marked **(derived)** are my own arithmetic or inference from the cited code, not something Strata states.
- Strata's real target is a different deployment: Qwen3.8-Flash-Next (48 layers, 512 experts, about 66 GB) on 12–24 GB
  cards with most experts in system RAM and computed by the CPU. A large share of its code is tiering machinery that our
  engine does not need (section 12).

### Target model facts used below (from `research/gguf-header-shard1.txt`)

| Tensor class | Type in UD-IQ4_XS | Shape (GGUF order) |
| --- | --- | --- |
| Routed experts gate / up | IQ4_XS | [2048, 512, 256] |
| Routed experts down | Q4_K | [512, 2048, 256] |
| `attn_qkv_gate` (GDN, merged) | Q5_K | [2048, 12288] |
| `ssm_out`, QSA `attn_q/k/v/output`, shared expert | Q8_0 | — |
| `hc_*_down_inject` (merged), `output_hc_down/up` | Q8_0 | [8192, 260] / [8192, 256] |
| `hc_*_up` | Q6_K | [256, 8192] |
| `ssm_beta_alpha` (merged) | Q8_0 | [2048, 64] |
| Routers `ffn_gate_inp*`, norms, `ssm_conv1d` | F32 | — |
| `indexer.q_proj/k_proj`, `ple_key`, `ple_value` | BF16 | — |
| `output.weight` | Q6_K | [2048, 248320] |
| `token_embd.weight` | Q5_K | [2048, 248320] |
| MTP `blk.40.nextn.*` (`eh_proj`, `hc_head_*`) | Q5_K | — |
| n-gram table `per_layer_token_embd.weight` (shard 2) | IQ4_NL | [128, 160003584] |

(derived) One routed expert = 2 x 512 rows x 1,088 B (IQ4_XS, 136 B per 256 weights) + 2,048 rows x 288 B (Q4_K,
144 B per 256) = 1,703,936 B. 8 experts x 40 layers x 1.70 MB = 545 MB per token, which matches the 0.55 GB figure in
the task brief. All 10,240 experts = 17.45 GB.

---

## 1. Decode pipeline architecture

### 1.1 The unit of work is a "verify window", captured once as a GPU graph

- A window is T tokens at consecutive positions: the last accepted token plus T-1 drafts. All layers and the output
  head run for the T tokens in ONE captured graph, and the head argmax is produced for every row
  (`engine/include/strata/core/verify.hpp:3-8`). Plain decoding is the T = 1 case.
- Cost model stated by the authors: the dense weights are read once for T tokens
  (`engine/include/strata/core/verify.hpp:10-11`). This is why speculation pays on a bandwidth-bound engine.
- One graph is captured per window size T (and per variant: all-experts-resident "zero-doorbell" graph or the
  "doorbell" graph with CPU experts): `engine/src/core/verify.cpp:3277-3296` (capture),
  `engine/src/core/verify.cpp:3261-3274` (variant choice), `engine/src/core/verify.cpp:3434` (`cudaGraphUpload` to warm it).
- HIP uses the same mechanism through `hipGraph*` (`engine/src/core/verify.cpp:3314-3329`, `:3418-3428`). The code notes
  that each graph node is "about one AQL packet" on AMD (`engine/src/core/verify.cpp:3419`).
- Three rules the authors measured and baked into the graph layer (`engine/include/strata/core/graph.hpp:6-31`):
  1. A host spin that only reads memory never makes the GPU run on Windows; the wait must poll the driver.
  2. A graph re-reads its input buffers at replay but NOT its kernel arguments. Anything that changes per step
     (position, token id, page-table base) must be data in a device buffer, never a kernel argument.
  3. Every buffer a captured body touches must have a fixed address for the life of the graph.
  - Measured submission cost without a graph: 10–22 us per driver call, about 0.1 ms for a layer with 8 submissions
    (`engine/include/strata/core/graph.hpp:29-31`; the header says "this machine" without naming it; the paper's test
    machine is an RTX 5070 on Windows).
- The QSA header shows what rule 2 means in practice: seven per-token scalars (`pos`, `n_kv`, `n_bid`, `width`, ...)
  were moved into one small device "step" buffer written once per token, so every kernel argument list is constant
  (`engine/include/strata/kernels/qsa.hpp:28-57`). A captured layer with per-token arguments would silently attend to
  one cell forever (`engine/include/strata/kernels/qsa.hpp:43-46`).

### 1.2 Kernel sequence per layer (default all-resident path, from `Verifier::record_window`)

The recorder is `engine/src/core/verify.cpp:1491-3170`. A layer is `pre(l)` (mixer, FFN-side read, router) followed by
`post(l)` (experts, combine). The layer loop is at `engine/src/core/verify.cpp:3019-3024`.

Window inputs (once per window):

| Step | Kernel / call | Citation |
| --- | --- | --- |
| Tokens, step state, positions from mapped pinned host memory | `copy_i32_from_mapped` x3 | `engine/src/core/verify.cpp:1651-1660` |
| Embedding gather from the GGUF-form table, then broadcast to the 4 hyper-connection streams | `NativeEmbed::gather_dev`, `broadcast_streams` | `engine/src/core/verify.cpp:1675-1677` |

Every layer, attention-side hyper-connection read:

| Step | Kernel / call | Citation |
| --- | --- | --- |
| HC read with the previous half's residual write folded in | `fused_gr_read_multi` (two kernels: down, up) | `engine/src/core/verify.cpp:1819-1843`, `engine/include/strata/kernels/fused_gr.hpp:1-17` |

GDN layer (30 of 40 in our model):

| Step | Kernel / call | Citation |
| --- | --- | --- |
| Quantize the mixed input to q8_1 blocks | `native_quantize_q8_1` | `engine/src/core/verify.cpp:1928`, `:1868` |
| q/k/v projection (T columns) | `mm(wqkv)` -> `native_mmvq` | `engine/src/core/verify.cpp:1957` |
| Depthwise 4-tap conv + SiLU + L2 norm of q, k | `gdn_conv_l2_multi` | `engine/src/core/verify.cpp:1978-1979` |
| alpha / beta gates (BF16 weights) | `gdn_ab_multi` | `engine/src/core/verify.cpp:1986-1988` |
| Output-gate projection z | `mm(wg)` | `engine/src/core/verify.cpp:1990` |
| Recurrence over the window + output norm | `gdn_step_norm_multi` | `engine/src/core/verify.cpp:2029-2030` |
| Quantize y, output projection | `quant_in`, `mm(wout)` | `engine/src/core/verify.cpp:2034-2036` |

QSA layer (10 of 40):

| Step | Kernel / call | Citation |
| --- | --- | --- |
| Quantize input | `quant_in` | `engine/src/core/verify.cpp:2083` |
| Query projection (q and output gate, width 2 x heads x 256) | `mm(wq)` | `engine/src/core/verify.cpp:2307` |
| Per-head RMSNorm + RoPE in one launch | `native_qsa_rms_norm_rope` | `engine/src/core/verify.cpp:2058-2066`, `:2314` |
| Indexer key projection (BF16 GEMV) | `bf16_gemv_fp32_mmvf_multi` | `engine/src/core/verify.cpp:2115`, `:2359` |
| K and V projections, K norm + RoPE | `mm(wk)`, `mm(wv)`, `norm_rope` | `engine/src/core/verify.cpp:2361-2363` |
| KV append for the window's rows | `kv_append_q8_steps` (or q4 / fp16 forms) | `engine/src/core/verify.cpp:2385-2397` |
| Indexer tail snapshot, indexer append | `idx_snap`, `native_qsa_indexer_append_steps` | `engine/src/core/verify.cpp:2372`, `:2130-2133`, `:2434` |
| Indexer query projection + norm + RoPE | `idx_query` | `engine/src/core/verify.cpp:2151-2155`, `:2440` |
| Block scores, then top-k | `qsa_block_scores`, `qsa_block_topk` | `engine/src/core/verify.cpp:2296-2298` |
| Make selected KV blocks resident (KV streaming only) | `qsa_kv_resolve` | `engine/src/core/verify.cpp:2598-2599` |
| Attention over the selected cells | `qsa_decode_attn_batch` | `engine/src/core/verify.cpp:2611` |
| Output gate, quantize, output projection | `native_qsa_gate_apply`, `quant_in`, `mm(wo)` | `engine/src/core/verify.cpp:2617`, `:2628-2629` |

Every layer, FFN half:

| Step | Kernel / call | Citation |
| --- | --- | --- |
| FFN-side HC read (folds the mixer's write) | `fused_gr_read_multi` | `engine/src/core/verify.cpp:2636` |
| Router: BF16 GEMV + top-k, 2 launches for the whole window | `bf16_gemv_fp32_mmvf_multi`, `native_router_top10_multi` | `engine/src/core/verify.cpp:2652-2668` |
| Expert plan built on the device from the residency table | `resident_plan` | `engine/src/core/verify.cpp:2709-2712` |
| Shared expert (gate, up, down, sigmoid gate) | `shared_expert_multi` | `engine/src/core/verify.cpp:2770-2773` |
| Quantize the MoE input for the routed experts | `quantize_q8_1_rows` | `engine/src/core/verify.cpp:2793-2794` |
| Routed experts, grouped by expert | `native_expert_grouped` | `engine/src/core/verify.cpp:2843` |
| Weighted sum of experts + shared expert | `native_moe_combine_multi*` | `engine/src/core/verify.cpp:2968-2981` |

Head (once per window):

| Step | Kernel / call | Citation |
| --- | --- | --- |
| Last layer's residual write | `gr_write_multi` | `engine/src/core/verify.cpp:3009` |
| Final HC mixer (`output_hc_*`) | `fused_gr_read_multi` | `engine/src/core/verify.cpp:3039-3041`, `:3111` |
| Quantize, head mat-vec over the vocabulary, argmax | `native_quantize_q8_1`, `native_mmvq`, `argmax_rows` / `sample_tokens` | `engine/src/core/verify.cpp:3127`, `:3137-3160` |
| Optional sign-bitplane screen instead of the full head | `vhead_bitplane_argmax` | `engine/src/core/verify.cpp:3134` |
| Non-finite logit guard beside the pick | `logits_nonfinite_rows` | `engine/src/core/verify.cpp:3163` |

The n-gram (PLE) block runs once, inside layer 1's `pre` (`engine/src/core/verify.cpp:1721-1818`); see section 8.

### 1.3 How many launches per token

- Strata's own statement: "about 930 kernel launches per token" for Flash-Next (48 layers) on a DGX Spark GB10, and
  that this, not a configuration switch, limits decode there (`docs/DGX_SPARK_LINUX.md:192`).
- A 6-token verify graph is 1,950 nodes with the batched QSA path and was 2,610 without it
  (`engine/src/core/verify.cpp:2072-2075`). That count includes copy nodes and the CPU-expert handshake.
- (derived) Counting the tables above: about 22–24 launches per GDN layer and about 30–32 per QSA layer. For our
  40-layer model that is roughly 30 x 23 + 10 x 31 + about 10 = about 1,000 launches per window.
- Per-node cost on AMD: "a dependent kernel costs ~2.4 us in a gfx1201 graph whatever it does"
  (`engine/src/core/verify.cpp:469-471`; Radeon AI PRO R9700). The grouped-expert header uses 3.6 us per launch on a
  real stream (`engine/include/strata/kernels/s2_expert_grouped.hpp:8-12`; card not named there).
- (derived) 1,000 nodes x 2.4 us = about 2.4 ms of pure dispatch overhead per window, if gfx1100 behaves like the
  measured gfx1201. Added to the bandwidth-bound 2.8 ms per token of our card, that alone would cut the ceiling from
  about 360 to about 190 tok/s for one-token windows. Cutting the launch count is the single most valuable
  architectural lesson for our engine.

### 1.4 Fusions that exist (what Strata merged into single launches)

| Fusion | What is merged | Status / measured effect | Citation |
| --- | --- | --- | --- |
| `fused_gr` | HC read was 6 kernels + 1 write, 96 + 96 times per token; now 2 kernels with the previous write folded in | Default | `engine/include/strata/kernels/fused_gr.hpp:1-17` |
| `fused_gr_read_multi` | The same for up to 8 tokens, weights read once, bitwise equal to the 1-token kernel | Default | `engine/include/strata/kernels/fused_gr.hpp:66-75` |
| `STRATA_QFUSE` | The HC read (and the GDN recurrence) also writes its consumer's q8_1 image, removing a quantize launch | In the gfx1100 default set | `engine/include/strata/kernels/fused_gr.hpp:46-49`, `engine/include/strata/core/gfx11_extra.hpp:67` |
| `native_qsa_rms_norm_rope` | Per-head RMSNorm + RoPE | Default where parity passed | `engine/src/core/verify.cpp:2058-2060` |
| Batched window launches (`STRATA_DEC_BATCH`) | Per-token GEMVs, norms, RoPE, KV appends as one launch over the window's rows | Default | `engine/src/core/verify.cpp:2070-2082`, `:2652-2653` |
| `STRATA_LFUSE` | Shared-expert gate row rides in the router GEMV; gate + up share one launch; sigmoid moved into the combine | In the gfx1100 default set | `engine/src/core/verify.cpp:2655-2657`, `engine/include/strata/core/gfx11_extra.hpp:65` |
| `STRATA_FUSE_HITS` | Add of GPU expert rows folded into the combine | gfx12 default | `engine/src/core/verify.cpp:536-548` |
| `STRATA_FUSE_WAIT` | Host-flag wait folded into the copy that follows it | gfx12 default | `engine/src/core/verify.cpp:469-472`, `:492-506` |
| `STRATA_FUSE_CONVAB` | GDN conv + a/b gates in one launch | Opt-in; measured -0.3% on gfx1201, so left off | `engine/src/core/verify.cpp:526-534` |
| Expert mode 8 | gate + up + SwiGLU + q8_1 quantization in one kernel, then down: "two launches fewer per call" | Default on Pascal, GB10 and Strix Halo; opt-in on Volta; not default on gfx1100 | `engine/src/kernels/cuda/iq_kernels.cu:6592-6597`, `:6771-6800` |
| GDN megakernel | Quantize -> qkv + z projections + a/b gates -> conv + L2 norm -> recurrence + output norm + q8_1 image -> out projection in ONE persistent kernel with 5 phases and grid barriers | RDNA3/4 only, opt-in `STRATA_MEGAKERNEL=1`; needs Q8_0 for all three projections | `engine/include/strata/kernels/megakernel.hpp:4-7`, `engine/src/core/verify.cpp:1901-1916` |
| Persistent HC read | Whole HC read as one persistent kernel, 80 resident blocks, two grid barriers | Opt-in, RDNA2 only; -2.8% to -4.2% ms per window on 2x RX 6900 XT | `engine/include/strata/kernels/fused_gr.hpp:97-103`, `docs/AMD_HIP.md:530` |
| Batched commit | All GDN layers' state commit in 2 launches instead of 2 per layer, about 70 graph nodes fewer | Default | `engine/src/core/verify.cpp:3468-3470` |

Relevant for us: the megakernel is not eligible for UD-IQ4_XS because `attn_qkv_gate` is Q5_K, not Q8_0
(`engine/src/core/verify.cpp:1903-1904` requires `native_type == 8` three times). **(derived)**

Measurement tool worth copying: `STRATA_DUMMY_NODES=k` adds k empty kernel nodes per layer to measure what one node
costs in a real window (`engine/src/core/verify.cpp:1844-1846`).

### 1.5 State on the device, and host/GPU synchronisation

- All per-layer scratch is carved from one device arena with a bump allocator at 256-byte alignment before capture
  (`engine/src/core/verify.cpp:324-332`, `:1209`).
- GDN state per layer is one float block: recurrent state `[S][HV][S]` followed by the conv history `[C][3]`
  (`engine/src/core/verify.cpp:1501-1502`, `:1895-1896`; layout in `docs/GDN_CONTRACT.md:34-35`).
- (derived) For our model: 128 x 32 x 128 + 8,192 x 3 = 548,864 floats = 2.2 MB per GDN layer, 66 MB for 30 layers.
- Host inputs travel through mapped pinned memory that the graph reads with tiny copy kernels, so no host-to-device
  API call sits in the token path (`engine/src/core/verify.cpp:1651-1660`, `:570-580`).
- In the all-resident graph the host serves no layer at all. The only host wait inside the graph is the PLE flag at
  layer 1 (`engine/src/core/verify.cpp:428-429`, `:1723`).
- One blocking `cudaStreamSynchronize` per window (`engine/src/core/verify.cpp:4181`). The authors tried polling
  instead and it cost about 3% decode on IQ3_S (`engine/src/core/verify.cpp:4200-4203`).
- The greedy argmax is recorded inside the graph, so greedy decoding adds no launch and no sync. Sampling runs outside
  the graph after the replay, because captured sampler parameters would be frozen
  (`engine/src/core/verify.cpp:3150-3152`, `engine/include/strata/core/verify.hpp:155-162`).
- The MTP drafter publishes each draft token and its probability into mapped host memory; the host spins on that word
  and calls `cudaStreamQuery` every 1,024 spins (`engine/src/core/mtp.cpp:1951-1958`).
- The next window's n-gram rows are prefetched on the host while the GPU drafts
  (`engine/src/core/mtp.cpp:1925-1934`).

---

## 2. AMD / HIP specifics

### 2.1 Build

- Minimal build for our card (`docs/AMD_HIP.md:183-188`):
  `cmake -S engine -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100`
- Requirements: ROCm 7 with hipcc and hipBLAS, hipBLASLt for tuned prefill, CMake 3.24+, C++20
  (`docs/AMD_HIP.md:178-180`). Arch Linux system ROCm layout is recognised (`docs/AMD_HIP.md:104`).
- The CUDA-shaped `.cu` sources are compiled as HIP by setting `LANGUAGE HIP` on a glob
  (`engine/cmake/hip_backend.cmake:134-141`), and a shim header that renames the CUDA runtime to HIP is force-included
  into every host and device source (`engine/cmake/hip_backend.cmake:120-132`).
- The target architecture list is compiled into the binary and checked at start, so a wrong card stops with a clear
  message instead of "invalid device function" (`engine/cmake/hip_backend.cmake:41-43`, `docs/AMD_HIP.md:190-193`).
- Trap: CMake caches empty `CMAKE_HIP_FLAGS_<CONFIG>` after a failed first configure, and every later build in that
  folder then compiles all kernels at -O0. An RX 6800 decoded at 0.24–0.27 tok/s instead of 28
  (`engine/cmake/hip_backend.cmake:57-68`).
- WMMA intrinsics only compile for gfx11 targets and the host pass does not define `__gfx11xx__`, so the build
  supplies its own macro (`engine/cmake/hip_backend.cmake:114-118`).
- No special optimisation flags beyond CMake's Release defaults were found in the HIP CMake files
  (`engine/cmake/hip_backend.cmake`, `engine/cmake/backends/hip.cmake`). `--use_fast_math` is required for the MMVQ
  translation unit to match the llama.cpp oracle (`engine/include/strata/kernels/native_mmvq.hpp:13`).
- PR text: ROCm 7.1.0 userspace with clang++ 20 builds the q4 geometry for gfx1100 cleanly, but one unrelated target
  fails because ROCm 7.1's clang rejects `__shared__ alignas(16)`; the release packages use ROCm 7.10+.

### 2.2 Hardware facts Strata relies on (RDNA3 and RDNA4)

- wave32, 64 KiB of LDS per workgroup, a signed dot4 instruction, a 100 MHz wall clock
  (`docs/AMD_HIP.md:392-393`, `engine/cmake/hip_backend.cmake:1-2`). The engine requires wave32 at start
  (`docs/AMD_HIP.md:191-192`).
- 8 tokens of the HC read's tile fit gfx1100's 64 KiB LDS (`engine/src/kernels/cuda/fused_gr.cu:1450`).
- WMMA fragment layout differs between generations
  (`engine/include/strata/kernels/hip_unsloth_wmma.hpp:7-14`):
  - gfx11 (ours): the 16x16x16 op takes DUPLICATED 16-element A/B fragments per lane (lanes 16–31 mirror 0–15) and
    interleaves output rows as `row = 2*i + (lane >> 4)`.
  - gfx12: non-duplicated 8-element fragments and contiguous output rows.
- INT8 WMMA exists on gfx11: `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`
  (`engine/src/kernels/cuda/rdna_mmvq.cu:267-281`, `:327-328`).

### 2.3 Intrinsic mapping (the compat layer, directly reusable knowledge)

| CUDA primitive | gfx11 implementation | Citation |
| --- | --- | --- |
| `__dp4a` (signed x signed) | `__builtin_amdgcn_sudot4(true, a, true, b, c, false)` = `v_dot4_i32_iu8` with both operands marked signed | `engine/include/strata/hip_compat/intrinsics.hpp:19-27` |
| `__byte_perm` | One `v_perm_b32` via `__builtin_amdgcn_perm`. HIP's own version indexes a byte array in private memory, which becomes scratch traffic in i-quant table lookups | `engine/include/strata/hip_compat/intrinsics.hpp:51-58` |
| `__vsub4`, `__vsubss4`, `__vcmpne4` | SWAR on all four byte lanes; gfx11/gfx12 have no packed 8-bit subtract | `engine/include/strata/hip_compat/intrinsics.hpp:60-91` |
| Warp sum / max | DPP: four `__builtin_amdgcn_update_dpp` steps (0x161, 0x162, 0x164, 0x168) plus one `permlanex16` | `engine/src/kernels/cuda/megakernel_gdn.cu:42-57`, `engine/src/kernels/cuda/rdna_mmvq.cu:52-61` |
| `__syncwarp` on HIP < 7 | release fence + `wave_barrier` + acquire fence; a wave barrier alone does not order memory | `engine/include/strata/hip_compat/intrinsics.hpp:99-108` |
| `__nanosleep` | `__builtin_amdgcn_s_sleep(1)`; the instruction accepts only 0..15 | `engine/include/strata/hip_compat/intrinsics.hpp:154-156` |
| 16-entry IQ4 table lookup on 4 bytes | Two `perm` calls on four 32-bit constants plus a mask select (`iq4_lut4`) | `engine/src/kernels/cuda/rdna_mmvq.cu:133-139` |

Measured effect of using the native instructions: `__byte_perm` as one `v_perm_b32` gave +15% decode on an R9700
(46.0 -> 53.0 tok/s) and +5–7% on a 9070 XT (`docs/AMD_HIP.md:777`).

### 2.4 Default switch set for discrete gfx1100 (`gfx11_extra.hpp`)

- Bitwise-exact decode set, on by default (`engine/include/strata/core/gfx11_extra.hpp:55-72`): `STRATA_Q8_PACKED`,
  `STRATA_Q6_PACKED`, `STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL`, `STRATA_ATTN_MERGE_V2`, `STRATA_EXPERT_V2`,
  `STRATA_EXPERT_V2K`, `STRATA_EXPDEC`, `STRATA_TSUM`, `STRATA_LFUSE`, `STRATA_GDN_SPLIT`, `STRATA_QFUSE`,
  `STRATA_PLE_BATCH`, `STRATA_HEAD_MIX_MULTI`, `STRATA_SMALL_UNR=3`, `STRATA_GR_Q32_G=2`, `STRATA_GR_Q8_PFS`.
- Rounding-changing matrix-core set, on by default (`engine/include/strata/core/gfx11_extra.hpp:95-108`):
  `STRATA_HIP_WMMA`, `STRATA_PA_FAST`, `STRATA_SELECT_WMMA`, `STRATA_PF_GEMM`, `STRATA_HC_UPMIX`, `STRATA_PF_FUSED`,
  `STRATA_PF_F16=2`, `STRATA_PF_DM16`, `STRATA_PF_P1A`, `STRATA_PF_P1A_L2`, `STRATA_DFLASH_WMMA`, `STRATA_HIP_FAST_DEC`.
- `STRATA_SH_STREAM` is deliberately left out on discrete RDNA3 (`engine/include/strata/core/gfx11_extra.hpp:40`).
- Bare `--prefill auto` takes 32,768-token chunks on Linux (`engine/include/strata/core/gfx11_extra.hpp:149-156`).
- Both sets are applied at start by `engine/src/core/arch_defaults.cpp:320` and `:335`. A value the user sets always
  wins (`engine/include/strata/core/gfx11_extra.hpp:12`).
- Note: `docs/AMD_HIP.md:303-314` still lists several of these as opt-in on gfx11. The header is newer; the doc and
  the code disagree. Treat the header as the truth.

### 2.5 RDNA3-specific decode kernels (`STRATA_HIP_FAST_DEC=1`)

- `rdna_q6k_kernel<NC>` and `rdna_kq_kernel<FMT, NC>` (Q4_K, Q5_K, IQ4_XS, IQ3_S): see section 3.4.
- `rdna_q80_wmma_t8_kernel`: Q8_0 x q8_1 on INT8 WMMA for windows of 8–16 tokens
  (`engine/src/kernels/cuda/rdna_mmvq.cu:278-281`, `engine/src/kernels/cuda/native_mmvq.cu:3702`).
- `rdna_gr.cu`: split-K down + partial-folding up for the HC read with DPP reductions
  (`engine/src/kernels/cuda/rdna_gr.cu:4-7`).
- **Risk found (derived):** `rdna_gr.cu` hard-codes Flash-Next's shape, `constexpr int N = 2560, HC = 4, ..., LR = 320`
  (`engine/src/kernels/cuda/rdna_gr.cu:29`), with no `kCompiledGeometry` assert in that file. It is selected whenever
  `STRATA_HIP_FAST_DEC=1` on gfx11 (`engine/src/kernels/cuda/rdna_gr.cu:555-571`,
  `engine/src/kernels/cuda/fused_gr.cu:4295-4296`), which is the gfx1100 default. I found no shape guard on that
  path. A q4-shape HIP build may therefore mis-run the HC read on our card. The PR states HIP runtime was never run,
  so this is unverified either way.

### 2.6 HIP/ROCm bugs and workarounds

| Problem | Workaround in Strata | Citation |
| --- | --- | --- |
| First launch of a graph can deadlock: host is inside `hipGraphLaunch` waiting for a runtime lock while the runtime's worker waits for the GPU, which spins on a host flag (gfx1151, about 1 run in 6) | Raise the flag BEFORE the first launch of each graph (mode 2 is the HIP default); costs about 1.4% if done every launch | `engine/src/core/verify.cpp:428-446` |
| Cross-stream event dependencies cost more than the work they hide | Shared-expert side stream off on HIP: R9700 62.9 tok/s without the fork vs 43.4 with it | `engine/src/core/verify.cpp:406-411`, `docs/AMD_HIP.md:276-282` |
| ROCm hands out hardware queues per stream priority; a copy stream sharing a queue with the window graph queues behind it and the graph times out waiting for the flag the copy raises | Opt-in high-priority copy stream | `engine/src/core/verify.cpp:1359-1367` |
| About half of fresh Linux starts on gfx12 read prompts 10–23% slower | Ordered opening of two GPU queues at start ("queue priming") | `docs/AMD_HIP.md:312`, `:785` |
| First prompt pays two one-time hipBLAS library loads (about 2.5 s on an R9700) | Tiny BF16 and FP16 warm-up products at load | `engine/include/strata/prefill/prefill.hpp:52-55`, `docs/AMD_HIP.md:418-419` |
| Verify timeouts while the kernel reclaims host pages pinned through a KFD userptr (GPU queues are suspended meanwhile) | `HSA_USERPTR_FOR_PAGED_MEM=0` (2x R9700, ROCm 7.2) or `GPU_PINNED_MIN_XFER_SIZE=1048576` (RX 6800, ROCm 7.2.4, the same ROCm version as the target machine). systemd: use `MemoryMax`, never `MemoryHigh` | `docs/AMD_HIP.md:374-388` |
| Large pinned host allocations can fail on ROCm even when RAM is free | mmap the experts; one reusable pinned staging buffer for uploads | `docs/AMD_HIP.md:254-255`, `docs/AMD_HIP_PERFORMANCE.md:7-9` |
| Card also drives the desktop: amdgpu moves memory to system RAM under VRAM pressure and the OOM killer can end the compositor | Reserve more VRAM (`--vram-reserve-mib 3072`) | `docs/AMD_HIP.md:256-258` |
| Integrated GPUs reset when KFD evicts queues during a dispatch that sits in a barrier | Wait until the process's KFD eviction counter is quiet for 2 s before READY; quiet teardown order | `engine/include/strata/core/kfd_settle.hpp:1-15`, `engine/include/strata/core/kfd_quiet.hpp:1-19` |
| hipBLASLt 1.2.2 (system ROCm 7.2.4) plain path is "far off"; its tuning table roughly doubled prompt speed | Per-arch, per-version solution tables | `docs/AMD_HIP.md:408-411` |
| HIP keeps a commit graph after every window; the one-token self-commit is CUDA-only by default | `STRATA_ONE_TOKEN_COMMIT=1` opt-in on HIP | `engine/src/core/verify.cpp:448-450`, `:554-560` |
| L2-prefetch hint kernel and the interleaved small-batch mat-vec (`native_mmvq_il`) are CUDA-only | Not available on HIP | `engine/src/core/verify.cpp:1583-1584`, `engine/src/kernels/cuda/native_mmvq.cu:4255-4262` |

Pinned memory and `LimitMEMLOCK`: **not found** as a systemd setting. What exists: tests need a memlock limit above the
shell default (`docs/AMD_HIP.md:214`), containers are run with `--ulimit memlock=-1` (`docs/AMD_HIP.md:605`), and the
split engine raises the `RLIMIT_MEMLOCK` soft limit to the hard limit itself (`engine/src/split/src/memlock.hpp:8`).

### 2.7 RDNA3 vs RDNA4 findings

- Same kernels and limits (`docs/AMD_HIP.md:392-393`). Differences are in defaults and WMMA layout.
- hipBLASLt tuning matters on gfx1100 but not on gfx1201: RX 7900 XTX 6.5K prompt 857 -> 1,524 tok/s with the table
  (`docs/AMD_HIP.md:676`); R9700 with hipBLASLt 1.2.0 or 1.4.1 gained 0–3% (`docs/AMD_HIP.md:684`).
- Exact long-prompt QSA scorer: default on gfx12, opt-in on gfx1100. RX 7900 XTX gained 10–13% at about 131K tokens
  and 22% at 240K (`docs/AMD_HIP.md:352-366`).
- `STRATA_HIP_PROMPT_F16` (FP16 in and out for prompt GEMMs) is slower on gfx1201 (x0.70–0.72) and is for RDNA2
  (`docs/AMD_HIP.md:526`).

### 2.8 Why AMD is slower per unit of bandwidth

No explicit analysis of this was found. Evidence that points at causes:

- Fixed cost per graph node (about 2.4 us) and expensive cross-stream dependencies (section 2.6).
- Emulated CUDA byte intrinsics until they were replaced (+15% from one instruction, section 2.3).
- A router kernel with a serial FP64 sum: replacing it gave R9700 62.4 -> 70.0 tok/s (`docs/AMD_HIP.md:778`).
- No interleaved small-batch mat-vec path on HIP (section 2.6).

Measured AMD decode numbers (all Flash-Next, hybrid CPU + GPU experts unless stated, so not comparable to our case):

| Card | Model / config | Decode | Citation |
| --- | --- | --- | --- |
| RX 7900 XTX, Ryzen 9 7950X3D, ROCm 7.1, 272 W cap | Orca IQ3_XXS, `--spec 4` | 55.5–59.2 tok/s | `docs/AMD_HIP_PERFORMANCE.md:76-86` |
| RX 7900 XTX, ROCm 7.1.1 vs 10.2 nightly | IQ3_S | 62.0 vs 61.0 tok/s | `docs/bench-results/COMMUNITY.md:42` |
| RX 7900 XTX + RX 6800 XT helper | UD-Q4_K_XL, 1M context | 97 tok/s long coding, 39 at full 1M depth | `docs/bench-results/COMMUNITY.md:97` |
| R9700 32 GB | IQ3_S | 86–94 tok/s | `docs/AMD_HIP.md:431-435` |
| RX 9060 XT 16 GB | Coder IQ1_M | 27.1 tok/s; llama.cpp HIP on the same card 20 | `docs/AMD_HIP.md:501` |
| RTX PRO 5000 72 GB (reference, all experts in VRAM) | IQ3_S, `--spec 4` | 192–260 tok/s | `docs/DETAILS.md:1729` |

---

## 3. Quantised-weight handling

### 3.1 Contract: integer dot products against q8_1 activations

- Weights stay as unmodified row-major GGUF blocks. Activations are quantised to llama.cpp's q8_1 blocks: 32 int8
  values plus an fp16 scale and an fp16 sum of the ORIGINAL floats, 36 bytes per 32 values
  (`engine/include/strata/kernels/native_mmvq.hpp:20-26`, `:42-44`, `engine/include/strata/kernels/iq_kernels.hpp:5-7`).
- One quantisation serves several weight matrices that share an input
  (`engine/include/strata/kernels/native_mmvq.hpp:42`).
- Quantise kernel: one thread per element, the wave computes `amax` and `sum` by wave reductions, `d = amax / 127`
  (`engine/src/kernels/cuda/native_mmvq.cu:166-181`).
- The kernels are adapted from llama.cpp commit `3cf03257` (`quantize.cu`, `vecdotq.cuh`, `mmvq.cu`), so "a weight
  means exactly what it means in llama.cpp" (`engine/src/kernels/cuda/native_mmvq.cu:1-3`,
  `engine/include/strata/kernels/iq_kernels.hpp:5-7`).
- Error scale of this contract: relative L2 about 0.0026 against a raw-FP32 reference, "reflecting Q8 activation
  arithmetic" (`docs/AMD_HIP_PERFORMANCE.md:119-123`).

### 3.2 What is read natively and what is converted

| Tensor class | How Strata reads it | Citation |
| --- | --- | --- |
| Dense projections, embedding, head | Native GGUF blocks: Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS. Block sizes: Q4_K 144, Q5_K 176, Q6_K 210, IQ4_XS 136 B per 256; Q8_0 34 B per 32 | `engine/include/strata/kernels/native_mmvq.hpp:8-24` |
| Routed experts | Native blob per expert: `[gate rows | up rows | down rows]`, raw GGUF slices; any i-quant / K-quant pair with valid row sizes | `engine/include/strata/kernels/iq_kernels.hpp:43-50`, `engine/src/kernels/cuda/iq_kernels.cu:5806-5823` |
| Routers, HC down/up/inject, indexer projections, SSM alpha/beta, PLE key/value | Read as BF16. Files that store them otherwise are converted at pack time with `--compat-bf16` (round to nearest even) | `terminal/tools/iq_pack.py:67-91`, `docs/UNSLOTH_Q4.md:96-99` |
| Norms, `ssm_a`, `ssm_dt`, `ssm_conv1d` | F32 | `terminal/tools/iq_pack.py:86-90` |
| PLE conv | F16 | `terminal/tools/iq_pack.py:85` |
| n-gram table | Never packed; read from its GGUF shard in the stored format | `terminal/tools/iq_pack.py:65` |

- Why the HC weights are BF16: the residual/router/GDN/QSA/PLE kernels were written for BF16 small projections
  (`terminal/tools/iq_pack.py:68-70`). Cost of the conversion on Unsloth files: 195 Q8_0 tensors rounded to BF16, largest
  absolute error 0.0144 in `hc_ffn_up` (`docs/UNSLOTH_Q4.md:110-111`), and perplexity 6–9% above llama.cpp on Strix
  Halo (`docs/UNSLOTH_Q4.md:263-265`).
- The better path: read the file's own Q8_0 HC projections (`STRATA_HC_Q8`). It halves the 13.3 MB each read moves and
  gave about +9% decode on Strix Halo (`docs/AMD_HIP.md:747-750`). Quality of the 8-bit read vs BF16: KL 0.0251,
  top-1 95.4% over 4,995 positions, which equals the CPU-vs-GPU rounding noise (`docs/AMD_HIP.md:752-766`).
- For our file: HC down/inject is Q8_0 and HC up is Q6_K. Strata has no direct Q6_K HC read; the PR routes the fused HC
  names through the BF16 pack path (PR text, "Limits"). A native Q8_0 + Q6_K HC kernel is something we must write
  ourselves. **(derived)**

### 3.3 Pack format (install-time artefacts)

From `terminal/tools/iq_pack.py:9-24`:

- `index.txt`: the tensor table the engine loads. Quantised dense tensors carry shape only and are served from the GGUF.
- `dense.bin`: the BF16 / F16 / F32 tensors in the form the engine reads them.
- `native_experts.txt`: one line per layer: `layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard]`.
- `experts.bin` (optional): per layer, one blob per expert. Not needed when the GGUF is read in place
  (`docs/UNSLOTH_Q4.md:81`).
- `conversions.json`: every converted tensor with method, exactness, largest error, source SHA-256.
- `tokenizer/`: exported from the GGUF metadata.

Other formats in the tree:

- "Q2_0": Strata's own 2-bit format, 18 bytes per 64 weights; the original pack form for experts, with an AVX-512 VNNI
  CPU kernel (`engine/include/strata/kernels/native_mmvq.hpp:23`, paper section 6 finding 6). The MTP drafter's experts
  are stored this way, with gate/up rows interleaved, then down, then the scale planes
  (`PR:terminal/tools/mtp_rt_q4.py:18`, `:69`, `:103`).
- NVFP4: 36 B per 64 weights, with a 16-byte per-expert tail `{s_gate, s_up, s_down, 0}`
  (`engine/include/strata/kernels/hip_unsloth_dp4a.hpp:59`, `engine/src/kernels/cuda/iq_kernels.cu:5824-5829`).
  **(shallow)** `docs/NVFP4.md` was not read.
- 4-bit "nibble" expert slots (`STRATA_EXPERT_NIBBLE`): gate/up re-encoded as 4-bit codes in the VRAM slot, only for
  IQ2_S / IQ3_XXS / IQ3_S at n_embd 2560 (`engine/include/strata/kernels/iq_kernels.hpp:59-61`). Not applicable to us.
- Lossless load-time repacks for speed, bitwise-equal output: Q8_0 into a `qs` plane plus a `d` plane
  (`STRATA_Q8_PACKED`), Q6_K into ql / qh / scales / d planes (`STRATA_Q6_PACKED`)
  (`engine/include/strata/kernels/native_mmvq.hpp:103-106`, `:131-134`). Both are in the gfx1100 default set.

### 3.4 Mat-vec kernel designs

Generic CUDA layout (llama.cpp's):

- Single column: 4 warps per block, 1 row per block (4 rows for small K). Multi-column "exact" mode keeps that layout so
  every column is bitwise equal to a single-column call (`engine/src/kernels/cuda/native_mmvq.cu:1242-1246`).
- Interleaved small-batch kernel (`native_mmvq_il`, 2–8 columns): reads an interleaved copy of the activations; a
  measured table per (quant type, column count, row-count class) picks 1, 2 or 4 rows per warp
  (`docs/MMVQ_IL_TABLE.md:3-10`). CUDA only.

RDNA3 layout (`rdna_mmvq.cu`), the most directly reusable design:

- One wave32 per output row, 8 rows per 256-thread block, grid = `ceil(n_out / 8)` blocks
  (`engine/src/kernels/cuda/rdna_mmvq.cu:81-86`, `:254`).
- Each lane owns 8 weights of every 256-weight super-block: two 32-bit loads, decode in registers, two `sudot4`
  against the activation words, one `fmaf` into a per-column accumulator
  (`engine/src/kernels/cuda/rdna_mmvq.cu:106-124`).
- No LDS and no `__syncthreads` (except the IQ3_S grid). Final reduction by DPP, lane 0 stores
  (`engine/src/kernels/cuda/rdna_mmvq.cu:126-130`).
- Columns (window tokens) are a compile-time template parameter NC = 1..8; the weight decode is done once per
  super-block and applied to all NC columns. Windows of 9–16 are sliced into two launches
  (`engine/src/kernels/cuda/rdna_mmvq.cu:230-243`, `:400-403`).
- Loop unroll factor depends on NC: 5 for NC <= 2, 3 for NC <= 4, else 2
  (`engine/src/kernels/cuda/rdna_mmvq.cu:81`, `:160`).
- "Pair" form: a second matrix of the same input in the same launch (`w2`, `y2`), used to fuse two projections
  (`engine/src/kernels/cuda/rdna_mmvq.cu:87-92`).
- In-register decodes:
  - Q6_K: low nibble + 2 high bits, then a SWAR subtract of 32 per byte
    (`engine/src/kernels/cuda/rdna_mmvq.cu:108-116`).
  - IQ4_XS: 4-bit indices through `iq4_lut4`; sub-block scale `ls` from `scales_l` and `scales_h`; factor
    `d * (ls - 32)` (`engine/src/kernels/cuda/rdna_mmvq.cu:201-208`).
  - Q4_K / Q5_K: nibble (plus the fifth bit for Q5_K), 6-bit scale and min unpacked from the 12-byte scales field;
    the min term uses a second dot against all-ones: `d8 * (f1 * s1 - f2 * s2)`
    (`engine/src/kernels/cuda/rdna_mmvq.cu:209-241`).
- Dispatch limits: Q4_K and Q5_K take this kernel only for windows of 4 or more columns unless
  `STRATA_RDNA_KQ_ALL` is set; IQ4_XS and Q6_K always (`engine/src/kernels/cuda/rdna_mmvq.cu:406-419`). The reason for
  the 4-column threshold is not stated.
- Q8_0 on INT8 WMMA for 8–16 columns: 128-thread block = 4 waves, 64 output rows x up to 16 token columns; each K step
  stages one 32-element activation block per column in LDS and runs two 16x16x16 INT8 WMMA ops, scaling per block in
  FP32 (`engine/src/kernels/cuda/rdna_mmvq.cu:278-331`).
- Measured timings for these RDNA3 kernels: **not found** in the tree.

Other measured kernel numbers:

- HC up projection on the old path: 10,240 rows of 320 with one 160-thread block per row took 20.6 us for 6.5 MB
  (`engine/include/strata/kernels/fused_gr.hpp:4-6`), which is about 315 GB/s. Card not named. **(derived rate)**
- Q5_K head at 5 tokens: 899 -> 491 us with the interleaved kernel on an RTX PRO 5000 (`docs/MMVQ_IL_TABLE.md:9`).

---

## 4. MoE specifics

### 4.1 Router

- Weights are BF16 (the pack converts F32 routers whose values are exactly BF16: `terminal/tools/iq_pack.py:32-33`).
- Whole window in 2 launches: one multi-column BF16 GEMV that reads the weight once, one top-k
  (`engine/src/core/verify.cpp:2652-2668`).
- **The fast native router is hard-wired to 512 experts and top-10**: the condition is `NE == 512 && K == 10`
  (`engine/src/core/verify.cpp:2659`). For 256 x 8 the code falls to `moe_route_window` only if `STRATA_ROUTE_WIN=1`,
  otherwise to 2 launches PER TOKEN (`engine/src/core/verify.cpp:2670-2684`, `:306-320`). The window form measured
  3.34 -> 1.39 ms of routing per window and +9% decode on an R9700 with the 256-expert Coder
  (`engine/src/core/verify.cpp:2671-2675`).
- Selected ids and weights stay on the device. A device-side `resident_plan` turns them into expert blob pointers
  through a residency table `[n_layers x n_expert] -> slot or -1` (`engine/src/core/verify.cpp:2709-2712`,
  `engine/include/strata/core/verify.hpp:89-96`).
- The softmax / weight normalisation formula was not read. **(shallow)**

### 4.2 Grouped expert execution

- Design rule: never loop over experts with per-matrix launches. Five launches per expert at 48 layers would be about
  1,550 launches per token; grouping makes it four per layer (`engine/include/strata/kernels/s2_expert_grouped.hpp:8-19`).
- The hit list is passed as DATA so one captured graph with the maximum grid serves every routing outcome
  (`engine/include/strata/kernels/s2_expert_grouped.hpp:21-23`).
- `native_expert_grouped` interface: group g = one expert blob at device address `grp_ptr[g]`; its entries
  `[grp_start[g], grp_start[g+1])` are the window rows that routed to it; `ent_tok[e]` selects the activation column,
  `ent_dst[e]` the output row. Counts are read on the device (`engine/include/strata/kernels/iq_kernels.hpp:79-88`).
- Default gate/up kernel: 256-thread blocks, 8 rows per block (one warp per row), `blockIdx.x` over the 2 x n_ff rows
  (gate then up), `blockIdx.y` striding over groups (`engine/src/kernels/cuda/iq_kernels.cu:2107-2146`).
- Multi-entry variant: a group's entries are taken 4 at a time and each weight part is decoded once per pass. 4 keeps
  about 48 registers; 8 would need 64–80 (`engine/src/kernels/cuda/iq_kernels.cu:2148-2151`).
- Launch sequence: gate/up, SwiGLU, quantise h to q8_1, down. Mode 8 fuses the first three: a block takes 32 h rows
  (64 weight rows), so one 32-lane wave holds exactly one q8_1 block of h and quantises it in the epilogue
  (`engine/src/kernels/cuda/iq_kernels.cu:6592-6597`).
- AMD layouts (`STRATA_EXP_MODE`): mode 2 computes TWO rows per wave to keep two independent load chains in flight;
  mode 4 four rows; mode 7 keeps the group's activations in LDS (64 gate/up rows per block, 4 entries in LDS at once);
  mode 8 adds the fused epilogue (`engine/src/kernels/cuda/iq_kernels.cu:5900-5903`, `:5983-6009`, `:6258-6259`).
  Default on non-gfx906 HIP is mode 0, the CUDA layout (`engine/src/kernels/cuda/iq_kernels.cu:5894-5896`).
- EXPDEC (in the gfx1100 default set): the group's activations are staged in shared memory so the per-entry apply does
  not re-read 36-byte q8_1 blocks with scattered 4-byte loads. Per-expert / per-entry cost 5.20 / 1.26 us default vs
  3.73 / 0.64 us on an RTX 2080 Ti with IQ3_S gate/up; end to end only +1.1% decode
  (`docs/EXPERTDEC.md:10-16`, `:89`, `:105-108`). Its format list does not include IQ4_XS gate/up or Q4_K down
  (`docs/EXPERTDEC.md:18-19`), so it does not apply to our file. **(derived)**
- "Clean-room" AMD variants for the Unsloth formats, including IQ4_XS and Q4_K, with hoisted weight decode and fused
  mode 8, are declared in `engine/include/strata/kernels/hip_unsloth_dp4a.hpp:4-21`. The implementation
  (`engine/src/kernels/hip/hip_unsloth_dp4a.cu`, `hip_unsloth_verify.cu`) was not read. **(shallow)**

### 4.3 Shared expert and combine

- `shared_expert_multi` runs gate / up / down for the window and applies the sigmoid shared gate
  (`engine/src/core/verify.cpp:2770-2773`).
- One combine launch for the window: weighted sum of the K expert rows plus the shared expert
  (`engine/src/core/verify.cpp:2979-2981`).

### 4.4 Expert cache: what still helps when everything is resident

- A static residency table makes the graph "zero-doorbell": no host involvement per layer
  (`engine/src/core/verify.cpp:3261-3274`, `:2709`).
- The slot indirection (expert id -> slot -> pointer) lets experts move without recapturing the graph
  (`engine/include/strata/kernels/s2_expert_grouped.hpp:44-45`). With a fixed layout we can drop the table and compute
  the address as `base + (layer * n_expert + id) * blob_bytes`. **(derived)**
- Slots sized per layer instead of to the largest expert fitted 3,556 experts instead of 2,673 (paper, section 6
  finding 8). Not relevant when all blobs have one size, as in our file.
- A routing profile (`--dump-routing`, `make_profile.py`) ranks (layer, expert) pairs by frequency
  (`PR:terminal/tools/make_profile.py:22`). Could be used to place hot experts contiguously; no measurement of a
  locality gain from ordering was found.

---

## 5. MTP speculative decoding

### 5.1 The draft head

- One extra block. Cell i pairs the main model's FINAL multi-stream residual at position i with the token at position
  i+1 and predicts the token at i+2; its own residual feeds the next draft step
  (`engine/include/strata/core/mtp.hpp:3-7`).
- Structure (`engine/include/strata/core/mtp.hpp:9-11`):
  `e = fc_embedding(norm(embed(tok)))`, `h = fc_hidden(norm(R))`, `R = h + e` -> attention HC read -> QSA attention
  with its own K/V -> MLP HC read -> MoE (routed + shared) -> residual write -> final mixer -> output head.
- Runtime shortcuts that only affect draft quality (`engine/include/strata/core/mtp.hpp:13-19`):
  - large projections as Q8_0 through the multi-column MMVQ;
  - DENSE attention over every cell the layer has seen, so speculative cells never touch indexer state and are simply
    overwritten;
  - all of the block's routed experts resident in VRAM.
- Profile stage names give the per-step kernel list: embed + fc_emb, hnorm + fc_hidden + add, HC read (attn),
  k/v + append, q + norm-rope, attention, gate + o_proj, HC read (mlp), router, experts, shared, combine + write,
  HC read (mixer), head GEMV, argmax + prob, select (`engine/src/core/mtp.cpp:1023-1027`).
- (derived) One draft step is therefore about one QSA layer plus one output-head pass. The head (0.42 GB for our file)
  dominates its byte traffic, which is why the draft vocabulary subset matters.

### 5.2 Draft vocabulary subset

- The draft head only proposes tokens from a subset of the vocabulary (`rt/draft_vocab.bin`); the rows are gathered
  into a separate smaller head at bind time (`engine/src/core/mtp.cpp:939-955`,
  `engine/include/strata/core/mtp.hpp:77-79`).
- Shipped subsets: default includes all CJK tokens; `en` is about 40K tokens, about 110 MiB less VRAM and 1–2% faster
  for English; `cyrillic`, `fr`, `latin` add scripts (`docs/DETAILS.md:390`,
  `engine/include/strata/core/mtp.hpp:77-78`).
- Measured on an RTX PRO 5000 with IQ3_S: Russian 180.0 -> 227.6 tok/s with the right subset; Chinese 238.4 -> 199.2
  with the wrong one (`docs/DETAILS.md:390`).
- Optional 4-bit copies of the drafter's projections and draft head (`--mtp-q4`)
  (`engine/include/strata/core/mtp.hpp:72-76`).
- The main head has an optional sign-bitplane argmax screen (`vhead_bitplane_argmax`,
  `engine/src/core/verify.cpp:3134`). Its design was not read. **(shallow)**

### 5.3 Draft loop and `--spec` / `--spec-min-p`

- `--spec N` is the window size: last accepted token + N-1 drafts (`engine/include/strata/core/verify.hpp:3`; PR text:
  "Window 1 offers no drafts"). Setup default is `--spec 4 --spec-min-p 0.5` (`docs/DETAILS.md:389`).
- A draft round is one captured "round" graph (catch-up over the window's T cells for the drafter's own K/V, then the
  first draft from the last accepted row) plus one captured "step" graph per further draft
  (`engine/src/core/mtp.cpp:1606-1608`, `:1616-1627`).
- With `min_p <= 0` all steps are launched back to back and the host only collects results
  (`engine/src/core/mtp.cpp:1937-1947`).
- With `min_p > 0` the host waits for each draft's probability and launches the next step only while `p >= min_p`
  (`engine/src/core/mtp.cpp:1999-2023`). This is one host round trip per draft.
- An adaptive window-size policy driven by measured round times exists (`docs/DETERMINISTIC.md:10-11`;
  `engine/src/spec/draft_policy.cpp`, 49 KB, not read). **(shallow)**

### 5.4 Verification, acceptance, rollback

- Every kernel in the window is either the single-token kernel applied per token or a multi-token kernel with the same
  per-token arithmetic. So row t's argmax is bit for bit what plain greedy decoding would produce, and a draft is
  accepted exactly when greedy decoding would have produced it (`engine/include/strata/core/verify.hpp:4-8`).
- The argmax of the last accepted row is the next window's first token, so a window always yields at least 1 token.
  **(derived from `verify.hpp:3-8`)**
- State handling (`engine/include/strata/core/verify.hpp:13-18`):
  - The window appends K/V and indexer keys for all T positions and leaves the GDN state UNTOUCHED. The recurrence
    kernel runs "from the untouched state" and only produces outputs (`engine/src/core/verify.cpp:2001`).
  - `commit(n_keep)` then advances the GDN conv history and recurrent state by REPLAYING the kept tokens from inputs the
    window stored (per layer: qkv, conv output h, gate, beta for every row:
    `engine/src/core/verify.cpp:1897-1900`).
  - The indexer's raw key tail is restored from a snapshot and the accepted keys are re-appended, because a rejected
    key can land in a slot the current block still needs.
  - The PLE history is set to its snapshot after token `n_keep - 1`.
  - Rejected K/V cells are not rolled back; they are overwritten when those positions are processed again, before any
    query can read them.
- The commit is its own captured graph: all GDN layers in two launches (`gdn_commit_layers`), all QSA layers' tail
  restore + indexer append in one launch, one indexed copy for the PLE history
  (`engine/src/core/verify.cpp:3468-3470`, `:3487`, `:3494`, `:3516`, `:3563`).
- A one-token window can advance the state inside the window graph and skip the commit graph (CUDA default, HIP opt-in)
  (`engine/src/core/verify.cpp:448-450`, `:1511`).
- Sampling: by default a draft is accepted when the sampled token equals it. Optional rejection sampling against the
  drafter's distribution exists (`STRATA_SPEC_PROB=1`, `engine/include/strata/core/verify.hpp:177-181`); measured on
  Strix Halo at temperature 1.0: accepted drafts 52.8% -> 59.9%, 41.1 -> 44.9 tok/s (`docs/DETAILS.md:1745`).

### 5.5 Measured acceptance and speed-ups

Flash-Next:

- 2.4–3.2 tokens per pass with up to 3 drafts; 1.6–1.8x overall (`docs/HOW_IT_WORKS.md:39-46`).
- Plain 47–57 tok/s -> 82–92 tok/s at 4K on an RTX 5070; less than the 2.5–3x of all-in-VRAM engines because each
  extra window token routes to its own CPU experts (paper, section 6 finding 2).
- Offline acceptance of the transcribed MTP layer: 0.89 / 0.86 / 0.85 at draft steps 1–3
  (`engine/include/strata/core/mtp.hpp:3-4`).

Qwen4-35B-A3B (PR text; RTX 4090, i9-14900K, UD-Q4_K_XL, CUDA; 300–400 token greedy runs):

| Config | Acceptance | Tokens / round | Decode tok/s |
| --- | --- | --- | --- |
| No MTP | — | 1 | about 103 |
| `--spec 2`, factual | 0.775–0.804 | 1.78–1.81 | 224–230 |
| `--spec 4`, factual | 0.379 | 2.12 | 168–185 |
| `--spec 6`, factual | 0.220 | 2.08 | 136 |
| `--spec 2` / 4 / 6, counting | 0.993 / 0.694 / 0.436 | 1.99 / 3.06 / 3.16 | 254 / 265 / 208 |
| `--spec 2` / 4 / 6, creative | 0.549 / 0.296 / 0.165 | 1.55 / 1.88 / 1.82 | 201 / 166 / 120 |
| `--spec 2`, temperature 0.7 | about 0.56 | — | 201 |

- `--spec 2` is best for factual and creative text, `--spec 4` only for highly predictable text, `--spec 6` loses
  everywhere (PR text).
- By content with `--spec 2`: counting 251–257, code 236–242, factual 218–237, creative 201–206, Chinese 193–220 tok/s
  (PR text).
- MTP output was token-for-token identical to non-MTP output (PR text).
- Time to first token 126 ms (PR text).

### 5.6 Prompt-lookup drafting

- When the reply repeats the context (code edits), drafts of up to 5 tokens come from the earlier copy; gated by
  measured acceptance and cost. Code edits 6–11% faster, other text unchanged (`docs/HOW_IT_WORKS.md:43-46`).
- Longer lookup windows (up to 12–16) run as two groups of 8; file rewrites +11–14% on an RTX A6000
  (`docs/DETAILS.md:1296`).
- Implementation (`engine/src/spec/suffix_drafter.cpp`) not read. **(shallow)**

---

## 6. Prefill (prompt processing) **(shallow: architecture from headers and docs; `prefill.cpp` not read)**

- Chunks of T tokens through all layers, leaving session state exactly where the token path would
  (`engine/include/strata/prefill/prefill.hpp:3-5`).
- Per layer: dense projections are tensor-core GEMMs with quantised weights dequantised to FP16 ON THE FLY and BF16
  weights used as they are; recurrences walk the chunk inside one kernel; routed experts are grouped by expert
  (`engine/include/strata/prefill/prefill.hpp:5-8`).
- Chunk sizes: up to 8,192 by default, 32,768 on gfx11/gfx12 Linux (`docs/DETAILS.md:1590`,
  `engine/include/strata/core/gfx11_extra.hpp:149-156`). A 20K prompt as one chunk instead of 16,384 + tail gave +12%
  on an R9700 (`docs/DETAILS.md` "Bare `--prefill auto`" row in the "On by default" table).
- GEMM backends on AMD:
  - hipBLAS / hipBLASLt for FP16 and BF16 products, with a per-arch, per-version solution table
    (`docs/AMD_HIP.md:639-656`). A table changes the algorithm, so results are not bit-identical
    (`docs/AMD_HIP.md:82-84`).
  - Own WMMA kernels: FP16 projections on a 128 x 256 WMMA GEMM (`STRATA_PF_GEMM`), WMMA prompt attention
    (`STRATA_HIP_WMMA`, 7.2–7.5x the portable kernel), fused int8 prompt experts on the matrix cores
    (`STRATA_PF_FUSED`) (`docs/AMD_HIP.md:303-304`, `:463-469`, `:779`).
  - llama.cpp's MMQ kernels were removed from the tree in 0.2.16 (`engine/cmake/backends/hip.cmake:30`). The reason
    is not stated there.
- Fused int8 prompt experts: one layer of 2,048 tokens took 24.5 ms with MMQ and 4.4 ms fused, for Q2_0 gate/up on an
  R9700 (`docs/AMD_HIP.md:783`).
- A test target exists for our exact expert mix on the fused prompt kernels: "the pinned UD-IQ4_XS's i-quant / Q8_0
  pairs" (`engine/cmake/backends/hip.cmake:103-106`); gfx12 only.
- GDN in prefill (`docs/GDN_CONTRACT.md`):
  - Math per value head: `gate = softplus(alpha + dt) * ssm_a`, `beta = sigmoid(.)`; conv = SiLU of a causal 4-tap
    depthwise filter, then q and k L2-normalised per head; `kv = S^T k`, `delta = (v - g * kv) * beta`,
    `S <- g * S + k delta^T`, `o = S^T q / sqrt(128)` using the UPDATED state; output
    `o * rsqrt(mean(o^2) + 1e-6) * gamma * sigmoid(z)` (`docs/GDN_CONTRACT.md:45-51`).
  - Value head `vh` uses key head `vh % HK`, not `vh / 3` (`docs/GDN_CONTRACT.md:9-11`).
  - The recurrence is sequential in tokens. Chunked variants: 32-token FP32 chunks on CUDA (1.8x on the recurrence on
    an RTX 5090, slower on small cards), 16-token WMMA chunks on gfx11 (about 2% end to end on Strix Halo, first-token
    KL 0.004–0.007) (`docs/DETAILS.md:1284`, `docs/AMD_HIP.md:316-342`).
- Measured prefill on an RX 7900 XTX (Flash-Next, experts streamed from RAM, so a lower bound for our case):

| Setup | Prompt | Speed | Citation |
| --- | --- | --- | --- |
| Orca IQ3_XXS, ROCm 7.1, hipBLASLt 1.1.0 table, MMQ build | 4,210 / 8,830 tokens warmed | 901 / 967 tok/s (control without the work: 457 / 479) | `docs/AMD_HIP_PERFORMANCE.md:81-86` |
| Swift 1.5 IQ3_XXS, hipBLASLt 1.4.1, table vs plain | 1.7K / 6.5K tokens | 682 -> 1,038 / 857 -> 1,524 tok/s | `docs/AMD_HIP.md:676` |
| IQ3_S, ROCm 10.2 nightly, hipBLASLt 1.5.0 table | 131,071 tokens | 926 -> 1,687 tok/s | `docs/AMD_HIP.md:678` |
| v0.1.40.2, all lendable expert slots covered in RAM | 74K tokens | 2,583 tok/s | `docs/AMD_HIP.md:809-811` |

- Qwen4-35B-A3B on the RTX 4090: about 5.9K tok/s end-to-end prefill at 1M tokens (PR text).
- Pitfalls documented: the first prompt after load is not a measurement; the first tuning case of a fresh process
  runs while clocks are still ramping (`docs/AMD_HIP.md:688-689`).

---

## 7. KV cache and attention

### 7.1 Algorithm and layouts (`qsa.hpp`)

- Per-token pipeline: KV append; indexer key append with pooling on block completion; per-cell indexer scores (ReLU
  per head, sum over heads, plus bias); top-k with ties by ascending index, returned ascending; gather through a page
  table; softmax GQA; output gate `attn * sigmoid(gate)` (`engine/include/strata/kernels/qsa.hpp:9-15`).
- Query head to KV head map is `q / (n_head / n_head_kv)`, not `q % kv` (`engine/include/strata/kernels/qsa.hpp:100`).
- RoPE rotates 64 of the 256 head dims (and of the 128 indexer dims), NEOX pairs
  (`engine/include/strata/kernels/qsa.hpp:102`).
- KV pools are paged: `[page][kv_head][page_size][head_dim]`; one head's consecutive cells are contiguous within a page
  (`engine/include/strata/kernels/qsa.hpp:63-73`).
- Indexer keys are stored FP32, because the selected ids are an exact contract and an fp16 store perturbs scores at
  the selection boundary: 128 B per token per layer (`engine/include/strata/kernels/qsa.hpp:79-85`).
- The MTP drafter's dense attention equals the sparse selection below 2,051 cells
  (`engine/include/strata/core/mtp.hpp:16-17`), i.e. short contexts are effectively dense attention.

### 7.2 Formats and bytes per token

| Format | Per cell and layer | Citation |
| --- | --- | --- |
| FP16 | 2,048 B | `engine/include/strata/kernels/kv_q8.hpp:3`, `:8` |
| int8 (default): int8 codes + one fp16 scale per 64 values per KV head | 1,056 B | `engine/include/strata/kernels/kv_q8.hpp:5-8`, `:25-27` |
| q4_0 with a Hadamard rotation before 4-bit rounding | 576 B | `engine/include/strata/kernels/kv_q4.hpp:4-5` |
| k8v4 (keys int8, values rotated 4-bit) | 23% less than int8 | `docs/DETAILS.md:252` |

- (derived) For our 10 QSA layers: int8 = 10,560 B + 1,280 B of indexer keys = about 11.8 KB per token. That is
  0.39 GB at 32K, 1.55 GB at 128K, 3.1 GB at 262K. q4_0 = about 7.0 KB per token.
- int8 only changes STORAGE: the gather dequantises selected cells into the FP16 scratch the attention kernels read
  (`engine/include/strata/kernels/kv_q8.hpp:10-12`). Newer int8 / WMMA attention kernels exist; not read. **(shallow)**
- q4_0 quality: perplexity +8–12% on long documents, about 4% faster at 128K (`docs/DETAILS.md:251`).
- With the rotated formats the query is rotated instead of the keys, since `<Hq, Hk> = <q, k>`, and the attention
  output is rotated back (`engine/src/core/verify.cpp:2321`, `:2616`).

### 7.3 Long context

- Decode vs context for Qwen4-35B-A3B on the RTX 4090 with int8 KV and KV streaming: 199 tok/s at 4K, 196 at 31K, 172
  at 126K, 173 at 252K, 150 at 504K, 129 at 1M (PR text). Attention stays bounded by top-2048 and the GDN state is
  fixed-size.
- KV streaming keeps the full KV in RAM and only the attended part in VRAM (`--kv-resident 32768`), about 13.7 KB of
  RAM per token for Flash-Next (`docs/DETAILS.md:253`).
- `--kv-grow`: the KV takes VRAM only for cells the requests reach; pays on cards of 24 GB or less with 128K+ contexts;
  on HIP it uses virtual memory management (`docs/DETAILS.md:254`).
- Top-k selection has several kernels by context depth; past about 135K cells a "wide" kernel runs. A fresh 500K-token
  prompt read 34% faster with it on an R9700 (`docs/AMD_HIP.md:368-372`). Selection timings on an R9700 for 256
  queries: 0.21 ms at 98K, 0.49 ms at 262K, 0.93 ms at 524K (`docs/AMD_HIP.md:791`).
- The per-row cost of block scores in decode: about 20 us more per call per window row at 131K on an RTX 2080 Ti
  (`docs/QSAROWS.md:9-14`).

### 7.4 Prompt / conversation caching **(shallow: docs only)**

- A continuing request reads only the tokens after what the engine already holds: the live session or one of up to 6
  RAM checkpoints of about 118 MB each (Flash-Next), taken at the start of each assistant turn and every 16K prompt
  tokens. A checkpoint is used only when the prompt starts with exactly its tokens (`docs/DETAILS.md:855-862`).
- The oldest checkpoint (in practice the end of the system prompt) is kept for good (`docs/DETAILS.md:858-860`).
- Claude Code stamps its system prompt with a billing header that changes on every request; the server pins it so the
  prefix stays stable (`docs/DETAILS.md:860-861`).
- Why checkpoints are needed at all: GDN state cannot be truncated to a prefix like a KV cache. The decode path solves
  the short rewind by replay (section 5.4); long rewinds need snapshots. What a snapshot contains in code
  (`engine/src/core/conversation_snapshot.cpp`) was not read.
- Parked conversations in a bounded host-RAM cache let alternating agents reuse their prompts
  (`docs/DETAILS.md:871`).

---

## 8. The n-gram / PLE table

- Two halves (`engine/include/strata/kernels/ngram.hpp:3-10`): a HOST hash that produces 16 row indices per token
  from the last three token ids (64-bit multiply / XOR), and a row gather from the table in the second GGUF shard.
- Hash properties that are easy to get silently wrong (`engine/include/strata/kernels/ngram.hpp:12-20`): XOR not sum;
  `% vocab_size` with non-power-of-two sizes; an EOS cuts the context forward; a missing predecessor is -1 (token 0
  is real); the token's own EOS does not cut its own context.
- 8 bigram heads + 8 trigram heads; the window is built once and only its prefixes are used
  (`engine/include/strata/kernels/ngram.hpp:37-39`, `:120-128`).
- Hash constants come from the file's metadata (`ple.layer_multipliers`, `.head_vocab_sizes`, `.head_offsets`) and are
  range-checked (`engine/include/strata/kernels/ngram.hpp:108-111`).
- Row layout: `ne0` is the fast axis, so a row is contiguous. Flash-Next: 160 values = 5 IQ4_NL blocks = 90 B
  (`engine/include/strata/kernels/ngram.hpp:49-52`).
- (derived) Our file: 128 values per row = 4 blocks = 72 B; 16 rows = 1,152 B per token; 160,003,584 rows x 72 B =
  11.52 GB, matching the shard size.
- IQ4_NL traps (`engine/include/strata/kernels/ngram.hpp:130-144`): the codebook has no `-8` offset at the pinned
  ggml commit, and the nibble order is split-half (byte j carries elements j and j+16), not interleaved.
- GPU half, one token (`engine/include/strata/kernels/ple.hpp:3-13`): key = grouped norm of `ple_key @ emb`; query =
  grouped norm of the hidden streams; value = `ple_value @ emb`; a signed-square-root sigmoid gate per stream; a causal
  4-tap conv over the history of NORMALISED rows; `out = hidden + gated + silu(conv)`.
- Trap: the conv input is the normalised gated value, not the gated value
  (`engine/include/strata/kernels/ple.hpp:15-20`).
- It runs once, in layer 1 (`engine/src/core/verify.cpp:1721`; file metadata `ple.layers = [1]`).
- IO modes (`engine/include/strata/kernels/ngram.hpp:158-175`, `docs/DETAILS.md:1231`):
  - `direct` (default): unbuffered 4 KiB reads, a bounded row cache of 1,048,576 rows, up to 256 reads in flight, a
    worker thread. Never keep the shard mapped while reading it direct: 311 -> 1,575 us per token.
  - `mmap`, and `ram` (map, pre-touch, mlock attempt).
- Keeping the table in RAM is the default when RAM allows table + 8 GiB (`STRATA_PLE_AUTO_RAM`). R9700: 8K prompt
  2,045 tok/s direct, 2,276 mmap, 2,506 in RAM (+22.5%); 32K +9.2%; decode unchanged (`docs/AMD_HIP.md:422-430`).
- Decode path: rows for the window are hashed on the host, prefetched, gathered into mapped pinned memory, and the
  graph copies them at layer 1 after waiting on a flag (`engine/src/core/verify.cpp:3874-3882`, `:1723-1724`). The
  gather overlaps with the draft round and layer 0 (`engine/src/core/verify.cpp:4154-4160`).
- Prefill path details (the "prompt ring", `STRATA_IO_THREADS`): not read. **(shallow)**

---

## 9. Tokenizer, chat template, server, protocol **(brief by request)**

- Tokenizer: a pure-Python byte-level BPE built from the GGUF metadata, "the reference implementation of record"
  (`terminal/tools/strata_tokenizer.py:1-14`). The decisive test is the exact round trip `decode(encode(s)) == s`
  (`terminal/tools/strata_tokenizer.py:9-14`).
- `qwen4` pre-tokenizer = the `qwen35` split regex plus `ignore_merges` (whole-piece vocabulary lookup before BPE)
  (`PR:terminal/tools/strata_tokenizer.py:159-160`, `:181`). Parity with llama.cpp `59b7165` on the real vocabulary:
  10 of 10 probes identical, including special-token parsing (PR text).
- Chat template: the GGUF's Jinja template rendered with Python `jinja2`, plus an extension for HF's
  `{% generation %}` tags, which Qwen4's template uses (`PR:terminal/serve/frontend.py:37`, `:62`; PR text).
- Reasoning effort: Qwen4's template accepts off / low / high / xhigh (no medium). The server probes which words the
  template accepts by rendering, then maps client words to the nearest accepted one
  (`PR:terminal/serve/frontend.py:74`, `:246`, `PR:terminal/serve/server.py:4645`).
- API mapping: OpenAI `reasoning_effort`, Anthropic `output_config.effort` or `thinking.budget_tokens` (under 2K =
  low, under 8K = medium, more = high); reasoning streams as `reasoning_content` or Anthropic `thinking` blocks. The
  levels are trained instructions, not a hard token limit (`docs/DETAILS.md:519-530`).
- Endpoints: `/v1/chat/completions`, `/v1/messages`, `/v1/responses` (`terminal/serve/server.py:5783`) and
  `/v1/messages/count_tokens` (`terminal/serve/server.py:7716`). A string search of `server.py` also finds
  `/v1/models`, `/health`, `/metrics` and `/props`; their line numbers were not recorded.
- Engine <-> server protocol: text lines over the engine's stdin / stdout. Engine prints
  `READY <max_context> stop hold holdb` (`engine/src/program/generate.cpp:16534`). Commands seen: `GEN <max_new>
  <id,id,...>`, `GENI` (with an image file), `SAVE` / `RESTORE`, `QUIT`; errors come back as `ERR ...` lines
  (`engine/src/program/generate.cpp:18644`, `:18715`, `:18945-18956`). The server does all tokenisation; the engine
  only sees token ids.
- Tool-call parsing, the token stream format back to the server, cancellation and sampling parameter transport:
  **not read**.

---

## 10. Test and parity methodology

| Layer | Tool | Metric and threshold | Citation |
| --- | --- | --- | --- |
| Build time | Geometry `static_assert`s in every kernel that pins a dimension, plus shape rules | Build fails with the field name | `engine/include/strata/core/geometry.hpp:5-9`, `engine/include/strata/core/geometry_checks.hpp` |
| Kernel vs kernel | `*_parity` executables; "exact" variants must be BITWISE equal to the incumbent kernel | memcmp | `docs/EXPERTDEC.md:48-57`, `docs/MMVQ_IL_TABLE.md:26-29` |
| Kernel vs FP64 oracle (GDN) | `gdn_harness` | Reordered-FP32 or mixed-precision variants pass if the oracle error is not above `max(floor, 3 x the incumbent's own error)`; floors 2e-3 (normalised max of the FP16 output) and 1e-4 (state); conv history exact | `docs/GDN_CONTRACT.md:74-82` |
| Cross-vendor decode | Weight-decode digests written by the CUDA build, checked by the HIP build | Equal digests | `engine/cmake/backends/hip.cmake:118-128` |
| Self-check at start on the user's card | `fused_gr_check` runs all HC-read variants with random data and keeps the newest that is bitwise equal to the plain read | Bitwise | `engine/include/strata/kernels/fused_gr.hpp:84-94` |
| Expert kernels vs ggml-cpu | `native_expert_parity_*` | Relative error vs the float product 1.1–1.3e-2 for Q4_0 pairs (this is quantised-activation noise), CPU vs GPU 1.1e-7 | `docs/UNSLOTH_Q4.md:278-280`, `:302-305` |
| Whole model vs llama.cpp | Teacher-forced: both engines get the same token ids and write the top-20 log-probs per position (`STRATA_LOGPOS`, `llama_get_logits_ith`) | Argmax agreement, top-5/10 overlap, KL over the reference's top 20 + rest bucket, perplexity | `docs/UNSLOTH_Q4.md:193-201`, `:223-225` |
| Quant vs quant | `quant_quality.py`: fixed 5-segment text set, 1,000 tokens each, top-64 log-probs per position | Top-1 agreement, mean and p99 KL | `terminal/tools/quant_quality.py:2-21` |
| A/B of a "changes bits" switch | First-window logits dumps and `kl_logits.py`; interleaved pairs of whole engine runs | Mean / median / max KL, top-1 same | `terminal/tools/par/kl_logits.py:2-3`, `docs/DETAILS.md:1273-1275` |
| End to end | Greedy id identity with and without drafting; needle retrieval; task suites | Identical ids | paper section 6 finding 3; PR text |

Reference noise scales worth remembering:

- Against llama.cpp on UD-Q4_K_XL: argmax agreement 99.0% (code) and 97.5% (thinking) on short prompts, KL 0.0008 and
  0.0016; after a 16K prompt 90–91%, KL 0.035–0.039. Every disagreement is at a near tie: where llama.cpp's own top-2
  gap is at least 0.2 (short) or 0.5 (long) the pick is always the same. Perplexities match within 3%
  (`docs/UNSLOTH_Q4.md:203-219`).
- llama.cpp's own CPU and GPU builds differ by mean KL 0.058; Strata vs llama.cpp 0.022 (paper, section 6 finding 3).
- CPU-vs-GPU expert rounding alone: KL 0.0228, top-1 95.4% (`docs/AMD_HIP.md:764-766`).
- hipBLASLt table vs plain hipBLAS: first-token KL 0.0157, top-1 same 24 of 24 (`docs/AMD_HIP.md:685-686`).

Gaps:

- A pure-float reference forward pass of the architecture is referenced in comments (`ref/qsa.py`, `ref/model.py`,
  `ref/gdn.py`, `ref/ngram.py`: `engine/include/strata/kernels/qsa.hpp:3-4`,
  `engine/include/strata/kernels/ple.hpp:15`) but these files are **not found** at `origin/main`
  (`terminal/ref/` holds only `load.py` and a trellis-quant reference). The comments also record that the reference
  was wrong in at least two places (`engine/include/strata/kernels/ple.hpp:15-20`,
  `engine/include/strata/kernels/ngram.hpp:96-100`). Our float reference should be llama.cpp itself.
- Strict token-level greedy parity against llama.cpp for Qwen4-35B-A3B was NOT run (PR text, "Not run").
- A pre-existing parity failure exists in int8 prompt attention on Intel (error 3.5e-4 vs a 2e-6 baseline), on both
  geometries (PR text).
- `docs/BENCHMARK_PROTOCOL.md` (533 lines) was not read. **(shallow)**

---

## 11. What PR #7790 changed for Qwen4-35B-A3B

Upstream already contained the geometry mechanism and the `q4_lite` header (hidden 2048, 40 layers, 16:2 heads, 32 GDN
value heads, 256 experts top-8, ff 512, HC low rank 256: `engine/include/strata/core/geometries/q4_lite.hpp:1-22`),
selected with `-DSTRATA_GEOMETRY=q4_lite` or `-DSTRATA_GEOMETRY_FILE=<header>`
(`engine/include/strata/core/geometry.hpp:72-76`). The PR adds what the real file needs:

| Change | Detail | Citation |
| --- | --- | --- |
| In-file MTP block | `nextn_predict_layers` is subtracted from `block_count` (41 -> 40 trunk layers); `compress_ratios` has one entry per block including the MTP block, which is full attention | `PR:engine/include/strata/artifact/gguf_reader.hpp:911-924`, `:963` |
| Fused tensors accepted | `attn_qkv_gate` = [qkv | gate], `ssm_beta_alpha` = [beta | alpha], `hc_*_down_inject` = [down | inject]; auto-detected by the presence of `blk.0.attn_qkv_gate.weight` | `PR:engine/include/strata/core/family_layout.hpp:163-166`, `:185`, `:209`, `:212`, `:314` |
| Fused tensors served | `attn_qkv_gate` is uploaded as two contiguous row ranges of the merged GGUF tensor. This is exact because each output row is a whole number of quant blocks | `PR:engine/src/core/native_dense.cpp:198`, `:207`, `:508-521` |
| Pack tool | Splits merged weights into separate index rows; excludes the MTP block from the trunk expert table | `PR:terminal/tools/iq_pack.py:101`, `:121`, `:510` |
| MTP drafter pack (new tool) | `eh_proj [2N, N]` split into `fc_embedding` + `fc_hidden` (mathematically the same as Flash-Next's two input branches); drafter experts Q5_K -> float -> Q2_0; indexer not packed (dense attention) | `PR:terminal/tools/mtp_rt_q4.py:10`, `:18-19`, `:111-112` |
| MTP draft-head mixer | New `nextn.hc_head_norm/down/up`; `nextn.hnorm` is over the flat HC stream (8,192 wide) | `PR:engine/include/strata/core/family_layout.hpp:253` |
| Tokenizer | `qwen4` kind | `PR:terminal/tools/strata_tokenizer.py:159-160`, `:181` |
| Server | Template-aware effort map | `PR:terminal/serve/frontend.py:74`, `:246` |
| Kernel generalisation | Only one: the SYCL QSA decode merge grids hard-coded 24 query heads and asserted G == 12; now sized by `n_head` with G == 8 allowed | `PR:engine/sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp:739` |
| Profile tool | `--n-layer` (was hard-coded 48) | `PR:terminal/tools/make_profile.py:110` |

- "No CUDA kernel changes" (PR text). The CUDA attention kernel was already generic in G
  (`engine/src/kernels/cuda/qsa_decode_attn.cu:24`).
- Validation in the PR was on UD-Q4_K_XL, not on our UD-IQ4_XS file. One commenter confirmed that the UD-IQ4_XS
  header parses (`block_count 41`, `nextn_predict_layers 1`) (PR text).
- Listed limitations (PR text):
  - AMD GPU runtime not run; HIP is build + CPU test suite only (266 of 361 tests pass; all 95 failures are "no
    ROCm-capable device").
  - Drafter routed experts are Q2_0; higher precision needs drafter kernel work.
  - The packed Q8_0 decode copy is skipped for the fused `attn_qkv_gate` parts.
  - The Q8_0 hyper-connection read is not enabled for the fused HC names; they take the BF16 pack path.
  - Full greedy parity vs llama.cpp not verified.
- Additional gaps I found (derived, not listed in the PR):
  - The fast router is 512 x 10 only (section 4.1), so the q4 shape routes per token unless `STRATA_ROUTE_WIN=1`.
  - `rdna_gr.cu` hard-codes Flash-Next's HC shape and is in the gfx1100 default path (section 2.5).
  - The GDN megakernel needs Q8_0 projections, so it cannot take the Q5_K `attn_qkv_gate` (section 1.4).
  - EXPDEC does not cover IQ4_XS gate/up or Q4_K down (section 4.2).

---

## 12. What to copy, what to skip, what to read

### 12.1 Techniques worth copying, in priority order

1. **One pre-recorded command sequence per window size, no host work per layer.** Fixed buffer addresses, all
   per-step values as data in a device "step" buffer, one blocking wait per window (sections 1.1, 1.5).
2. **Minimise launches.** About 1,000 nodes per window at about 2.4 us each is the overhead to beat. Start from
   Strata's fusion list (section 1.4) and go further: with one model and one GPU, a persistent per-layer kernel with
   phase barriers (the megakernel pattern) is feasible for every layer type, not only Q8_0 GDN.
3. **Verify window with read-weights-once multi-column kernels**, columns as a compile-time parameter 1..8, per-column
   arithmetic identical to the single-token kernel so acceptance is exact (sections 3.4, 5.4).
4. **GDN commit-by-replay** instead of state snapshots per position: store qkv / h / gate / beta per window row, leave
   the state untouched during the window, replay the kept prefix in a batched commit (section 5.4).
5. **MTP with a small window.** `--spec 2` was best for normal text on this model (2.2x on the RTX 4090). Use a draft
   vocabulary subset for the draft head and dense attention in the drafter (sections 5.1–5.5).
6. **The RDNA3 mat-vec layout**: one wave per row, 8 weights per lane per super-block, in-register decode,
   `sudot4`, DPP reduction, no LDS; `v_perm_b32` for the IQ4 table (sections 2.3, 3.4).
7. **q8_1 activation contract** with llama.cpp-identical block semantics, so llama.cpp is a valid oracle (section 3.1).
8. **Grouped expert kernel with the hit list as data**, weight decode hoisted out of the per-entry loop, SwiGLU and
   the q8_1 quantisation in the gate/up epilogue (section 4.2).
9. **Read the file's own Q8_0 / Q6_K hyper-connection weights** instead of converting to BF16: halves that traffic and
   removes a known 6–9% perplexity gap (section 3.2).
10. **Lossless plane repacks at load** (Q8_0 `qs` + `d` planes, Q6_K planes) for aligned loads (section 3.3).
11. **n-gram table in RAM, mlocked**, host-side hash, rows prefetched during the previous step (section 8).
12. **int8 KV with per-64 fp16 scales**, FP32 indexer keys, rotation trick for 4-bit values (section 7.2).
13. **Verification ladder**: geometry asserts, bitwise kernel-vs-kernel checks, FP64 oracle with "3x the incumbent's
    error" rule, teacher-forced top-k log-prob comparison against llama.cpp with near-tie analysis (section 10).
14. **HIP hygiene**: raise host flags before a graph's first launch, avoid cross-stream dependencies, warm BLAS
    libraries at load, prime queues at start, check the -O0 CMake trap (sections 2.1, 2.6).

### 12.2 Complexity we can skip

- The entire expert tiering system: CPU expert pool and AVX kernels, pinned host arena, PCIe DMA share, doorbell
  handshake, adaptive cache, residency tables, slot lending to prefill, route-prior / tail-skip routing tricks.
- Multi-GPU: layer split, hand-off buffers, pipelined windows, peer and helper GPUs, the split engine.
- Batch slots and multi-conversation windows, conversation parking, session files (keep only simple prefix
  checkpoints).
- KV streaming from host RAM and `--kv-grow` (decide a fixed context budget instead).
- The pack / index / conversions pipeline: read the two GGUF shards directly; handle the three fused tensors as row
  ranges.
- Runtime geometry and format dispatch, per-architecture default tables, about 200 environment switches, Windows /
  WDDM guards, gfx906 wave64, RDNA2 paths, integrated-GPU KFD workarounds.
- hipBLASLt / rocBLAS tuning tables, if prefill uses our own WMMA kernels for the fixed shapes.
- DFlash2 (external drafter model), prompt-lookup drafting (optional later), vision.
- All other model families in the tree (`hy4flash*`, `ling32`, `inkling2`, `qwen35`, `image`) and the Metal / SYCL
  backends.

### 12.3 Files most worth reading per engine component

| Component | Files |
| --- | --- |
| Window recorder, the whole decode sequence | `engine/src/core/verify.cpp:1491-3170` (record), `:3448-3586` (commit), `:3799-4235` (run); `engine/include/strata/core/verify.hpp:1-21` |
| Graph capture rules | `engine/include/strata/core/graph.hpp` |
| Hyper-connection read | `engine/include/strata/kernels/fused_gr.hpp`, `engine/src/kernels/cuda/fused_gr.cu`, `engine/src/kernels/cuda/rdna_gr.cu` |
| GDN decode | `engine/src/kernels/cuda/gdn.cu`, `fused_gdn.cu`, `megakernel_gdn.cu`; `docs/GDN_CONTRACT.md` |
| Mat-vec on RDNA3 | `engine/src/kernels/cuda/rdna_mmvq.cu`, `engine/include/strata/hip_compat/intrinsics.hpp`, `engine/src/kernels/cuda/native_mmvq.cu:166-181` and `:1242-1275` |
| Unsloth formats on AMD | `engine/include/strata/kernels/hip_unsloth_dp4a.hpp`, `hip_unsloth_wmma.hpp`, `engine/src/kernels/hip/hip_unsloth_dp4a.cu`, `hip_unsloth_verify.cu` |
| Grouped experts | `engine/include/strata/kernels/iq_kernels.hpp:43-88`, `engine/src/kernels/cuda/iq_kernels.cu:2106-2160`, `:5900-6030`, `:6592-6610`; `docs/EXPERTDEC.md` |
| Router, shared expert, combine | `engine/src/kernels/cuda/native_router.cu`, `router_top10.cu`, `shared_expert.cu`, `native_moe.cu` |
| QSA attention and indexer | `engine/include/strata/kernels/qsa.hpp`, `engine/src/kernels/cuda/qsa_decode_attn.cu`, `native_qsa_indexer.cu`, `qsa_select.cu`, `kv_q8.cu`, `kv_q4.cu` |
| n-gram / PLE | `engine/include/strata/kernels/ngram.hpp`, `ple.hpp`, `engine/src/kernels/ngram.cpp`, `engine/src/kernels/cuda/ple.cu`, `native_ple_postops.cu`, `engine/src/ngram/ple_reader.cpp` |
| MTP | `engine/include/strata/core/mtp.hpp`, `engine/src/core/mtp.cpp:1186-1630` and `:1866-2030`, `PR:terminal/tools/mtp_rt_q4.py` |
| Output head | `engine/src/core/native_head.cpp`, `engine/src/kernels/cuda/vhead_bitplane.cu`, `sampler.cu` |
| Model layout for Qwen4 | `PR:engine/include/strata/core/family_layout.hpp:166-260`, `PR:engine/include/strata/artifact/gguf_reader.hpp:908-995`, `engine/include/strata/core/geometry_checks.hpp` |
| Prefill | `engine/include/strata/prefill/prefill.hpp`, `engine/src/prefill/wmma_gemm.cu`, `gdn_chunk.cu`, `gdn_wmma12.inc`, `moe_fused_iq.cu`, `engine/src/kernels/cuda/qsa_prompt_attn.cu` |
| AMD defaults and workarounds | `engine/include/strata/core/gfx11_extra.hpp`, `engine/cmake/hip_backend.cmake`, `docs/AMD_HIP.md`, `docs/AMD_HIP_PERFORMANCE.md` |
| Tokenizer and template | `terminal/tools/strata_tokenizer.py`, `terminal/serve/frontend.py`, `terminal/serve/chat_template.jinja` |
| Quality tooling | `terminal/tools/quant_quality.py`, `terminal/tools/par/kl_logits.py`, `docs/UNSLOTH_Q4.md:191-225` |

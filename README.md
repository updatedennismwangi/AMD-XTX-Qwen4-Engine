# AMD-Engine — Qwen4-35B-A3B at 300 tok/s on the RX 7900 XTX (Ora 3.5bpw)

![Engine console: 301.5 tok/s decode, 4,370 tok/s prefill, 524,288 context, 4.66 GiB VRAM free](docs/console-best.jpeg)

An inference engine for exactly one model on one GPU family:
**Qwen4-35B-A3B Ora 3.5bpw** (mixed IQ2/IQ3/Q4_K/Q5_K/Q6_K/Q8_0/BF16 GGUF, arch `qwen4exp`) on the
**Radeon RX 7900 XTX**; other RDNA3 cards are accepted but untested.
Rust host, hand-written Vulkan compute kernels (GLSL, RADV), an OpenAI-compatible server.

This fork of [Maggus407/AMD-XTX-Qwen4-Engine](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine)
(MIT) is the Ora 3.5bpw serving configuration: the same engine, retargeted to the Ora GGUF, with
Q4_0 K/V on the card, 524288 context by default, the PLE table pinned in host RAM, and the live
console. Upstream is the place for the general engine and its other branches.

**At a glance:** 301.5 tok/s decode and 4,370 tok/s prefill on a live 32K request; decode runs
260–310 tok/s through the short and mid contexts (~200 at 350K, ~150 at the full 524,288), while
prefill holds 4,100–4,800 tok/s across the whole range. 524,288 context with vision loaded uses
19.27 of 23.93 GiB of VRAM and leaves 4.66 GiB free. A 480,355-token needle prompt answered exactly.
Proof and caveats: [`bench/results/NEEDLE-20261210.md`](bench/results/NEEDLE-20261210.md); the
tables below carry the measured profile.

**Why Vulkan, not HIP:** the backend was a measurement, not a preference. In the spike
(`spike/RESULTS.md`) an empty dispatch costs 0.19 µs in a pre-recorded Vulkan command buffer against
2.44 µs on HIP, and 800 alternating decode-like launches run about 20 % faster; long kernels reach
the same roofline on both. The engine records a token's command buffer once and replays it.

This branch is specialized to that GGUF (default
`~/fast-models/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf`): the loader rejects any tensor type
outside its mix, and the reference UD-IQ4_XS-only paths (Q5_K token embedding, F16 PLE conv, IQ4_XS /
Q5_K expert kernels, Q5_K/Q6_K HC kernels, Q8_0 dense-rows) are removed. Vision stays (the Ora mmproj
is supported). The benchmark table below is the upstream reference run; on the Ora gguf this branch
measures 4.0–4.6K tok/s prefill at 32K tokens and up to ~267 tok/s on a 31K code-generation workload
(MTP depth 3 with the third draft gated at top-2 margin 2.5; code-dependent draft acceptance).

For reference, the upstream engine on the UD-IQ4_XS quant measures (131072 context, Q8_0 K/V cache,
MTP speculation depth 2, 5-seed medians):

| | llama.cpp (Vulkan, same machine) | This engine |
| --- | --- | --- |
| Decode | 136–147 tok/s | about 300 tok/s (305 / 297 / 300 on three prompts, warm) |
| Prefill | about 2,200 tok/s | 3,600–3,850 tok/s on prompts of 1.3K to 128K tokens; 4,100–4,350 on prompts up to 20K with `PF_MAX_TOK=2048` (`--prefill split`, the more exact form: 2,500–2,750) |
| Model load, warm / cold page cache | — | 1.5 s / 4.4 s |

That reference used 65536 or 131072 context. This Ora branch accepts 65536, 131072, 262144, 393216
and 524288; the default is **524288**, with every Q4_0 K/V cell on the card (`KV_HOT=auto` restores
the tiered host-history ring).

Speed with a full context (one prompt of that length, then 512 generated tokens; 2 seeds each):

| Prompt length | Server context | Decode | Prefill | Time to first token | llama.cpp decode |
| --- | --- | --- | --- | --- | --- |
| 64K (65,291 tokens) | 131072 | 322 tok/s | 2,654 tok/s | 25 s | 131 tok/s |
| 128K (127,998 tokens) | 131072 | 300 tok/s | 2,460 tok/s | 52 s | not measured |
| 128K (127,998 tokens) | 262144 | 279 tok/s | 2,483 tok/s | 52 s | not measured |
| 256K (249,978 tokens) | 262144 | 260 tok/s | 1,926 tok/s | 130 s | not measured |

The prefill and time-to-first-token columns of this table were measured with `--prefill split`. With
the default since 2026-12-09 (`--prefill f16`) a 20K prompt runs at 3,842 tok/s (5.1 s to the first
token), a 64K prompt at 3,805 tok/s (17 s) and a 128K prompt at 3,800 tok/s (34 s) on a 131072 server
(1,024-token chunks, cold, medians of 5 seeds).

Decode speed depends on the text, because it sets how many speculated tokens are accepted: that is
why the 64K prompt decodes faster than the short ones above. A 262144 server is as fast as a 131072
one while the conversation is short, and slower past about 120K tokens, where it starts reading old
K/V history from host memory.

The Ora serving decode is tuned for this model rather than the upstream UD-IQ4_XS numbers: `mvd_q5_k`
uses 16 rows per workgroup (64 left most CUs idle on the 12,288-row GDN projection) and the routed
window kernels share an expert between columns (`MVR_DEDUP=1`). Both are bit-identical shapes/forms and
together add about 10 % decode on the 31K code workload. The 300 tok/s rows in the old table are the
upstream UD-IQ4_XS model; Ora 3.5bpw has IQ2/IQ3 routed experts, which are more compute-bound, so its
number is not expected to match that table.

### Current Ora serving profile

This is the checked-in operating point after the 2026-12-10 decode tuning:

| Setting | Value |
| --- | --- |
| Context | `524288`, all-context Q4_0 K/V on the card |
| Speculation | MTP depth **3**, gates `0.5 / 1.0 / 2.5`; the third draft is verified only when its top-2 margin reaches 2.5 |
| Dense Q5_K GDN | `MVD_RPG=16` (was 64) |
| Routed windows | `MVR_DEDUP=1` (shared row walk across window columns) |
| Shortlist | 40,960 static tokens + 8,192-token ring |
| GPU policy | LACT `auto`: 8–13 W idle, boosts under load; 339 W cap, 1250 MHz memory cap, 2615 MHz core cap |

Measured through the server on the RX 7900 XTX, 512 generated tokens, temperature 1.0:

| Workload | Prefill | Decode |
| --- | ---: | ---: |
| 31K Rust code generation | 4.66K tok/s | **263.8–267.4 tok/s** |
| 635-token copy | — | **357.2 tok/s** |
| 128K developer guide | 4.58K tok/s | 227.2 tok/s |
| Same 128K prompt, MTP depth 2 | 4.58K tok/s | 228.5 tok/s (a wash) |

The 31K code workload makes 3.03 tokens per round at depth 3 versus 2.52 at depth 2; at 128K the
acceptance difference is inside run-to-run noise. The idle profile holds the model, vision tower and
524K K/V cache in 19.27 GiB of VRAM and leaves 4.66 GiB free.

The first request after a prefix-cache resume reports live prefill over the **newly decoded tokens only**,
not the reused prefix. `timings.prompt_per_second` and the console therefore agree; `prompt_done` in the
WebSocket snapshot remains the absolute prompt position for the progress bar.

**Long-context retrieval** on this profile, checked 2026-12-10 with `tools/needle.py` (G1 / T4): 12 of
12 needles found at 32K / 64K / 128K / 250K tokens with the passphrase at 90 / 50 / 10 % of a
llama.cpp source haystack, and one request at **480,355 tokens** (92 % of the context) with the needle
at 90 % depth — every answer the passphrase alone. Prefill on the uncached part stayed at
4,123–4,534 tok/s over the whole range, decode at 228–292 tok/s (greedy, thinking on). Table, depths
and caveats: [`bench/results/NEEDLE-20261210.md`](bench/results/NEEDLE-20261210.md).

## Status: read this first

- **It has only ever run on one machine.** Nothing here was tested on another 7900 XTX, another
  distribution or another Mesa version. Expect to fix paths and assumptions.
- **It was built for this card and this model file.** The device is picked by RADV's family tag:
  Navi31 (RX 7900 XTX / XT / GRE), Navi32 (RX 7800 XT / 7700 XT) or Navi33 (RX 7600 series), the
  one with the most VRAM if there are several. Only the 7900 XTX has ever run it; every memory
  budget and every measured number is for its 24 GB, and a card with less VRAM will most likely
  refuse to load the model at the documented context sizes. Other GPU generations, other
  quantisations and other models do not work and are out of scope.
- **It can reset your GPU.** One test (`spec_equals_plain`) reset the card several times when run
  next to a desktop session. A reset closes your compositor and everything in it. Save your work
  before the first runs.
- The raw benchmark logs are not in this repository; the measured numbers are quoted in `TODO.md`,
  and the 2026-12-10 needle run in full in `bench/results/NEEDLE-20261210.md`.

## What you need

| Item | Requirement |
| --- | --- |
| GPU | Radeon RX 7900 XTX (24 GB); other RDNA3 cards (Navi31/32/33) are accepted but untested. At the default 524288 context the engine holds about 19.3 GiB of VRAM (14.4 GiB weights, 0.86 GiB vision, 3.4 GiB Q4_0 K/V, 0.6 GiB scratch/state), leaving about 4.6 GiB for the desktop and compute |
| OS / driver | Debian 13 (trixie), kernel 6.12, Mesa RADV 26.1.6; upstream was developed on Arch Linux. Linux with a recent Mesa RADV should work, but only this one Debian machine has run it; the driver must offer `VK_KHR_cooperative_matrix` |
| Host RAM | 30 GiB is enough: the 10.7 GiB lookup table is pinned; the active sequence keeps its K/V on the card, with no host K/V copy. Parked conversations use up to 8 GiB of host cache, and checkpoints add up to 3.1 GiB at 524288. The weight file is uploaded to VRAM, not kept in host RAM |
| Build tools | Rust 1.99.1 through `rustup` (pinned in `rust-toolchain.toml`), `glslangValidator` (package `glslang`), the Vulkan loader. Node.js/npm only if you rebuild the console |
| Model | The 3.5bpw GGUF from [oracomputing/Qwen4-35B-A3B-Ora-GGUF](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF): `…-00001-of-00002.gguf` (15.5 GB of weights), `…-00002-of-00002.gguf` (11.5 GB, a single IQ4_NL tensor — the ~20B-parameter n-gram/PLE table), and `mmproj-BF16.gguf` for vision, all in one directory |

## Build and run

```sh
git clone https://github.com/updatedennismwangi/AMD-XTX-Qwen4-Engine.git
cd AMD-XTX-Qwen4-Engine
cargo build --release -p server -p cli

# Path of the first shard. Default: ~/fast-models/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf
export AMD_ENGINE_MODEL=/path/to/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf

# No GPU needed: prints the model configuration if the files are readable.
target/release/amd-engine info

# The server preloads the model, vision tower, K/V cache and PLE table at startup.
target/release/amd-engine-server --host 0.0.0.0 --port 8080 --ctx 524288

# With vision (about 850 MiB more VRAM; text-only starts do not need it):
target/release/amd-engine-server --host 0.0.0.0 --port 8080 --ctx 524288 \
    --mmproj /path/to/mmproj-BF16.gguf
```

The management console is at `http://<host>:8080/admin`. It is a Vue 3 + TypeScript page served by
the Rust process on the same port; live state arrives over `/admin/ws` at 2 Hz. To rebuild it:

```sh
cd ui
npm install
npm run build
```

For frontend development, `npm run dev` proxies `/admin/api`, `/admin/ws`, `/v1` and `/metrics` to
`127.0.0.1:8080`. The built `ui/dist` is served by the Rust process; there is no second production
server.

See [`ui/README.md`](ui/README.md) for the console architecture, WebSocket schema, and a guide to
adding metrics, actions and pages.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "amd-engine",
  "messages": [{"role": "user", "content": "Write a haiku about VRAM."}],
  "max_tokens": 200
}'
```

Endpoints: `/v1/chat/completions` (streaming and tool calls), `/v1/models`, `/tokenize`,
`/apply-template`, `/metrics`, and the `/admin` console plus `/admin/ws` / `/admin/api/*`. One
request at a time. There is no authentication. The default binds `0.0.0.0:8080`; use `--host
127.0.0.1` for a local-only server, or restrict the admin paths at the firewall.

### Run as a systemd service

The fork runs the server as `amd-engine.service` from
[`deploy/amd-engine.service`](deploy/amd-engine.service). The checked-in unit is an example: it runs
as `youruser` and expects the checkout under `/home/youruser` — replace both. It preloads the model
at start, keeps it warm, restarts on failure, and pins the PLE table with `LimitMEMLOCK=infinity`.

```sh
sudo install -m 0644 deploy/amd-engine.service /etc/systemd/system/amd-engine.service
sudo systemctl daemon-reload
sudo systemctl enable --now amd-engine.service

systemctl status amd-engine.service
sudo systemctl restart amd-engine.service   # after rebuilding the binary
sudo systemctl stop amd-engine.service
sudo systemctl start amd-engine.service
journalctl -u amd-engine.service -f
```

`systemctl is-active` is true while the process is loading. The server reports `{"loaded":true}`
only after the model, K/V cache, vision tower and PLE table are ready, which takes about 15–60 s on
the development machine:

```sh
curl http://127.0.0.1:8080/health
```

The unit is enabled for boot. It does not rebuild the binary; run
`cargo build --release -p server` and then restart the service after code changes.

Useful server flags (all in the header of `crates/server/src/main.rs`):

| Flag | Meaning |
| --- | --- |
| `--ctx 65536 \| 131072 \| 262144 \| 393216 \| 524288` | context size, default **524288** (393216 and 524288 validated) |
| `--spec 0…3` | speculation depth with the model's own MTP block (default 3; the third draft is verified only at margin 2.5) |
| `--idle-unload SECONDS` | free the card after this long without a request |
| `--mmproj FILE` | image input: `image_url` parts (data: URIs, base64) through the vision tower of FILE, 1024 tokens per image (`--image-min-tokens`, `--image-max-tokens`); its weights go on the card as far as more than `--vision-reserve` MiB (256) of VRAM stay free, the rest is streamed from host memory |

`KV_HOT=auto` restores the tiered K/V ring (full history in host RAM); `KV_HOT=N` caps the ring at
N cells. Without `KV_HOT`, the default keeps every K/V cell on the card.

### Before the first run

1. **Free the card.** Stop every other program that holds VRAM (other model servers, games). Check
   with `cat /sys/class/drm/card*/device/mem_info_vram_used`.
2. **Pin the GPU clocks** for full speed (as root; it returns to `auto` after a reboot). Find the
   7900 XTX's `cardN` first: on the development machine it is `card1`, and the scripts in `tools/`
   assume that.
   ```sh
   echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level
   ```
3. **Check the upload**, once. This loads all weights and compares a hash of every tensor on the
   card with the file:
   ```sh
   cargo test --release -p engine --test load -- --ignored --nocapture
   ```
4. **Required:** before serving, the server reads the 10.7 GiB lookup table into RAM and `mlock`s it,
   so no request faults a PLE row in from disk. The process needs an unlimited memlock limit:
   ```sh
   # systemd: LimitMEMLOCK=infinity
   # or, as root, for the shell that starts the server:
   sudo prlimit --memlock=unlimited --pid $$
   ```
   The default limit (8 MiB here) is not enough; startup fails with "cannot pin the n-gram table in
   RAM". The server deliberately does not serve with an unpinned table. A cold start reads the
   10.7 GiB table once (about 12 s on the development SSD), then pins it (about 2 s); startup waits
   for both.

### Qwen Code

`tools/qwen-code/settings.json` is a provider entry for the `qwen` CLI. Its `baseUrl` points at
port 8080 (a llama-swap router on the development machine); change it to the port you started the
server on.

## Where things are

| Path | What |
| --- | --- |
| `crates/gpu` | Vulkan layer: memory, pipelines, pre-recorded command buffers |
| `kernels/` | the GLSL compute kernels |
| `crates/engine` | decode, prefill, attention, MoE, speculation, K/V cache |
| `crates/server` | the OpenAI-compatible server |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | file format, configuration, tokenizer, chat template, block formats |
| `crates/reference` | CPU reference the kernels are checked against |
| `TODO.md`, `TODO-history.md` | the plan, every measurement, and what was tried and dropped |
| `research/` | specifications, prior art and audits |

## Let an AI agent set it up

Paste this into a coding agent (Claude Code, Qwen Code, …) started in an empty directory on the
machine with the card:

```text
Set up the AMD-Engine inference engine from
https://github.com/updatedennismwangi/AMD-XTX-Qwen4-Engine on this machine and get one chat completion out
of it. Work step by step and stop at the first step that fails; explain what failed instead of
working around it.

Rules:
- This engine only supports RDNA3 Radeon cards (RX 7000 series) with Mesa RADV on Linux, and was
  only ever tested on the RX 7900 XTX. If this machine has no such card, stop and say so; if it has
  one with less than 24 GB, tell me before loading the model.
- Never run sudo yourself. When a step needs root, show me the exact command and wait.
- Do not start any GPU workload while another program holds more than about 2.4 GiB of VRAM. Check
  /sys/class/drm/card*/device/mem_info_vram_used first and tell me what to close.
- The first GPU runs can reset the card and close my desktop session. Tell me to save my work
  before the first one, and wait for my go-ahead.
- Do not change power limits, clocks or voltages of the card, apart from the performance level in
  step 6. Do not modify system packages without asking.
- After any amdgpu reset or ring timeout in `journalctl -k`, stop. Do not repeat the run.

Steps:
1. Read README.md of the repository. Check the hardware and software: GPU model and its cardN
   under /sys/class/drm, kernel, Mesa version, that `vulkaninfo` lists VK_KHR_cooperative_matrix
   for the RADV device, free RAM, `glslangValidator`, `rustup`. Report what is missing and how to
   install it on this distribution.
2. Clone the repository and build: `cargo build --release -p server -p cli`.
3. Find the two model shards (Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf and
   -00002-of-00002.gguf) and mmproj-BF16.gguf. If they are not on disk, ask me where to get them
   or where I put them; do not download 32 GB without asking. Set AMD_ENGINE_MODEL to the first shard.
4. Run `target/release/amd-engine info` (no GPU) and show me the output.
5. The scripts in tools/ assume the card is card1. If it is a different cardN here, tell me, and
   use the right path in every command you run.
6. Ask me to pin the clocks:
   echo high | sudo tee /sys/class/drm/<cardN>/device/power_dpm_force_performance_level
7. After my go-ahead, check the upload:
   `cargo test --release -p engine --test load -- --ignored --nocapture`
   It must end with "mismatches []".
8. Start `target/release/amd-engine-server --host 0.0.0.0 --port 8080 --ctx 524288` in the background, wait for
   it to listen, send one chat completion with curl, and show me the answer and the `timings`
   block (tokens per second). Check `journalctl -k` for amdgpu messages afterwards.
9. Summarise: versions found, load time, decode speed, anything that differed from the README.
```

## Licence

MIT — see [`LICENSE`](LICENSE) (© 2026 Maggus407; fork changes © 2026 updatedennismwangi). The
design draws on llama.cpp and Strata (both MIT) and hipfire (Apache-2.0).

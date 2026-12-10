# AMD-Engine

Own inference engine for exactly one model (Qwen4-35B-A3B, Ora 3.5bpw GGUF, arch `qwen4exp`) on exactly
one GPU (Radeon RX 7900 XTX, gfx1100) on the development machine (Debian 13, Mesa RADV 26.1.6). Rust
host, hand-written GPU kernels.

- `TODO.md` is the plan. "Next task" means the first unchecked box. Tick boxes and note measured numbers there.
- `TODO-history.md` is the frozen plan up to 2026-12-07: how every subsystem was built, each measured number, what was tried and dropped. `TODO.md` cites its box numbers as "old N.N"; read that box before touching the subsystem.
- `research/00-context-and-targets.md` holds the baseline, targets, local setup and constraints. Read it at the start of a session.
- `research/01`–`04` are specs and prior art derived from reading code and web pages; nothing in them was executed. Confirm against the parity tests before relying on a formula.

## Hard rules

- No GPU workload while a model is loaded in VRAM or while the user is working at the machine. Check VRAM first; `llm down` frees the card, `llm up` restores it.
- Do not modify `~/llama.cpp`, the working tree of `~/strata-Qwen/repo`, or the running `qwen4-35b` llama-swap route. Read Strata upstream with `git -C ~/strata-Qwen/repo show origin/main:<path>`. `~/llama.cpp-qwen4` is the reference build; adding build targets there is fine.
- hipEngine is AGPL-3.0: ideas only, never code. llama.cpp and Strata (MIT) and hipfire (Apache-2.0) may be reused with attribution.
- A kernel is not "faster" until it matches the CPU reference and, for any number-format change, passes the KL gate.
- `sudo` needs the user's password: ask the user to run such commands with `! sudo …`.
- Keep everything under `/home`. This fork serves 524288 by default (65536 … 524288 accepted); tests, gates and benchmarks stay at 131072 (65536 for the F16 parity configuration) unless a box says otherwise.

## Publishing

This fork publishes the `qwen4-ora` branch to its own public repository. Keep machine-specific detail
(desktop programs, monitors, host and user names) out of tracked files, sanitize local paths before pushing,
and keep raw logs under `bench/results/` unpublished.

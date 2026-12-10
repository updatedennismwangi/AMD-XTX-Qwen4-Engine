# Engine Console

The management console is a Vue 3 + TypeScript page served by the Rust engine server on the same
origin as the model API. It shows live prefill/decode rates, VRAM, GPU telemetry, parked
conversations and a button to free the parked cache.

There is no Node process in production. Vite is a build-time and development tool; the Rust process
serves the built `ui/dist` directory and the WebSocket itself.

## Quick start

Build the console:

```sh
cd ui
npm install
npm run build
```

Run the engine with the console enabled:

```sh
cd ..
./target/release/amd-engine-server --host 0.0.0.0 --port 8080 --ctx 524288 \
  --mmproj ~/fast-models/mmproj-BF16.gguf --image-min-tokens 1024 --image-max-tokens 2304
```

Open:

```text
http://<host>:8080/admin/
```

The server preloads the model, vision tower, K/V cache, prefill scratch and pinned PLE table at
startup. The console can be opened while that preload is running; the VRAM card says "preloading at
startup" until the engine state becomes loaded.

### Development

Run the engine on its normal port 8080, then:

```sh
cd ui
npm run dev
```

Open the Vite URL. `vite.config.ts` proxies these paths to `127.0.0.1:8080`:

- `/admin/api` (HTTP state and actions)
- `/admin/ws` (WebSocket snapshots)
- `/v1` (model API)
- `/metrics` (Prometheus)

If the engine port changes, update the `target` in `ui/vite.config.ts`.

## Architecture

```text
Browser
  Vue app at /admin/
  WebSocket /admin/ws  (snapshot every 500 ms per client)
  HTTP /admin/api/state
  HTTP POST /admin/api/free
        |
        v
Rust axum server on 0.0.0.0:8080
  static handler: reads ui/dist
  Admin: mutex-protected engine/parked/gpu JSON + live atomics
        ^                         ^
        |                         |
  engine thread              GPU monitor task
  model preload, generate,   reads AMD sysfs every 1 s
  parked cache, free flag    (VRAM, power, temps, clocks, fan, RAM)
```

### Why there is no CORS setup

The console and the model API are served from the same Rust listener. In production the page uses
relative URLs. Vite's development server proxies the same paths to port 8080, so the application code
does not need a configurable API base URL.

### Performance boundaries

The live view is designed not to synchronize or poll the GPU:

- `Decoder` has a host progress callback called at prefill step/chunk boundaries. It does not submit
  work or wait for the GPU.
- Decode updates a few atomics from the existing per-token stream callback.
- The GPU monitor reads sysfs once a second. It does not open the Vulkan device.
- Each WebSocket client serializes the current snapshot at 2 Hz. There is no snapshot work when no
  client is connected, apart from the 1 s sysfs scan.
- Prefill progress updates per prompt chunk (normally 2,048 tokens), not per token.
- The free action is an atomic request; the engine thread handles it between requests or at its
  500 ms idle timeout. It never interrupts a running GPU command buffer.

## Files

| Path | Purpose |
| --- | --- |
| `ui/src/App.vue` | The whole dashboard: WebSocket client, types, cards, sparkline, free action |
| `ui/src/style.css` | Layout and visual design |
| `ui/src/main.ts` | Vue entry point |
| `ui/vite.config.ts` | Base URL `/admin/` and development proxy to 8080 |
| `ui/dist/` | Built static files served by Rust; committed so the server works without Node |
| `crates/server/src/admin.rs` | Admin state, GPU sysfs monitor, WebSocket, REST routes, static file handler |
| `crates/server/src/engine_worker.rs` | Publishes engine/live/parked state and handles the free request |
| `crates/server/src/api.rs` | Adds the admin router and the `App.admin` handle |
| `crates/server/src/main.rs` | Creates the shared `Admin`, starts the monitor, passes it to the worker |

## WebSocket protocol

Endpoint:

```text
ws://<host>:8080/admin/ws
```

The server sends one JSON text frame every 500 ms while the client is connected. The client should
ignore unknown fields.

Example shape:

```json
{
  "time_ms": 1796917561985,
  "engine": {
    "loaded": true,
    "context": 524288,
    "load_s": 22.12,
    "spec_depth": 3,
    "vision": true,
    "kv_mode": "all",
    "vram": {
      "weights_mib": 14759.2,
      "vision_other_mib": 860.0,
      "gpu_kv_mib": 3520.0,
      "scratch_mib": 597.9,
      "held_mib": 19737.2,
      "free_mib": 4772.6,
      "budget_mib": 24512.8,
      "host_kv_mib": 0.0
    }
  },
  "live": {
    "active": true,
    "phase": "decode",
    "prompt_done": 2048,
    "prompt_total": 33081,
    "generated": 12,
    "prefill_tps": 4482.0,
    "decode_tps": 211.3,
    "last_prefill_tps": 4482.0,
    "last_decode_tps": 211.3
  },
  "parked": [
    {
      "id": 1,
      "tokens": 33112,
      "used": 1,
      "spec": true,
      "kv_mib": 1359.1,
      "host_mib": 0.0,
      "checkpoints": 18
    }
  ],
  "gpu": {
    "available": true,
    "card": "0x744c",
    "performance_level": "high",
    "vram_used": 49250304,
    "vram_total": 25753026560,
    "power_w": 74.0,
    "power_cap_w": 339.0,
    "temp_edge_c": 45.0,
    "temp_junction_c": 55.0,
    "fan_rpm": 0,
    "sclk_mhz": 0,
    "sclk_state": "S: 0Mhz *",
    "mclk_mhz": 1249,
    "mclk_state": "3: 1249Mhz *",
    "system_mem_total_kb": 31767944,
    "system_mem_available_kb": 28884644
  },
  "free_pending": false
}
```

Field notes:

- `engine.loaded`: the model and all fixed engine buffers are allocated.
- `engine.kv_mode`: `all` for all-context K/V on the card, `tiered` for `KV_HOT=auto` or an explicit
  ring.
- `live.phase`: `idle`, `prefill` or `decode`.
- `live.prompt_done` / `prompt_total`: absolute prompt positions for the progress bar. On a prefix
  reuse `prompt_done` starts at the reused point.
- `live.prefill_tps`: rate over **newly decoded** prompt tokens only. The engine sets its baseline at
  the first progress callback after prefix reuse, so cached tokens never inflate the rate. A prompt
  that fits in one chunk is settled from `finish()` with the same clock. This matches the API's
  `timings.prompt_per_second`, whose `prompt_n` excludes `cache_n`.
- `live.generated`: generated tokens counted through `on_tokens`; with MTP this can increase in
  groups.
- `live.last_*`: retained after the request so the page shows the last speed while idle.
- `parked[].kv_mib`: K/V cells plus checkpoint buffers held by a parked sequence.
- `gpu.vram_*`: raw bytes from sysfs, whole-card usage including the desktop.
- `gpu.*_mhz`: the DPM state marked current in `pp_dpm_sclk` / `pp_dpm_mclk`. `0 MHz` at idle is
  normal for this card.

There is also a polling endpoint:

```sh
curl http://127.0.0.1:8080/admin/api/state
```

It returns the same snapshot.

## Actions

### Free parked cache

```sh
curl -X POST http://127.0.0.1:8080/admin/api/free
```

The endpoint sets an atomic flag. The engine thread clears every parked sequence at the top of its
serve loop, or on its 500 ms idle timeout. The live sequence and model stay loaded. The UI shows
`free_pending` until the worker has handled it.

The UI disables the button when there are no parked conversations.

## Editing the UI

### Layout and styling

Everything is in `ui/src/App.vue` and `ui/src/style.css`. There is no router or component library.

After a source edit:

```sh
cd ui
npm run build
```

The Rust static handler reads `ui/dist` on each request, so the browser gets the new hashed assets
without restarting the engine. If the page keeps an old `index.html`, hard-refresh the browser.

### Data types

TypeScript interfaces at the top of `App.vue` mirror the Rust JSON:

- `Engine`
- `Live`
- `Parked`
- `Gpu`

When adding a field in Rust, add it to the matching interface and display it. Vite's build uses
esbuild and does not run `vue-tsc`, so keep the interfaces in sync manually, or add a type-check
script if the UI grows.

### Fan source and idle power

The GPU fan comes from the AMD device's own hwmon:

```text
/sys/class/drm/card1/device/hwmon/hwmon1/fan1_input   RPM
/sys/class/drm/card1/device/hwmon/hwmon1/pwm1         0..255 duty
```

It is not a motherboard/CPU fan. On this machine the ASUS hwmon exposes no fan input, and coretemp
has none either, so there is no CPU fan reading to show. If a board exposes `fan*_input` under
`/sys/class/hwmon`, it can be added to `read_gpu()` as a separate labeled value.

The GPU fan can legitimately show `0 RPM` at idle: LACT has zero-RPM enabled and the curve starts the
fans later. When it spins up, the same field reports the tachometer value (for example 34% PWM,
~1,560 RPM) and LACT's own CLI reports the same number.

80 W at idle is normal for this configuration when LACT's performance level is `high`: the core may
be at 0 MHz, but memory is at 1249 MHz, FCLK at 2301 MHz, SOC at 1500 MHz, the model holds ~19 GiB of
VRAM, and the desktop is still driving the display. Set LACT to `auto` to lower idle power, or keep
`high` and accept the idle draw.

### Adding a GPU metric

Edit `read_gpu()` in `crates/server/src/admin.rs`. It already reads:

- `mem_info_vram_used` / `mem_info_vram_total`
- `power1_average`, `power1_cap`
- `temp1_input`, `temp2_input`
- `fan1_input`
- `freq1_input`, `freq2_input`
- the marked state in `pp_dpm_sclk` / `pp_dpm_mclk`
- `/proc/meminfo`

Add a field to the returned `json!` object, add the matching field to the `Gpu` interface in
`App.vue`, then place it in a metric card. Rebuild the Rust server for backend changes; rebuild the
UI for frontend changes.

### Adding an engine metric

There are three places:

1. The engine thread knows the value (for example in `engine_worker.rs`).
2. Store it in `AdminState` or a `Live` atomic in `admin.rs`.
3. Include it in `Admin::snapshot()`.

For per-token values, use atomics, not the mutex, so the hot path does not allocate or block.

### Adding an action

The current free action is a boolean request because it only needs to clear parked cache. For a more
complex action (free one conversation, unload the model, change a setting), add a command channel
from the API to the engine thread. The engine thread owns the `Session` and `Decoder`; do not try to
mutate them from the HTTP task.

Recommended pattern:

```text
POST /admin/api/action
  -> validate request
  -> send a command (std or tokio channel) to the engine thread
  -> response: accepted or result
```

The engine thread should handle the command between generation jobs, or in its idle timeout loop.

### Adding a page or chart

For a single extra panel, extend `App.vue` and `style.css`. For multiple routes, add `vue-router` and
change `vite.config.ts`/the Rust static fallback accordingly. The Rust handler already falls back to
`index.html` for non-file paths, which supports client-side routing.

For a chart, prefer a small SVG like the existing sparkline. A charting dependency adds bundle size
but is fine if the console becomes a full dashboard.

## Static serving

`crates/server/src/admin.rs::page` serves files from:

```text
$AMD_ENGINE_UI   (if set)
ui/dist          (default, relative to the server's working directory)
```

Requests under `/admin` are mapped to that directory. Missing paths fall back to `index.html` for SPA
routing. If the directory is missing, the server returns a message telling you to run `npm run
build`.

If you run the server from another working directory, set `AMD_ENGINE_UI` to the absolute path of
`ui/dist`.

Vite uses `base: '/admin/'`, so built asset URLs are absolute under `/admin/assets/`. Keep that base
unless you also change the Rust routes.

## Testing a change

Backend state:

```sh
curl -s http://127.0.0.1:8080/admin/api/state | python3 -m json.tool
```

WebSocket:

```sh
node - <<'JS'
const ws = new WebSocket('ws://127.0.0.1:8080/admin/ws')
ws.onmessage = (e) => {
  const s = JSON.parse(e.data)
  console.log(s.engine.loaded, s.live.phase, s.live.prefill_tps, s.gpu.power_w)
  ws.close()
}
JS
```

Render a screenshot without a visible browser:

```sh
google-chrome --headless=new --no-sandbox --disable-gpu \
  --window-size=1440,1100 --virtual-time-budget=3000 \
  --screenshot=/tmp/admin.png http://127.0.0.1:8080/admin/
```

Build checks:

```sh
cargo build --release -p server
cd ui && npm run build
```

`ui/dist` is committed so the Rust server works without Node. After UI edits, rebuild and commit the
new `dist` files. `ui/node_modules` is ignored.

## Security and operations

The admin endpoints have **no authentication**. Binding to `0.0.0.0` exposes the free button and the
parked-cache view to the local network.

Choose one:

- bind the engine to `127.0.0.1` and use a reverse proxy with auth;
- firewall port 8080 to trusted hosts;
- add an auth token to the admin routes before exposing the server.

The model API itself is also unauthenticated.

### Diagnostic request log

`AMD_ENGINE_API_LOG=/path/to/file` is an opt-in, per-process diagnostic log. It appends one JSON line
per request (the full body) and one per completed or failed response (reasoning, content, tool calls,
error). It is meant for reproducing client failures and is **off by default**; leave it off when
handling real client conversations unless you need a short diagnostic capture. `AMD_ENGINE_API_LOG`
is read when the server starts.

The repository ships [`deploy/amd-engine.service`](../deploy/amd-engine.service); on the development
machine it is installed as `amd-engine.service`, enabled at boot and run as `update` with
`LimitMEMLOCK=infinity` for the pinned PLE table. Installation and the start/stop/restart commands
are in the root [`README.md`](../README.md#run-as-a-systemd-service).

The server preloads the model at startup, so allow memory for the model, K/V cache, vision tower,
scratch and the pinned PLE table. Do not run `home-ai.service` on port 8080 at the same time.

## Current engine assumptions

- Context default: 524288.
- K/V: all-context on the card by default. `KV_HOT=auto` selects the tiered ring; `KV_HOT=N` caps
  the ring at N cells.
- Checkpoints: one slot per 8K sequence tokens, clamped to 24..48; 48 at 524K, 24 at 200K.
- Parked cache budget: 8 GiB; up to three parked conversations plus the live one.
- Vision: loaded at startup when `--mmproj` is passed. The current image cap at 524K is 2304
  embeddings with the 2048-token prefill scratch; full 4096-image support needs a larger or separate
  vision scratch.
- The console is an observer plus the parked-cache free action; it does not change model settings or
  restart the engine.

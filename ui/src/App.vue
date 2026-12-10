<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'

interface Vram {
  weights_mib: number
  vision_other_mib: number
  gpu_kv_mib: number
  scratch_mib: number
  held_mib: number
  free_mib: number
  budget_mib: number
  host_kv_mib: number
}

interface Engine {
  loaded: boolean
  context?: number
  load_s?: number
  spec_depth?: number
  vision?: boolean
  kv_mode?: 'all' | 'tiered'
  vram?: Vram
}

interface Live {
  active: boolean
  phase: 'idle' | 'prefill' | 'decode'
  prompt_done: number
  prompt_total: number
  generated: number
  prefill_tps: number
  decode_tps: number
  last_prefill_tps: number
  last_decode_tps: number
}

interface Parked {
  id: number
  tokens: number
  used: number
  spec: boolean
  kv_mib: number
  host_mib: number
  checkpoints: number
}

interface Gpu {
  available?: boolean
  vram_used?: number | null
  vram_total?: number | null
  power_w?: number | null
  power_cap_w?: number | null
  temp_edge_c?: number | null
  temp_junction_c?: number | null
  fan_rpm?: number | null
  fan_pwm?: number | null
  fan_pwm_max?: number | null
  sclk_mhz?: number | null
  sclk_state?: string | null
  mclk_mhz?: number | null
  mclk_state?: string | null
  system_mem_total_kb?: number | null
  system_mem_available_kb?: number | null
  performance_level?: string | null
}

interface Snapshot {
  time_ms: number
  engine: Engine
  live: Live
  parked: Parked[]
  gpu: Gpu
  free_pending: boolean
}

const snap = ref<Snapshot | null>(null)
const connected = ref(false)
const error = ref('')
const lastSeen = ref(0)
const rateHistory = ref<number[]>([])
const freePending = ref(false)
let ws: WebSocket | null = null
let retry: ReturnType<typeof setTimeout> | null = null
let closed = false

function apply(s: Snapshot) {
  snap.value = s
  lastSeen.value = Date.now()
  freePending.value = s.free_pending
  if (s.live.active) {
    const rate = s.live.phase === 'prefill' ? s.live.prefill_tps : s.live.decode_tps
    if (rate > 0) {
      rateHistory.value = [...rateHistory.value.slice(-79), rate]
    }
  }
}

function connect() {
  if (closed) return
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  ws = new WebSocket(`${proto}://${location.host}/admin/ws`)
  ws.onopen = () => {
    connected.value = true
    error.value = ''
  }
  ws.onmessage = (ev) => {
    try {
      apply(JSON.parse(String(ev.data)) as Snapshot)
    } catch {
      error.value = 'bad snapshot from server'
    }
  }
  ws.onerror = () => {
    connected.value = false
  }
  ws.onclose = () => {
    connected.value = false
    if (!closed) retry = setTimeout(connect, 1500)
  }
}

async function refresh() {
  try {
    const r = await fetch('/admin/api/state', { cache: 'no-store' })
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    apply((await r.json()) as Snapshot)
    error.value = ''
  } catch (e) {
    error.value = String(e)
  }
}

async function freeParked() {
  if (freePending.value) return
  freePending.value = true
  try {
    const r = await fetch('/admin/api/free', { method: 'POST' })
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
  } catch (e) {
    freePending.value = false
    error.value = String(e)
  }
}

onMounted(() => {
  refresh()
  connect()
  const poll = window.setInterval(() => {
    if (!connected.value) refresh()
  }, 2500)
  onUnmounted(() => window.clearInterval(poll))
})

onUnmounted(() => {
  closed = true
  if (retry) clearTimeout(retry)
  ws?.close()
})

const live = computed<Live | null>(() => snap.value?.live ?? null)
const engine = computed<Engine | null>(() => snap.value?.engine ?? null)
const gpu = computed<Gpu | null>(() => snap.value?.gpu ?? null)
const parked = computed<Parked[]>(() => snap.value?.parked ?? [])
const vram = computed<Vram | null>(() => engine.value?.vram ?? null)

const phase = computed(() => {
  if (!live.value?.active) return 'idle'
  return live.value.phase
})
const visionLabel = computed(() => {
  if (!engine.value?.vision) return 'off'
  return engine.value.loaded ? 'on card' : 'configured'
})
const phaseLabel = computed(() => {
  if (phase.value === 'prefill') return 'prefill'
  if (phase.value === 'decode') return 'decode'
  return 'idle'
})
const promptPct = computed(() => {
  const l = live.value
  if (!l || l.prompt_total <= 0) return 0
  return Math.max(0, Math.min(100, (l.prompt_done / l.prompt_total) * 100))
})
const currentRate = computed(() => {
  if (!live.value?.active) return live.value?.phase === 'decode' ? live.value.last_decode_tps : live.value?.last_prefill_tps ?? 0
  return live.value.phase === 'prefill' ? live.value.prefill_tps : live.value.decode_tps
})
const lastRate = computed(() => {
  if (!live.value) return 0
  return live.value.last_decode_tps > 0 ? live.value.last_decode_tps : live.value.last_prefill_tps
})
const parkedBytes = computed(() => parked.value.reduce((a, p) => a + p.kv_mib + p.host_mib, 0))
const vramPct = computed(() => {
  if (!vram.value) return 0
  return Math.max(0, Math.min(100, (vram.value.held_mib / (vram.value.held_mib + vram.value.free_mib)) * 100))
})
const gpuVramPct = computed(() => {
  const g = gpu.value
  if (!g?.vram_used || !g?.vram_total) return 0
  return Math.max(0, Math.min(100, (g.vram_used / g.vram_total) * 100))
})
const systemMemPct = computed(() => {
  const g = gpu.value
  if (!g?.system_mem_total_kb || !g?.system_mem_available_kb) return 0
  const used = g.system_mem_total_kb - g.system_mem_available_kb
  return Math.max(0, Math.min(100, (used / g.system_mem_total_kb) * 100))
})
const sparkPoints = computed(() => {
  const h = rateHistory.value
  if (h.length < 2) return ''
  const max = Math.max(...h, 1)
  return h.map((v, i) => `${(i / (h.length - 1)) * 100},${28 - (v / max) * 26}`).join(' ')
})
const memoryRows = computed(() => {
  const v = vram.value
  if (!v) return []
  return [
    { name: 'Model weights', mib: v.weights_mib, cls: 'weights' },
    { name: 'Vision weights', mib: v.vision_other_mib, cls: 'vision' },
    { name: 'GPU K/V', mib: v.gpu_kv_mib, cls: 'kv' },
    { name: 'Scratch / state', mib: v.scratch_mib, cls: 'scratch' },
  ]
})
const driverFreeMiB = computed(() => {
  const g = gpu.value
  if (!g?.vram_total || g?.vram_used == null) return null
  return (g.vram_total - g.vram_used) / (1024 * 1024)
})
const fanPwmPct = computed(() => {
  const g = gpu.value
  if (g?.fan_pwm == null || !g.fan_pwm_max) return null
  return (g.fan_pwm / g.fan_pwm_max) * 100
})
const highPowerPolicy = computed(() => gpu.value?.performance_level === 'high')
const memoryMax = computed(() => Math.max(1, ...memoryRows.value.map((r) => r.mib)))

function mib(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—'
  if (Math.abs(v) >= 1024) return `${(v / 1024).toFixed(2)} GiB`
  return `${Math.round(v)} MiB`
}
function bytes(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—'
  return mib(v / (1024 * 1024))
}
function watts(v?: number | null): string {
  return v == null ? '—' : `${v.toFixed(1)} W`
}
function temp(v?: number | null): string {
  return v == null ? '—' : `${v.toFixed(1)} °C`
}
function mhz(v?: number | null): string {
  return v == null ? '—' : `${v} MHz`
}
function rpm(v?: number | null): string {
  return v == null ? '—' : `${v} RPM`
}
function rate(v?: number | null): string {
  return v == null || !Number.isFinite(v) ? '—' : `${v.toFixed(1)} t/s`
}
function pct(v: number): string {
  return `${v.toFixed(1)}%`
}
</script>

<template>
  <main class="shell">
    <header class="top">
      <div>
        <div class="eyebrow">AMD · QWEN4 · Q4_0</div>
        <h1>Engine Console</h1>
      </div>
      <div class="top-right">
        <div class="status" :class="{ ok: connected, bad: !connected }">
          <span class="dot"></span>{{ connected ? 'live websocket' : 'reconnecting' }}
        </div>
        <div class="stamp" v-if="lastSeen">updated {{ new Date(lastSeen).toLocaleTimeString() }}</div>
      </div>
    </header>

    <p v-if="error" class="error">{{ error }}</p>

    <section class="hero-grid">
      <div class="card live-card" :class="phase">
        <div class="card-head">
          <span class="label">LIVE REQUEST</span>
          <span class="pill" :class="phase">{{ phaseLabel }}</span>
        </div>
        <div class="live-rate">
          <strong>{{ rate(currentRate) }}</strong>
          <span v-if="live?.active">
            {{ live.phase === 'prefill' ? 'prefill' : 'decode' }}
          </span>
          <span v-else>{{ lastRate > 0 ? 'last request' : 'no request yet' }}</span>
        </div>
        <div class="progress" v-if="live">
          <div class="bar"><i :style="{ width: promptPct + '%' }"></i></div>
          <div class="progress-meta">
            <span>{{ live.prompt_done.toLocaleString() }} / {{ live.prompt_total.toLocaleString() }} prompt</span>
            <span>{{ live.generated.toLocaleString() }} generated</span>
          </div>
        </div>
        <div class="rate-row">
          <span>prefill <b>{{ rate(live?.prefill_tps) }}</b></span>
          <span>decode <b>{{ rate(live?.decode_tps) }}</b></span>
          <span>last <b>{{ rate(lastRate) }}</b></span>
        </div>
        <svg class="spark" viewBox="0 0 100 28" preserveAspectRatio="none" aria-hidden="true">
          <polyline :points="sparkPoints" />
        </svg>
      </div>

      <div class="card vram-card">
        <div class="card-head">
          <span class="label">VRAM</span>
          <span class="subtle">{{ engine?.kv_mode === 'all' ? 'all K/V on card' : engine?.kv_mode === 'tiered' ? 'tiered K/V' : 'model idle' }}</span>
        </div>
        <div class="big-number" v-if="vram">
          {{ mib(vram.held_mib) }} <span class="of">used / {{ mib(vram.held_mib + vram.free_mib) }}</span>
        </div>
        <div class="idle-vram" v-else>
          <strong>No engine buffers yet</strong>
          <span>The model and vision are preloading at startup.</span>
        </div>
        <div class="bar tall"><i :style="{ width: vramPct + '%' }"></i></div>
        <div class="split-row">
          <span v-if="vram"><b>{{ mib(vram.free_mib) }}</b> free for compute</span>
          <span v-else><b>{{ mib(driverFreeMiB) }}</b> driver free</span>
          <span><b>{{ vram ? mib(vram.host_kv_mib) : '—' }}</b> host K/V</span>
        </div>
        <div class="split-row small" v-if="gpu?.vram_used">
          <span>driver sees <b>{{ bytes(gpu.vram_used) }}</b> / {{ bytes(gpu.vram_total) }}</span>
          <span>{{ pct(gpuVramPct) }}</span>
        </div>
        <div class="bar soft"><i :style="{ width: gpuVramPct + '%' }"></i></div>
      </div>

      <div class="card engine-card">
        <div class="card-head">
          <span class="label">ENGINE</span>
          <span class="status-small" :class="{ ok: engine?.loaded }">{{ engine?.loaded ? 'loaded' : 'idle' }}</span>
        </div>
        <dl>
          <div><dt>Context</dt><dd>{{ engine?.context?.toLocaleString() ?? '—' }}</dd></div>
          <div><dt>K/V</dt><dd>{{ engine?.kv_mode ?? '—' }}</dd></div>
          <div><dt>Spec depth</dt><dd>{{ engine?.spec_depth ?? '—' }}</dd></div>
          <div><dt>Vision</dt><dd>{{ visionLabel }}</dd></div>
          <div><dt>Load</dt><dd>{{ engine?.load_s ? engine.load_s.toFixed(1) + ' s' : '—' }}</dd></div>
          <div><dt>Parked</dt><dd>{{ parked.length }} / 3</dd></div>
        </dl>
      </div>
    </section>

    <section class="main-grid">
      <div class="card gpu-card">
        <div class="card-head">
          <span class="label">GPU</span>
          <span class="subtle">{{ gpu?.performance_level ?? '—' }}</span>
        </div>
        <div class="metric-grid">
          <div class="metric"><span>Power</span><strong>{{ watts(gpu?.power_w) }}</strong><small>cap {{ watts(gpu?.power_cap_w) }}</small></div>
          <div class="metric"><span>Core</span><strong>{{ mhz(gpu?.sclk_mhz) }}</strong><small>{{ gpu?.sclk_state ?? '—' }}</small></div>
          <div class="metric"><span>Memory</span><strong>{{ mhz(gpu?.mclk_mhz) }}</strong><small>{{ gpu?.mclk_state ?? '—' }}</small></div>
          <div class="metric"><span>Edge temp</span><strong>{{ temp(gpu?.temp_edge_c) }}</strong><small>junction {{ temp(gpu?.temp_junction_c) }}</small></div>
          <div class="metric"><span>GPU fan</span><strong>{{ rpm(gpu?.fan_rpm) }}</strong><small>{{ fanPwmPct == null ? (gpu?.available ? 'tach live' : 'unavailable') : pct(fanPwmPct) + ' PWM' }}</small></div>
          <div class="metric"><span>System RAM</span><strong>{{ pct(systemMemPct) }}</strong><small>{{ gpu?.system_mem_available_kb ? mib(gpu.system_mem_available_kb / 1024) + ' free' : '—' }}</small></div>
        </div>
        <div class="bar soft"><i :style="{ width: systemMemPct + '%' }"></i></div>
        <div class="gpu-note" v-if="highPowerPolicy">
          High-performance policy: memory and fabric stay clocked up at idle. Core 0 MHz does not mean the card is asleep.
        </div>
      </div>

      <div class="card mem-card">
        <div class="card-head">
          <span class="label">MEMORY MAP</span>
          <span class="subtle">{{ mib(vram?.budget_mib) }} budget</span>
        </div>
        <div v-if="!vram" class="empty">Model idle. No engine memory is allocated yet.</div>
        <div v-else class="mem-list">
          <div v-for="row in memoryRows" :key="row.name" class="mem-row">
            <div class="mem-label"><span>{{ row.name }}</span><b>{{ mib(row.mib) }}</b></div>
            <div class="bar soft"><i :class="row.cls" :style="{ width: (row.mib / memoryMax) * 100 + '%' }"></i></div>
          </div>
        </div>
        <div class="mem-foot">
          <span>host K/V + state</span><b>{{ mib(vram?.host_kv_mib) }}</b>
        </div>
      </div>

      <div class="card parked-card">
        <div class="card-head">
          <span class="label">PARKED CACHE</span>
          <div class="head-actions">
            <span class="subtle">{{ parked.length }} / 3 · {{ mib(parkedBytes) }}</span>
            <button class="free" :disabled="freePending || parked.length === 0" @click="freeParked">
              {{ freePending ? 'freeing…' : 'free all' }}
            </button>
          </div>
        </div>
        <div v-if="parked.length === 0" class="empty">
          No parked conversations. The active prompt owns the card; switching away will park its full K/V here.
        </div>
        <table v-else>
          <thead>
            <tr><th>slot</th><th>tokens</th><th>checkpoints</th><th>K/V</th><th>spec</th></tr>
          </thead>
          <tbody>
            <tr v-for="p in parked" :key="p.id">
              <td>#{{ p.id }}</td>
              <td>{{ p.tokens.toLocaleString() }}</td>
              <td>{{ p.checkpoints }}</td>
              <td>{{ mib(p.kv_mib) }}</td>
              <td>{{ p.spec ? 'MTP' : 'plain' }}</td>
            </tr>
          </tbody>
        </table>
        <div class="cache-note">
          K/V is either on the card for the live sequence or in host memory for parked sequences, never both.
        </div>
      </div>
    </section>

    <footer>
      <span>Q4_0 · all-context K/V · pinned PLE</span>
      <span>{{ connected ? 'streaming 2 Hz' : 'polling fallback' }}</span>
    </footer>
  </main>
</template>

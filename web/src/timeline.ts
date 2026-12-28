import type { AnalyzeResult, Hit } from "./types"

const INST_COLORS: Record<string, string> = {
  marimba: "#5c3330",
  snare: "#2c4a6e",
  bass: "#3d2e27",
  quads: "#6d5428",
  unknown: "#5b605b",
}

export function drawTimeline(canvas: HTMLCanvasElement, data: AnalyzeResult) {
  const dpr = window.devicePixelRatio || 1
  const cssW = canvas.clientWidth || 900
  const cssH = 220
  canvas.width = Math.floor(cssW * dpr)
  canvas.height = Math.floor(cssH * dpr)
  const ctx = canvas.getContext("2d")
  if (!ctx) return
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

  const pad = { l: 64, r: 12, t: 16, b: 28 }
  const w = cssW - pad.l - pad.r
  const h = cssH - pad.t - pad.b
  const duration = Math.max(data.duration || 1, 0.1)

  ctx.clearRect(0, 0, cssW, cssH)
  ctx.fillStyle = "#ffffff"
  ctx.fillRect(0, 0, cssW, cssH)

  const beatDur = 60 / (data.tempo || 120)
  ctx.strokeStyle = "rgba(23, 24, 22, 0.12)"
  ctx.lineWidth = 1
  for (let t = 0; t <= duration; t += beatDur) {
    const x = pad.l + (t / duration) * w
    ctx.beginPath()
    ctx.moveTo(x, pad.t)
    ctx.lineTo(x, pad.t + h)
    ctx.stroke()
  }

  const hits: Hit[] = data.quantized?.length ? data.quantized : data.events || []
  const present = new Set(hits.map((e) => e.instrument || "unknown"))
  const lanes = ["bass", "quads", "snare", "marimba", "unknown"].filter((name) =>
    present.has(name),
  )
  if (!lanes.length) lanes.push("marimba")
  const laneH = h / lanes.length

  hits.forEach((e) => {
    const t = e.snapped ?? e.raw_start ?? e.start ?? 0
    const inst = e.instrument || "unknown"
    let li = lanes.indexOf(inst)
    if (li < 0) li = 0
    const x = pad.l + (t / duration) * w
    const y = pad.t + li * laneH + laneH * 0.55
    ctx.fillStyle = INST_COLORS[inst] || INST_COLORS.unknown
    ctx.beginPath()
    ctx.arc(x, y, e.is_tuplet ? 4.5 : 3.4, 0, Math.PI * 2)
    ctx.fill()
  })

  ctx.fillStyle = "#5b605b"
  ctx.font = "500 12px Instrument Sans, sans-serif"
  lanes.forEach((name, i) => {
    ctx.fillText(name, 10, pad.t + i * laneH + laneH * 0.62)
  })

  const step = duration > 20 ? 5 : duration > 8 ? 2 : 1
  for (let t = 0; t <= duration; t += step) {
    const x = pad.l + (t / duration) * w
    ctx.fillText(`${t.toFixed(0)}s`, x, cssH - 8)
  }
}

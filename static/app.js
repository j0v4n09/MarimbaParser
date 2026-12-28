const form = document.getElementById("analyze-form");
const drop = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const dropLabel = document.getElementById("drop-label");
const statusEl = document.getElementById("status");
const submitBtn = document.getElementById("submit-btn");
const sampleBtn = document.getElementById("sample-btn");
const results = document.getElementById("results");
const uploadSection = document.getElementById("upload-section");
const againBtn = document.getElementById("again-btn");
const player = document.getElementById("player");

const INST_COLORS = {
  marimba: "#8c3a32",
  snare: "#2c4a6e",
  bass: "#3d2e27",
  quads: "#8a6232",
  unknown: "#5c534c",
};

const HINTS = {
  auto: "Both keeps pitched marimba notes and labels unpitched hits as snare, bass, or quads.",
  marimba: "Marimba mode writes the notes. Stick clicks with no pitch are left out.",
  drumline: "Drumline mode skips pitch and labels each hit as snare, bass, or quads.",
};

let objectUrl = null;

function syncModeUI() {
  const mode = form.querySelector('input[name="mode"]:checked')?.value || "marimba";
  document.body.classList.toggle("mode-drumline", mode === "drumline");
  const hint = document.getElementById("mode-hint");
  if (hint) hint.textContent = HINTS[mode] || HINTS.marimba;
}

form.querySelectorAll('input[name="mode"]').forEach((el) => {
  el.addEventListener("change", syncModeUI);
});
syncModeUI();

function setFile(file) {
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  fileInput.files = dt.files;
  dropLabel.textContent = file.name;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
}

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((ev) => {
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  });
});

["dragleave", "drop"].forEach((ev) => {
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
  });
});

drop.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

sampleBtn.addEventListener("click", async () => {
  statusEl.hidden = false;
  statusEl.classList.remove("error");
  statusEl.textContent = "Loading the sample take…";
  try {
    const res = await fetch("/api/sample");
    if (!res.ok) throw new Error("The sample take is not on this machine.");
    const blob = await res.blob();
    setFile(new File([blob], "Broccoli.m4a", { type: blob.type || "audio/mp4" }));
    statusEl.hidden = true;
  } catch (err) {
    statusEl.classList.add("error");
    statusEl.textContent = String(err.message || err);
  }
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files[0]) {
    statusEl.hidden = false;
    statusEl.classList.add("error");
    statusEl.textContent = "Choose a recording, or use the sample take.";
    return;
  }

  statusEl.hidden = false;
  statusEl.classList.remove("error");
  statusEl.textContent = "Reading the take. The first run loads the pitch model…";
  submitBtn.disabled = true;
  sampleBtn.disabled = true;

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: new FormData(form) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = data.detail;
      const msg = Array.isArray(detail)
        ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
        : (detail || "The take could not be read. Try a WAV or M4A file.");
      throw new Error(msg);
    }
    showResults(data);
  } catch (err) {
    statusEl.classList.add("error");
    statusEl.textContent = String(err.message || err);
  } finally {
    submitBtn.disabled = false;
    sampleBtn.disabled = false;
  }
});

againBtn.addEventListener("click", () => {
  results.hidden = true;
  uploadSection.hidden = false;
  statusEl.hidden = true;
  player.pause();
  window.scrollTo({ top: 0, behavior: "auto" });
});

function showResults(data) {
  window.__lastData = data;
  uploadSection.hidden = true;
  results.hidden = false;
  statusEl.hidden = true;

  document.getElementById("result-title").textContent = data.filename || "Transcription";

  const parts = [`${Math.round(data.tempo)} BPM`, `${data.hit_count} hits`];
  if (data.mode !== "drumline" && data.pitch_count) {
    parts.push(`${data.pitch_count} pitched notes`);
  }
  parts.push(data.mode === "drumline" ? "drumline" : data.mode === "auto" ? "marimba and drumline" : "marimba");
  document.getElementById("summary-line").textContent = parts.join(", ");

  if (objectUrl) {
    player.hidden = false;
    player.src = objectUrl;
  } else {
    player.hidden = true;
  }

  const mix = document.getElementById("inst-mix");
  mix.innerHTML = "";
  Object.entries(data.instruments || {})
    .sort((a, b) => b[1] - a[1])
    .forEach(([name, n]) => {
      const el = document.createElement("span");
      el.style.setProperty("--swatch", INST_COLORS[name] || INST_COLORS.unknown);
      el.textContent = `${name} ${n}`;
      mix.appendChild(el);
    });

  const scoreLinks = document.getElementById("score-links");
  const xmlLink = document.getElementById("dl-musicxml");
  const midiLink = document.getElementById("dl-midi");
  const score = data.score || {};
  if (score.musicxml) {
    scoreLinks.hidden = false;
    xmlLink.href = score.musicxml;
    midiLink.hidden = !score.midi;
    if (score.midi) midiLink.href = score.midi;
  } else {
    scoreLinks.hidden = true;
  }

  const sheetWrap = document.getElementById("sheet-wrap");
  const sheetPages = document.getElementById("sheet-pages");
  sheetPages.innerHTML = "";
  const pages = score.svg_pages || [];
  if (pages.length) {
    sheetWrap.hidden = false;
    pages.forEach((url, i) => {
      const img = document.createElement("img");
      img.src = url;
      img.alt = `Sheet music, page ${i + 1}`;
      img.loading = "lazy";
      img.width = 1800;
      img.height = 2400;
      sheetPages.appendChild(img);
    });
  } else {
    sheetWrap.hidden = true;
  }

  drawTimeline(data);
  fillTable(data.quantized || []);
  results.scrollIntoView({ behavior: "auto", block: "start" });
}

function fillTable(rows) {
  const tbody = document.querySelector("#hits-table tbody");
  tbody.innerHTML = "";
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.textContent = "No hits landed on the grid.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }
  rows.forEach((e) => {
    const tr = document.createElement("tr");
    if (e.is_tuplet) tr.classList.add("tuplet");
    const cells = [
      e.beat ?? "—",
      e.slot ?? "—",
      e.instrument ?? "—",
      e.note ?? "—",
      e.div_type ?? e.note_value ?? "—",
      e.is_tuplet ? "tuplet" : "straight",
      e.error_ms != null ? `${Number(e.error_ms).toFixed(1)} ms` : "—",
    ];
    cells.forEach((value) => {
      const td = document.createElement("td");
      td.textContent = String(value);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

function drawTimeline(data) {
  const canvas = document.getElementById("timeline");
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 900;
  const cssH = 220;
  canvas.width = Math.floor(cssW * dpr);
  canvas.height = Math.floor(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const pad = { l: 64, r: 12, t: 16, b: 28 };
  const w = cssW - pad.l - pad.r;
  const h = cssH - pad.t - pad.b;
  const duration = Math.max(data.duration || 1, 0.1);

  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, cssW, cssH);

  const beatDur = 60 / (data.tempo || 120);
  ctx.strokeStyle = "rgba(44, 33, 28, 0.12)";
  ctx.lineWidth = 1;
  for (let t = 0; t <= duration; t += beatDur) {
    const x = pad.l + (t / duration) * w;
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, pad.t + h);
    ctx.stroke();
  }

  const present = new Set((data.quantized || data.events || []).map((e) => e.instrument || "unknown"));
  const lanes = ["bass", "quads", "snare", "marimba", "unknown"].filter((name) => present.has(name));
  if (!lanes.length) lanes.push("marimba");
  const laneH = h / lanes.length;
  const hits = data.quantized?.length ? data.quantized : (data.events || []);

  hits.forEach((e) => {
    const t = e.snapped ?? e.raw_start ?? e.start ?? 0;
    const inst = e.instrument || "unknown";
    let li = lanes.indexOf(inst);
    if (li < 0) li = 0;
    const x = pad.l + (t / duration) * w;
    const y = pad.t + li * laneH + laneH * 0.55;
    ctx.fillStyle = INST_COLORS[inst] || INST_COLORS.unknown;
    ctx.beginPath();
    ctx.arc(x, y, e.is_tuplet ? 4.5 : 3.4, 0, Math.PI * 2);
    ctx.fill();
  });

  ctx.fillStyle = "#5c534c";
  ctx.font = "500 12px Familjen Grotesk, sans-serif";
  lanes.forEach((name, i) => {
    ctx.fillText(name, 10, pad.t + i * laneH + laneH * 0.62);
  });

  const step = duration > 20 ? 5 : duration > 8 ? 2 : 1;
  for (let t = 0; t <= duration; t += step) {
    const x = pad.l + (t / duration) * w;
    ctx.fillText(`${t.toFixed(0)}s`, x, cssH - 8);
  }
}

window.addEventListener("resize", () => {
  if (!results.hidden && window.__lastData) drawTimeline(window.__lastData);
});

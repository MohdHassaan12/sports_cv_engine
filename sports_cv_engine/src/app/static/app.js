"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const view = $("#view");
let pollTimer = null;
let liveTimer = null;
let sportsCache = null;

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

async function sports() {
  if (!sportsCache) sportsCache = (await api("/api/sports")).sports;
  return sportsCache;
}

async function fillSportSelects(root) {
  const list = await sports();
  root.querySelectorAll(".sport-select").forEach((sel) => {
    sel.innerHTML = list.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  });
}

function mount(tplId) {
  clearInterval(pollTimer);
  clearInterval(liveTimer);
  view.innerHTML = "";
  view.appendChild($(tplId).content.cloneNode(true));
}

function setNav(name) {
  document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === name));
}

function prettyKey(k) {
  return k.replace(/_/g, " ").replace(/\bkmh\b/, "km/h").replace(/\bpct\b/, "%").replace(/\bdeg\b/, "°");
}

function prettyVal(v) {
  if (v === null || v === undefined || v === "") return "--";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(1);
  if (Array.isArray(v)) return v.length > 6 ? `${v.length} items` : v.map(prettyVal).join(", ");
  if (typeof v === "object") return Object.entries(v).map(([a, b]) => `${prettyKey(a)}: ${prettyVal(b)}`).join(" · ");
  return String(v);
}

const HIDDEN_SUMMARY_KEYS = new Set([
  "input_video", "output_video", "telemetry_json", "events_csv", "frames_json", "camera_source",
  "speed_history", "placements", "placements_norm", "bounce_points_norm", "landing_points_norm",
]);

function renderKV(el, obj) {
  // Long nested values (e.g. full biomechanics reports) belong in the coaching report, not a stat tile.
  const rows = Object.entries(obj || {}).filter(([k, v]) =>
    !HIDDEN_SUMMARY_KEYS.has(k) && !(Array.isArray(v) && v.length > 6) && prettyVal(v).length <= 90);
  el.innerHTML = rows.map(([k, v]) => `<div><span>${esc(prettyKey(k))}</span><b>${esc(prettyVal(v))}</b></div>`).join("") || '<p class="muted">No data yet.</p>';
}

function fmtTime(s) {
  if (s === null || s === undefined) return "--";
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
}

// Minimal Markdown -> HTML for the coaching report (escaped first).
function md(text) {
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  for (const raw of lines) {
    const line = raw.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>");
    const h = line.match(/^(#{1,4})\s+(.*)/);
    const li = line.match(/^\s*[-*]\s+(.*)/) || line.match(/^\s*\d+\.\s+(.*)/);
    if (li) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${li[1]}</li>`; continue; }
    if (inList) { html += "</ul>"; inList = false; }
    if (h) html += `<h${Number(h[1].length) + 2}>${h[2]}</h${Number(h[1].length) + 2}>`;
    else if (line.trim()) html += `<p>${line}</p>`;
  }
  if (inList) html += "</ul>";
  return html;
}

// ---------------------------------------------------------------- upload
async function showUpload() {
  mount("#tpl-upload");
  setNav("upload");
  await fillSportSelects(view);
  const form = $("#upload-form");
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const data = new FormData(form);
    if (!data.get("player")) data.set("player", "default_player");
    const prog = $(".upload-progress", form);
    prog.classList.remove("hidden");
    $("button[type=submit]", form).disabled = true;
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/uploads");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = Math.round((ev.loaded / ev.total) * 100);
        $(".bar > div", prog).style.width = pct + "%";
        $("span", prog).textContent = `Uploading ${pct}%`;
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        const meta = JSON.parse(xhr.responseText);
        location.hash = `#/session/${meta.id}`;
      } else {
        let msg = xhr.statusText;
        try { msg = JSON.parse(xhr.responseText).detail; } catch (_) {}
        $("span", prog).textContent = `Upload failed: ${msg}`;
        $("button[type=submit]", form).disabled = false;
      }
    };
    xhr.onerror = () => { $("span", prog).textContent = "Upload failed: network error"; $("button[type=submit]", form).disabled = false; };
    xhr.send(data);
  });
}

// ---------------------------------------------------------------- live
async function showLive() {
  mount("#tpl-live");
  setNav("live");
  await fillSportSelects(view);

  $("#scan-cameras").addEventListener("click", async () => {
    const btn = $("#scan-cameras");
    btn.disabled = true; btn.textContent = "Scanning…";
    try {
      const { cameras } = await api("/api/cameras");
      const sel = $("#camera-select");
      sel.innerHTML = cameras.length
        ? cameras.map((c) => `<option value="${c.index}">${c.index}: ${c.width}x${c.height} @ ${c.fps} fps</option>`).join("")
        : '<option value="0">No cameras found (check Camera permission)</option>';
    } catch (err) { alert(err.message); }
    btn.disabled = false; btn.textContent = "Scan cameras";
  });

  const status = await api("/api/live/status");
  if (status.state && status.state !== "idle" && status.state !== "failed") {
    startLiveView();
  }

  $("#live-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    const body = {
      sport: f.get("sport"), source: f.get("source"), session_type: f.get("session_type"),
      player: f.get("player") || "default_player", title: f.get("title") || "",
      backend: f.get("backend"), resolution: f.get("resolution") || null,
      downscale: f.get("downscale") ? Number(f.get("downscale")) : null,
    };
    $("#live-start").disabled = true;
    try {
      await api("/api/live/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      startLiveView();
    } catch (err) {
      alert(`Could not start: ${err.message}`);
    }
    $("#live-start").disabled = false;
  });
}

function startLiveView() {
  $(".live-setup").classList.add("hidden");
  $(".live-view").classList.remove("hidden");
  $("#live-img").src = "/api/live/stream?t=" + Date.now();
  let sessionId = null;

  const tick = async () => {
    try {
      const s = await api("/api/live/status");
      if (s.state === "idle") return;
      sessionId = s.session_id;
      $("#live-state").textContent = s.state === "live" ? "recording" : s.state;
      $("#live-meta").textContent = `${s.sport} · ${fmtTime(s.elapsed_s)} · analysing ${s.analysis_fps} fps of ${s.camera_fps} fps camera`;
      renderKV($("#live-stats"), s.telemetry);
      if (s.state === "failed") {
        $("#live-state").textContent = "failed";
        $("#live-meta").textContent = s.error || "";
      }
    } catch (_) {}
  };
  tick();
  liveTimer = setInterval(tick, 500);

  $("#live-reset").addEventListener("click", () => api("/api/live/reset", { method: "POST" }).catch((e) => alert(e.message)));
  $("#live-stop").addEventListener("click", async () => {
    $("#live-stop").disabled = true;
    $("#live-stop").textContent = "Saving…";
    clearInterval(liveTimer);
    $("#live-img").src = "";
    try {
      const meta = await api("/api/live/stop", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notes: $("#live-notes").value || null }),
      });
      location.hash = `#/session/${meta.id || sessionId}`;
    } catch (err) {
      alert(err.message);
      $("#live-stop").disabled = false;
    }
  });
}

// ---------------------------------------------------------------- library
async function showLibrary() {
  mount("#tpl-library");
  setNav("library");
  const list = await sports();
  $("#filter-sport").innerHTML += list.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  const { sessions } = await api("/api/sessions");

  const draw = () => {
    const sp = $("#filter-sport").value;
    const pl = $("#filter-player").value.trim().toLowerCase();
    const rows = sessions.filter((m) => (!sp || m.sport === sp) && (!pl || (m.player || "").toLowerCase().includes(pl)));
    $("#sessions").innerHTML = rows.length ? rows.map((m) => `
      <a class="card" href="#/session/${esc(m.id)}">
        <div class="card-top"><span class="sport">${esc(m.sport)}</span><span class="badge ${esc(m.status)}">${esc(m.status)}</span></div>
        <div class="card-title">${esc(m.title)}</div>
        <div class="muted small">${esc(m.kind === "live" ? "Live camera" : "Upload")} · ${esc(m.player)} · ${esc(new Date(m.created_at).toLocaleString())}</div>
      </a>`).join("")
      : '<p class="muted">No sessions yet. Upload a video or start a live camera session.</p>';
  };
  $("#filter-sport").addEventListener("change", draw);
  $("#filter-player").addEventListener("input", draw);
  draw();
}

// ---------------------------------------------------------------- session
function speedChart(el, events, video) {
  const pts = events.filter((e) => typeof e.speed_kmh === "number");
  if (!pts.length) { el.innerHTML = '<p class="muted">No speeds recorded.</p>'; return; }
  const W = 520, H = 160, pad = 26;
  const max = Math.max(...pts.map((e) => e.speed_kmh), 1);
  const bw = Math.max(4, Math.min(36, (W - pad * 2) / pts.length - 4));
  const color = (v) => { const t = v / max; return t > 0.85 ? "#e5484d" : t > 0.65 ? "#f5a524" : t > 0.45 ? "#e9c46a" : "#a3c55b"; };
  const bars = pts.map((e, i) => {
    const x = pad + i * ((W - pad * 2) / pts.length) + 2;
    const h = (e.speed_kmh / max) * (H - pad * 2);
    return `<g class="bar-g" data-t="${e.timestamp_s}"><title>#${e.event_id} ${e.event_type}: ${e.speed_kmh.toFixed(1)} km/h</title>
      <rect x="${x}" y="${H - pad - h}" width="${bw}" height="${h}" fill="${color(e.speed_kmh)}"></rect>
      <text x="${x + bw / 2}" y="${H - 8}" text-anchor="middle">${e.event_id}</text></g>`;
  }).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart"><line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#bbb"/>
    <text x="${pad}" y="14" class="axis">max ${max.toFixed(0)} km/h</text>${bars}</svg>`;
  el.querySelectorAll(".bar-g").forEach((g) => g.addEventListener("click", () => seek(video, Number(g.dataset.t))));
}

function seek(video, t) {
  if (!isFinite(t)) return;
  video.currentTime = Math.max(0, t - 1.0); // start a second before the moment
  video.play().catch(() => {});
}

function eventDetails(e) {
  const md = e.metadata || {};
  const parts = [];
  for (const [k, v] of Object.entries(md)) {
    if (k === "joint_angles" || v === null || v === undefined || typeof v === "object") continue;
    parts.push(`${prettyKey(k)}: ${prettyVal(v)}`);
  }
  return parts.join(" · ");
}

async function showSession(id) {
  mount("#tpl-session");
  setNav("library");
  let rendered = false;

  const load = async () => {
    let d;
    try { d = await api(`/api/sessions/${encodeURIComponent(id)}`); }
    catch (err) { $(".error").textContent = err.message; $(".error").classList.remove("hidden"); clearInterval(pollTimer); return; }
    const m = d.meta;
    $("#s-title").textContent = m.title;
    $("#s-sub").textContent = `${m.sport} · ${m.kind === "live" ? "live camera" : "upload"} · ${m.player} · ${new Date(m.created_at).toLocaleString()}`;
    $("#s-status").textContent = m.status;
    $("#s-status").className = `badge ${m.status}`;

    const busy = ["queued", "processing", "reporting", "encoding", "live"].includes(m.status);
    $(".processing").classList.toggle("hidden", !busy);
    if (busy) {
      $(".processing .bar > div").style.width = Math.round((m.progress || 0) * 100) + "%";
      $(".processing span").textContent = m.status === "processing"
        ? `Analysing video… ${Math.round((m.progress || 0) * 100)}% (${m.frames_done || 0} frames)`
        : m.status === "live" ? "This live session is still recording." : `${m.status}…`;
    }
    $(".mock-warning")?.remove();
    if (m.backend === "mock") {
      $(".session-head").insertAdjacentHTML("afterend",
        '<div class="error mock-warning">This session used the mock detector. Its numbers are made up for demo purposes and say nothing about your play.</div>');
    }
    if (m.status === "failed") {
      $(".error").textContent = `Processing failed: ${m.error || "unknown error"}`;
      $(".error").classList.remove("hidden");
    }
    if (!busy) clearInterval(pollTimer);
    if (busy || rendered || !d.summary) return;
    rendered = true;

    $(".session-grid").classList.remove("hidden");
    const video = $("#s-video");
    const sources = [];
    if (d.files.includes("annotated_web.mp4")) sources.push(["Overlaid", "annotated_web.mp4"]);
    else if (d.files.includes("annotated.mp4")) sources.push(["Overlaid", "annotated.mp4"]);
    if (d.files.includes("raw.mp4")) sources.push(["Raw camera", "raw.mp4"]);
    const setSrc = (name) => { video.src = `/api/sessions/${encodeURIComponent(id)}/files/${name}`; };
    if (sources.length) setSrc(sources[0][1]);
    $(".video-switch").innerHTML = sources.length > 1
      ? sources.map(([label, name], i) => `<button data-f="${name}" class="${i === 0 ? "active" : ""}">${label}</button>`).join("") : "";
    $(".video-switch").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      $(".video-switch").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active"); setSrc(b.dataset.f);
    }));
    if (!d.files.includes("annotated_web.mp4")) {
      $(".video-switch").insertAdjacentHTML("beforeend",
        '<p class="muted small">If the video does not play, install ffmpeg (<code>brew install ffmpeg</code>) so new sessions are saved in a browser-friendly format.</p>');
    }

    renderKV($("#s-summary"), d.summary);
    speedChart($("#s-chart"), d.events, video);

    $("#s-events tbody").innerHTML = d.events.map((e) => `
      <tr data-t="${e.timestamp_s}"><td>${e.event_id}</td><td>${fmtTime(e.timestamp_s)}</td><td>${esc(e.event_type)}</td>
      <td>${typeof e.speed_kmh === "number" ? e.speed_kmh.toFixed(1) + " km/h" : "--"}</td><td class="small">${esc(eventDetails(e))}</td></tr>`).join("")
      || '<tr><td colspan="5" class="muted">No strokes, shots or deliveries detected.</td></tr>';
    $("#s-events tbody").querySelectorAll("tr[data-t]").forEach((tr) => tr.addEventListener("click", () => seek(video, Number(tr.dataset.t))));

    if (d.files.includes("coaching_report.md")) {
      const res = await fetch(`/api/sessions/${encodeURIComponent(id)}/files/coaching_report.md`);
      $("#s-report").innerHTML = md(await res.text());
    } else {
      $("#s-report").innerHTML = '<p class="muted">No coaching report for this session.</p>';
    }

    const labels = { "annotated.mp4": "Overlaid video", "annotated_web.mp4": "Overlaid video (web)", "raw.mp4": "Raw camera video",
      "annotated.json": "Summary + events (JSON)", "annotated_events.csv": "Events (CSV)", "annotated_frames.json": "Per-frame telemetry (JSON)",
      "coaching_report.md": "Coaching report (Markdown)", "coaching_report.json": "Coaching report (JSON)" };
    $("#s-files").innerHTML = d.files.map((f) => `<a href="/api/sessions/${encodeURIComponent(id)}/files/${f}" download>${esc(labels[f] || f)}</a>`).join("");
    $("#s-delete").addEventListener("click", async () => {
      if (!confirm("Delete this session and all its files? This cannot be undone.")) return;
      try { await api(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }); location.hash = "#/library"; }
      catch (err) { alert(err.message); }
    });
  };
  await load();
  pollTimer = setInterval(load, 1500);
}

// ---------------------------------------------------------------- router
function route() {
  const h = location.hash || "#/library";
  const m = h.match(/^#\/session\/([a-z0-9_-]+)$/);
  if (m) return showSession(m[1]);
  if (h.startsWith("#/upload")) return showUpload();
  if (h.startsWith("#/live")) return showLive();
  return showLibrary();
}
window.addEventListener("hashchange", route);
route();

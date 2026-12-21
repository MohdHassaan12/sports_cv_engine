"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const view = $("#view");
let timers = [];
let sportsCache = null;

// ---------------------------------------------------------------- helpers
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const cap = (s) => String(s || "").charAt(0).toUpperCase() + String(s || "").slice(1);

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

function mount(tplId, nav) {
  timers.forEach(clearInterval);
  timers = [];
  view.innerHTML = "";
  view.appendChild($(tplId).content.cloneNode(true));
  $$("[data-nav]").forEach((a) => a.classList.toggle("on", a.dataset.nav === nav));
}

function fmtTime(s) {
  if (s === null || s === undefined || !isFinite(s)) return "--";
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s - m * 60)).padStart(2, "0")}`;
}

function fmtNum(v, unit = "") {
  if (v === null || v === undefined || v === "") return "--";
  if (typeof v === "boolean") return v ? "Yes" : "No";
  if (typeof v === "number") return (Number.isInteger(v) ? v : v.toFixed(1)) + unit;
  return String(v) + unit;
}

function fmtDate(iso) {
  const d = new Date(iso);
  return d.toLocaleDateString(undefined, { day: "numeric", month: "short" }) + ", " +
    d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}

// Remember choices between visits so the forms are one tap.
const prefs = {
  get: (k, d) => localStorage.getItem("scv." + k) ?? d,
  set: (k, v) => localStorage.setItem("scv." + k, v),
};

// Chips (single choice) and segmented controls share this.
function wireChoice(container, onChange) {
  $$("button", container).forEach((b) => b.addEventListener("click", () => {
    $$("button", container).forEach((x) => x.classList.toggle("on", x === b));
    onChange && onChange(b.dataset.v);
  }));
}
const choiceValue = (container) => ($("button.on", container) || {}).dataset?.v;

async function fillChoices(root) {
  const list = await sports();
  const last = prefs.get("sport", list[0]);
  $$(".sport-chips", root).forEach((box) => {
    box.innerHTML = list.map((s) => `<button type="button" data-v="${esc(s)}" class="${s === last ? "on" : ""}">${esc(cap(s))}</button>`).join("");
    if (!$("button.on", box)) box.firstElementChild?.classList.add("on");
    wireChoice(box, (v) => prefs.set("sport", v));
  });
  $$(".seg[data-name=session_type]", root).forEach((box) => {
    const lastType = prefs.get("session_type", "practice");
    $$("button", box).forEach((b) => b.classList.toggle("on", b.dataset.v === lastType));
    wireChoice(box, (v) => prefs.set("session_type", v));
  });
  $$(".player-input", root).forEach((inp) => {
    inp.value = prefs.get("player", "");
    inp.addEventListener("change", () => prefs.set("player", inp.value.trim()));
  });
}

// The numbers that matter most for each sport (shown as the big tiles).
const KEY_STATS = {
  tennis: [["total_strokes", "Strokes"], ["forehand_count", "Forehands"], ["backhand_count", "Backhands"], ["peak_speed_kmh", "Top speed", " km/h"]],
  soccer: [["peak_shot_speed_kmh", "Shot speed", " km/h"], ["goal_scored", "Goal"]],
  basketball: [["shots_made", "Made"], ["shots_attempted", "Attempts"], ["fg_pct", "Accuracy", "%"], ["avg_release_angle_deg", "Release angle", "°"]],
  cricket: [["deliveries", "Deliveries"], ["avg_speed_kmh", "Avg speed", " km/h"], ["peak_speed_kmh", "Top speed", " km/h"]],
  badminton: [["total_shots", "Shots"], ["avg_speed_kmh", "Avg speed", " km/h"], ["peak_smash_speed_kmh", "Top smash", " km/h"]],
};

const LIVE_STATS = {
  tennis: [["strokes", "Strokes"], ["live_speed_kmh", "Speed", " km/h"], ["last_shot_speed_kmh", "Last shot", " km/h"], ["peak_speed_kmh", "Top speed", " km/h"]],
  soccer: [["current_speed_kmh", "Speed", " km/h"], ["peak_shot_speed_kmh", "Shot speed", " km/h"], ["distance_to_goal_m", "To goal", " m"], ["goal_scored", "Goal"]],
  basketball: [["shots_made", "Made"], ["shots_attempted", "Attempts"], ["fg_pct", "Accuracy", "%"], ["release_angle_deg", "Release", "°"]],
  cricket: [["deliveries", "Deliveries"], ["live_speed_kmh", "Speed", " km/h"], ["last_delivery_speed_kmh", "Last ball", " km/h"], ["peak_speed_kmh", "Top speed", " km/h"]],
  badminton: [["total_shots", "Shots"], ["live_speed_kmh", "Speed", " km/h"], ["last_shot_type", "Last shot"], ["peak_smash_speed_kmh", "Top smash", " km/h"]],
};

function prettyKey(k) {
  return cap(k.replace(/_kmh$/, " (km/h)").replace(/_deg$/, " (°)").replace(/_pct$/, " (%)").replace(/_m$/, " (m)").replace(/_/g, " "));
}

function statTiles(el, data, defs) {
  let picked = (defs || []).filter(([k]) => k in (data || {}));
  if (!picked.length) {
    picked = Object.entries(data || {}).filter(([, v]) => typeof v === "number").slice(0, 4).map(([k]) => [k, prettyKey(k)]);
  }
  el.innerHTML = picked.map(([k, label, unit]) =>
    `<div class="stat"><b>${esc(fmtNum(data[k]))}${unit && data[k] !== null && data[k] !== undefined ? `<small>${esc(unit.trim())}</small>` : ""}</b><span>${esc(label)}</span></div>`).join("");
}

// ---------------------------------------------------------------- upload
async function showUpload() {
  mount("#tpl-upload", "upload");
  await fillChoices(view);
  const form = $("#upload-form");
  const drop = $("#drop");
  const fileInput = $("input[type=file]", drop);

  const showFile = () => {
    const f = fileInput.files[0];
    drop.classList.toggle("has-file", !!f);
    $(".drop-main", drop).innerHTML = f ? esc(f.name) : "Drop a video here or <u>browse</u>";
    $(".drop-file", drop).textContent = f ? `${(f.size / 1e6).toFixed(1)} MB · click to change` : "";
  };
  fileInput.addEventListener("change", showFile);
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) { fileInput.files = e.dataTransfer.files; showFile(); } });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!fileInput.files.length) { drop.classList.add("shake"); setTimeout(() => drop.classList.remove("shake"), 400); return; }
    const data = new FormData(form);
    data.set("sport", choiceValue($(".sport-chips", form)));
    data.set("session_type", choiceValue($(".seg", form)) || "practice");
    data.set("player", (data.get("player") || "").trim() || "default_player");
    prefs.set("player", (form.elements["player"].value || "").trim());

    const prog = $(".progress", form);
    const btn = $("button[type=submit]", form);
    prog.classList.remove("hidden");
    btn.disabled = true;
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/uploads");
    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable) return;
      const pct = Math.round((ev.loaded / ev.total) * 100);
      $(".bar i", prog).style.width = pct + "%";
      $("span", prog).textContent = `Uploading ${pct}%`;
    };
    const fail = (msg) => { $("span", prog).textContent = `Upload failed: ${msg}`; btn.disabled = false; };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) location.hash = `#/session/${JSON.parse(xhr.responseText).id}`;
      else { let m = xhr.statusText; try { m = JSON.parse(xhr.responseText).detail; } catch (_) {} fail(m); }
    };
    xhr.onerror = () => fail("network error");
    xhr.send(data);
  });
}

// ---------------------------------------------------------------- live
async function showLive() {
  mount("#tpl-live", "live");
  await fillChoices(view);
  const camSel = $("#camera-select");
  camSel.value = prefs.get("camera", "0");
  camSel.addEventListener("change", () => prefs.set("camera", camSel.value));

  $("#scan-cameras").addEventListener("click", async () => {
    const btn = $("#scan-cameras");
    btn.disabled = true; btn.textContent = "Looking…";
    try {
      const { cameras } = await api("/api/cameras");
      camSel.innerHTML = cameras.length
        ? cameras.map((c) => `<option value="${c.index}">Camera ${c.index} · ${c.width}×${c.height}</option>`).join("")
        : '<option value="0">No camera found. Check camera permission.</option>';
    } catch (err) { alert(err.message); }
    btn.disabled = false; btn.textContent = "Find cameras";
  });

  const status = await api("/api/live/status");
  if (status.state && !["idle", "failed"].includes(status.state)) return startLiveView(status.sport);

  $("#live-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    const sport = choiceValue($(".sport-chips", f));
    const body = {
      sport, source: camSel.value,
      session_type: choiceValue($(".seg", f)) || "practice",
      player: f.elements["player"].value.trim() || "default_player", title: f.elements["title"].value.trim(),
      backend: f.elements["backend"].value, resolution: f.elements["resolution"].value.trim() || null,
      downscale: f.elements["downscale"].value ? Number(f.elements["downscale"].value) : null,
    };
    prefs.set("player", f.elements["player"].value.trim());
    $("#live-start").disabled = true;
    try {
      await api("/api/live/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      startLiveView(sport);
    } catch (err) {
      alert(`Could not start: ${err.message}`);
      $("#live-start").disabled = false;
    }
  });
}

function startLiveView(sport) {
  $(".live-setup").classList.add("hidden");
  $(".live-view").classList.remove("hidden");
  $("#live-img").src = "/api/live/stream?t=" + Date.now();
  let sessionId = null;

  const tick = async () => {
    try {
      const s = await api("/api/live/status");
      if (s.state === "idle") return;
      sessionId = s.session_id;
      const label = { live: "Recording", calibrating: "Getting ready", starting: "Starting", failed: "Failed" }[s.state] || cap(s.state);
      $("#live-state").textContent = label;
      $(".live-bar").classList.toggle("is-live", s.state === "live");
      $("#live-meta").textContent = s.state === "failed" ? (s.error || "") : `${cap(s.sport)} · ${fmtTime(s.elapsed_s)}`;
      statTiles($("#live-stats"), s.telemetry, LIVE_STATS[s.sport || sport]);
    } catch (_) {}
  };
  tick();
  timers.push(setInterval(tick, 500));

  $("#live-reset").addEventListener("click", () => api("/api/live/reset", { method: "POST" }).catch((e) => alert(e.message)));
  $("#live-stop").addEventListener("click", async () => {
    const btn = $("#live-stop");
    btn.disabled = true; btn.textContent = "Saving…";
    timers.forEach(clearInterval);
    $("#live-img").removeAttribute("src");
    try {
      const meta = await api("/api/live/stop", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notes: $("#live-notes").value || null }),
      });
      location.hash = `#/session/${meta.id || sessionId}`;
    } catch (err) { alert(err.message); btn.disabled = false; btn.textContent = "Stop and save"; }
  });
}

// ---------------------------------------------------------------- sessions list
const STATUS_LABEL = { done: "Ready", failed: "Failed", live: "Recording", queued: "Queued", processing: "Analysing", reporting: "Analysing", encoding: "Analysing" };

async function showSessions() {
  mount("#tpl-sessions", "sessions");
  const list = await sports();
  const { sessions } = await api("/api/sessions");
  const sportBox = $("#filter-sport");
  sportBox.innerHTML = `<button data-v="" class="on">All</button>` + list.map((s) => `<button data-v="${esc(s)}">${esc(cap(s))}</button>`).join("");

  const draw = () => {
    const sp = choiceValue(sportBox) || "";
    const q = $("#filter-player").value.trim().toLowerCase();
    const rows = sessions.filter((m) => (!sp || m.sport === sp) &&
      (!q || `${m.player} ${m.title}`.toLowerCase().includes(q)));
    $("#sessions").innerHTML = rows.length ? rows.map((m) => `
      <a class="item" href="#/session/${esc(m.id)}">
        <span class="sport-tag">${esc(cap(m.sport))}</span>
        <span class="item-main"><b>${esc(m.title)}</b><span class="hint">${esc(m.player === "default_player" ? "" : m.player + " · ")}${m.kind === "live" ? "Live" : "Upload"} · ${esc(cap(m.session_type))}</span></span>
        <span class="hint when">${esc(fmtDate(m.created_at))}</span>
        <span class="status ${esc(m.status)}">${esc(STATUS_LABEL[m.status] || m.status)}</span>
      </a>`).join("")
      : sessions.length ? '<p class="empty">No sessions match.</p>'
      : `<div class="empty"><p>No sessions yet.</p><p class="hint">Upload a video or start a live session to get feedback.</p></div>`;
  };
  wireChoice(sportBox, draw);
  $("#filter-player").addEventListener("input", draw);
  draw();
}

// ---------------------------------------------------------------- session review
function seek(video, t) {
  if (!isFinite(t)) return;
  video.currentTime = Math.max(0, t - 1); // a second of run-up
  video.play().catch(() => {});
}

function speedChart(el, events, video) {
  const pts = events.filter((e) => typeof e.speed_kmh === "number");
  if (!pts.length) { el.innerHTML = ""; return; }
  const W = 400, H = 110, pad = 4, top = 18;
  const max = Math.max(...pts.map((e) => e.speed_kmh), 1);
  const step = (W - pad * 2) / pts.length;
  const bw = Math.max(3, Math.min(22, step - 3));
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart">
    <text x="${pad}" y="11">Speed per event · top ${max.toFixed(0)} km/h · click a bar to watch it</text>
    ${pts.map((e, i) => {
      const h = Math.max(2, (e.speed_kmh / max) * (H - top - pad));
      return `<rect data-t="${e.timestamp_s}" x="${pad + i * step}" y="${H - pad - h}" width="${bw}" height="${h}" rx="2"><title>#${e.event_id} · ${e.speed_kmh.toFixed(1)} km/h · ${fmtTime(e.timestamp_s)}</title></rect>`;
    }).join("")}</svg>`;
  $$("rect", el).forEach((r) => r.addEventListener("click", () => seek(video, Number(r.dataset.t))));
}

const eventLabel = (t) => cap(String(t || "").replace(/^delivery_/, "").replace(/_/g, " "));

function renderFeedback(el, coaching) {
  const s = coaching && coaching.session;
  if (!s) { el.innerHTML = '<p class="hint">No feedback for this session.</p>'; return; }
  const pr = s.player_reflection || {};
  const fixes = (s.mistakes || []).slice(0, 3);
  const good = pr.what_went_well || [];
  const prog = coaching.progress || {};
  const delta = (v, unit) => (typeof v === "number" && v !== 0 && prog.session_count > 1)
    ? `<em class="${v > 0 ? "up" : "down"}">${v > 0 ? "+" : ""}${v.toFixed(1)}${unit}</em>` : "";

  el.innerHTML = `
    <div class="scores">
      <div><b>${fmtNum(s.form_score)}</b><span>Form ${delta(prog.form_score_delta, "")}</span></div>
      <div><b>${fmtNum(s.consistency_score, "%")}</b><span>Consistency ${delta(prog.consistency_delta, "%")}</span></div>
      <div><b>${fmtNum(s.avg_speed_kmh)}</b><span>Avg km/h ${delta(prog.avg_speed_delta_kmh, "")}</span></div>
    </div>
    ${fixes.length ? `<div class="label top">Work on</div>
      ${fixes.map((m) => `<div class="fix ${esc(m.severity)}"><b>${esc(m.title)}</b><p>${esc(m.detail)}</p>${m.drill ? `<p class="drill">Drill: ${esc(m.drill)}</p>` : ""}</div>`).join("")}` : ""}
    ${good.length ? `<div class="label top">Went well</div><ul class="good">${good.map((g) => `<li>${esc(g)}</li>`).join("")}</ul>` : ""}
    ${pr.next_session_focus ? `<div class="label top">Next session</div><p>${esc(pr.next_session_focus)}</p>` : ""}
    ${prog.session_count > 1 ? `<p class="hint">Compared with your previous ${esc(s.sport)} sessions (${prog.session_count} so far).</p>` : ""}`;
}

const FILE_LABELS = {
  "annotated_web.mp4": "Overlaid video", "annotated.mp4": "Overlaid video (original encoding)", "raw.mp4": "Raw camera video",
  "annotated_events.csv": "Events (CSV)", "annotated.json": "Summary and events (JSON)",
  "annotated_frames.json": "Frame-by-frame data (JSON)", "coaching_report.md": "Coaching report (Markdown)",
  "coaching_report.json": "Coaching report (JSON)",
};

async function showSession(id) {
  mount("#tpl-session", "sessions");
  let rendered = false;
  const busyStates = ["queued", "processing", "reporting", "encoding", "live"];

  const load = async () => {
    let d;
    try { d = await api(`/api/sessions/${encodeURIComponent(id)}`); }
    catch (err) { $("#s-error").textContent = err.message; $("#s-error").classList.remove("hidden"); timers.forEach(clearInterval); return; }
    const m = d.meta;
    $("#s-title").textContent = m.title;
    $("#s-sub").textContent = [cap(m.sport), m.kind === "live" ? "Live" : "Upload", cap(m.session_type),
      m.player !== "default_player" ? m.player : "", fmtDate(m.created_at)].filter(Boolean).join(" · ");
    $("#s-status").textContent = STATUS_LABEL[m.status] || m.status;
    $("#s-status").className = `status ${m.status}`;
    $("#s-mock").classList.toggle("hidden", m.backend !== "mock");

    const busy = busyStates.includes(m.status);
    const prog = $("#s-progress");
    prog.classList.toggle("hidden", !busy);
    if (busy) {
      const pct = Math.round((m.progress || 0) * 100);
      $(".bar i", prog).style.width = pct + "%";
      $("span", prog).textContent = m.status === "live" ? "Still recording." : m.status === "processing" ? `Analysing… ${pct}%` : "Finishing up…";
    }
    if (m.status === "failed") {
      $("#s-error").textContent = `Something went wrong: ${m.error || "unknown error"}`;
      $("#s-error").classList.remove("hidden");
    }
    if (!busy) timers.forEach(clearInterval);
    if (busy || rendered || !d.summary) return;
    rendered = true;
    $(".review").classList.remove("hidden");

    // video, with an Overlay / Raw switch for live sessions
    const video = $("#s-video");
    const sources = [];
    if (d.files.includes("annotated_web.mp4")) sources.push(["Overlay", "annotated_web.mp4"]);
    else if (d.files.includes("annotated.mp4")) sources.push(["Overlay", "annotated.mp4"]);
    if (d.files.includes("raw.mp4")) sources.push(["Raw", "raw.mp4"]);
    const setSrc = (f) => { video.src = `/api/sessions/${encodeURIComponent(id)}/files/${f}`; };
    if (sources.length) setSrc(sources[0][1]);
    const sw = $(".video-switch");
    if (sources.length > 1) {
      sw.innerHTML = `<div class="seg small">${sources.map(([l, f], i) => `<button type="button" data-v="${f}" class="${i ? "" : "on"}">${l}</button>`).join("")}</div>`;
      wireChoice($(".seg", sw), setSrc);
    }
    if (!d.files.includes("annotated_web.mp4")) {
      sw.insertAdjacentHTML("beforeend", '<span class="hint">Video not playing? Run <code>brew install ffmpeg</code>, then analyse it again.</span>');
    }

    statTiles($("#s-stats"), d.summary, KEY_STATS[m.sport]);
    renderFeedback($("#s-feedback"), d.coaching);

    // events
    speedChart($("#s-chart"), d.events, video);
    $("#s-events").innerHTML = d.events.length ? d.events.map((e) => `
      <button type="button" class="ev" data-t="${e.timestamp_s}">
        <span class="ev-t">${fmtTime(e.timestamp_s)}</span>
        <span class="ev-type">${esc(eventLabel(e.event_type))}</span>
        <span class="ev-v">${typeof e.speed_kmh === "number" ? e.speed_kmh.toFixed(0) + " km/h" : ""}</span>
      </button>`).join("") : '<p class="hint">Nothing detected.</p>';
    $$(".ev", $("#s-events")).forEach((b) => b.addEventListener("click", () => {
      $$(".ev").forEach((x) => x.classList.toggle("on", x === b));
      seek(video, Number(b.dataset.t));
    }));

    // details
    const skip = new Set(["sport", "input_video", "output_video", "telemetry_json", "events_csv", "frames_json", "camera_source"]);
    $("#s-allstats").innerHTML = Object.entries(d.summary)
      .filter(([k, v]) => !skip.has(k) && (v === null || typeof v !== "object"))
      .map(([k, v]) => `<div><span>${esc(prettyKey(k))}</span><b>${esc(fmtNum(v))}</b></div>`).join("");
    const order = Object.keys(FILE_LABELS);
    $("#s-files").innerHTML = d.files.slice().sort((a, b) => order.indexOf(a) - order.indexOf(b))
      .map((f) => `<a href="/api/sessions/${encodeURIComponent(id)}/files/${f}" download>${esc(FILE_LABELS[f] || f)}</a>`).join("");
    $("#s-delete").addEventListener("click", async () => {
      if (!confirm("Delete this session and all its files? This cannot be undone.")) return;
      try { await api(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }); location.hash = "#/sessions"; }
      catch (err) { alert(err.message); }
    });

    // tabs
    $$(".tabs button").forEach((b) => b.addEventListener("click", () => {
      $$(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
      $$(".tab").forEach((t) => t.classList.toggle("hidden", t.dataset.tab !== b.dataset.tab));
    }));
  };
  await load();
  timers.push(setInterval(load, 1500));
}

// ---------------------------------------------------------------- router
function route() {
  const h = location.hash || "#/sessions";
  const m = h.match(/^#\/session\/([a-z0-9_-]+)$/);
  if (m) return showSession(m[1]);
  if (h.startsWith("#/upload")) return showUpload();
  if (h.startsWith("#/live")) return showLive();
  return showSessions();
}
window.addEventListener("hashchange", route);
route();

"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

const map = L.map("map", { zoomControl: false }).setView([32.08, 34.78], 9);
L.control.zoom({ position: "topright" }).addTo(map);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 18, className: "basemap",
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors · radar <a href="https://ims.gov.il/en/RadarSatellite">IMS</a> / <a href="https://www.rainviewer.com/">RainViewer</a> · nowcast: <a href="https://github.com/google-deepmind/deepmind-research/tree/master/nowcasting">DGMR</a> (DeepMind, CC BY 4.0)',
}).addTo(map);

let marker = null, circle = null, overlay = null, data = null, current = 0, timer = null, pos = null;
let images = [], lastError = null;

// ---- panel minimize -------------------------------------------------------
function setCollapsed(c) {
  $("panel").classList.toggle("collapsed", c);
  $("toggle").textContent = c ? "▴" : "▾";
  $("toggle").setAttribute("aria-label", c ? "Expand panel" : "Minimize panel");
  $("toggle").title = c ? "Expand" : "Minimize";
  store.set("collapsed", c ? "1" : "0");
}
$("toggle").addEventListener("click", () => setCollapsed(!$("panel").classList.contains("collapsed")));
setCollapsed(store.get("collapsed") === "1");

// ---- data -----------------------------------------------------------------
function setPosition(lat, lon, zoom) {
  pos = { lat, lon };
  if (!marker) marker = L.marker([lat, lon]).addTo(map);
  marker.setLatLng([lat, lon]);
  if (zoom) map.setView([lat, lon], zoom);
  data = null;
  load();
}

async function load() {
  if (!pos) return;
  $("loading").textContent = "Calculating forecast…";
  $("loading").style.display = "block";
  $("refresh").disabled = true;
  try {
    const r = await fetch(`/api/nowcast?lat=${pos.lat}&lon=${pos.lon}`);
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || `server answered ${r.status}`);
    lastError = null;
    const prev = data;
    data = body;
    // same radar run: only "now" may have moved forward a minute
    if (!prev || prev.run_id !== body.run_id || prev.now_index !== body.now_index) show(); else renderNote();
  } catch (e) {
    lastError = `${fmt(Date.now() / 1000)}: ${e.message}`;
    if (data) renderNote();  // keep the last forecast on screen
    else { $("headline").textContent = "Couldn't get the forecast"; $("sub").textContent = e.message; }
  } finally {
    $("refresh").disabled = false;
    if (!images.some((i) => !i || !i.complete)) $("loading").style.display = "none";
  }
}

// chance = calibrated chance of rain at your spot (when it says 30%, it rained ~30% of the time)
const LIKELY = 0.5, POSSIBLE = 0.25, SMALL = 0.1;
const ch = (p) => p.chance ?? 0;
const pct = (p) => `${Math.round(ch(p) * 100)}%`;
function headline(tl) {
  if (ch(tl[0]) >= LIKELY) {
    const stop = tl.findIndex((p, i) => i > 0 && ch(p) < POSSIBLE);
    return ["Raining now", stop > 0 ? `Likely easing around ${fmt(tl[stop].time)} (in ~${tl[stop].lead_min} min)` : "Likely to continue for a while"];
  }
  const start = tl.findIndex((p) => ch(p) >= LIKELY);
  if (start > 0) return [`Rain likely in ~${start} min`, `Around ${fmt(tl[start].time)} (${pct(tl[start])} chance)`];
  const peak = tl.reduce((b, p) => (ch(p) > ch(b) ? p : b), tl[0]);
  if (ch(peak) >= POSSIBLE) return ["Rain possible", `Highest chance around ${fmt(peak.time)} (${pct(peak)})`];
  if (ch(peak) >= SMALL) return ["Small chance of a shower", `Up to ${pct(peak)} around ${fmt(peak.time)}`];
  return ["No rain expected in the next hour", ""];
}

function renderNote() {
  const d = data;
  const good = d.hindcast.filter((x) => x.csi > x.csi_persistence).map((x) => x.lead_min);
  const goodTxt = !good.length ? "no lead time"
    : good.length === d.hindcast.length ? `every lead time up to ${good[good.length - 1]} min`
    : good.join(", ") + " min";
  $("note").innerHTML =
    `Bars: chance of rain at your spot each minute. Beyond ~30 min showers form and fade faster than they move, so chances stay moderate.` +
    (d.chance_model === "network + DGMR" ? ` Chances and amounts also use DGMR's predicted radar (4 possible futures, from the last 15 minutes of radar).`
      : d.chance_model === "network + images (v2)" ? ` Chances and amounts also use predicted radar images (legacy v2 network: 10 min at a time, from the last hour of radar and the tracked rain cells).` : "") +
    `<br>
     ${esc(d.source)}: latest image ${fmt(d.radar_time)} (${d.radar_age_min} min old) — "now" is predicted from it.
     Self-test: beat "nothing moves" at ${goodTxt} ahead.` +
    (d.source_note ? `<br><span class="err">${esc(d.source_note)}</span>` : "") +
    (d.radar_stale ? `<br><span class="err">Radar data is over 30 minutes old; the forecast is less reliable.</span>` : "") +
    (lastError ? `<br><span class="err">Last refresh failed (${esc(lastError)}); showing the previous forecast.</span>` : "");
}

function show() {
  const d = data, tl = d.timeline;
  const [h, s] = headline(tl);
  $("headline").textContent = h;
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const dir = dirs[Math.round(d.motion.heading_deg / 45) % 8];
  const mm = d.rain_mm_hour ?? 0;
  const amount = mm >= 0.1 ? `~${mm < 10 ? mm.toFixed(1) : Math.round(mm)} mm expected in the next hour` : "";
  $("sub").textContent = [s, amount, `rain moving ${dir} ~${Math.round(d.motion.speed_kmh)} km/h`].filter(Boolean).join(" · ");

  $("chart").innerHTML = tl.map((p) => {
    const c = p.chance ?? 0;
    const shade = Math.min(1, 0.35 + (p.rate_mm_h || 0) / 3);
    return `<div style="height:${Math.max(1, c * 66)}px;opacity:${shade}"></div>`;
  }).join("");
  renderNote();

  if (circle) circle.remove();
  circle = L.circle([d.position.lat, d.position.lon], { radius: tl[0].radius_km * 1000, color: "#1f6feb", weight: 1, fill: false, interactive: false }).addTo(map);

  // one overlay; frames are preloaded so swapping its URL is instant
  if (overlay) overlay.remove();
  overlay = L.imageOverlay(d.frames[d.now_index].url, d.bounds, { opacity: 0.75, interactive: false }).addTo(map);
  preload(d);
  $("slider").max = d.frames.length - 1;
  $("slider").disabled = false;
  showFrame(timer ? Math.min(current, d.frames.length - 1) : d.now_index);
}

function preload(d) {
  images = d.frames.map(() => null);
  // load around "now" first, then outward
  const order = [...d.frames.keys()].sort((a, b) => Math.abs(a - d.now_index) - Math.abs(b - d.now_index));
  let done = 0;
  const tick = () => {
    done++;
    $("loading").textContent = `Loading map frames ${done}/${order.length}`;
    $("loading").style.display = done < order.length ? "block" : "none";
  };
  let next = 0;
  const worker = () => {
    if (next >= order.length || data !== d) return;
    const i = order[next++];
    const img = new Image();
    img.onload = img.onerror = () => { tick(); worker(); };
    img.src = d.frames[i].url;
    images[i] = img;
  };
  for (let k = 0; k < 6; k++) worker();
}

function showFrame(i) {
  if (!data) return;
  current = i;
  const f = data.frames[i];
  overlay.setUrl(f.url);
  $("slider").value = i;
  const rel = Math.round((f.time - data.timeline[0].time) / 60);
  const relTxt = rel === 0 ? "now" : (rel > 0 ? `+${rel}` : `${rel}`) + " min";
  const fc = f.kind === "forecast";
  $("when").innerHTML = `${fmt(f.time)}<span class="badge ${fc ? "fc" : ""}"><span class="kind">${fc ? "Forecast" : "Radar"} · </span>${relTxt}</span>`;
  const mode = $("mode");
  mode.hidden = false;
  mode.className = "card " + (fc ? "fc" : "obs");
  mode.textContent = fc
    ? `Forecast for ${fmt(f.time)}: ${f.model === "dgmr" ? "radar image predicted by DGMR (one possible future)" : f.predicted ? "radar image predicted by the network (legacy v2)" : "the radar moved with the wind"}, not what the radar saw. It may be wrong.`
    : `Radar: rain measured at ${fmt(f.time)}`;

  const m = i - data.now_index;
  [...$("chart").children].forEach((b, j) => b.classList.toggle("cur", j === m));
  if (m >= 0) {
    const p = data.timeline[m];
    circle.setRadius(p.radius_km * 1000);
    $("readout").textContent = `${fmt(p.time)} (${m ? "+" + m + " min" : "now"}): ` +
      `${pct(p)} chance of rain at you · ${(p.rate_mm_h ?? 0).toFixed(1)} mm/h`;
  } else {
    circle.setRadius(data.timeline[0].radius_km * 1000);
    $("readout").textContent = f.kind === "forecast"
      ? `${fmt(f.time)}: predicted from the ${fmt(data.radar_time)} radar image`
      : `${fmt(f.time)}: radar ${f.exact ? "image" : "(between images, interpolated)"}`;
  }
}

function togglePlay() {
  if (timer) { clearTimeout(timer); timer = null; $("play").textContent = "▶"; return; }
  $("play").textContent = "❚❚";
  const step = () => {
    let n = (current + 1) % data.frames.length;
    if (images[n] && !images[n].complete) n = current;  // wait for the frame to arrive
    showFrame(n);
    timer = setTimeout(step, n === data.frames.length - 1 ? 1200 : n === data.now_index ? 700 : 120);
  };
  step();
}

function chartPick(e) {
  if (!data) return;
  const r = $("chart").getBoundingClientRect();
  const m = Math.max(0, Math.min(60, Math.round(((e.clientX - r.left) / r.width) * 61 - 0.5)));
  showFrame(data.now_index + m);
}

function locate() {
  if (!navigator.geolocation) { $("headline").textContent = "Location not available"; return; }
  $("headline").textContent = "Finding your location…";
  navigator.geolocation.getCurrentPosition(
    (p) => setPosition(p.coords.latitude, p.coords.longitude, 10),
    () => {
      $("headline").textContent = "Location not shared";
      $("sub").textContent = "Tap the map to pick a spot.";
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 300000 });
}

$("slider").addEventListener("input", (e) => showFrame(+e.target.value));
$("play").addEventListener("click", () => data && togglePlay());
$("locate").addEventListener("click", locate);
$("refresh").addEventListener("click", load);
$("chart").addEventListener("pointerdown", (e) => { chartPick(e); $("chart").setPointerCapture(e.pointerId); });
$("chart").addEventListener("pointermove", (e) => e.buttons && chartPick(e));
map.on("click", (e) => setPosition(e.latlng.lat, e.latlng.lng));
setInterval(load, 60 * 1000);  // "now" moves every minute; new radar every ~10

const q = new URLSearchParams(location.search);
if (q.has("lat") && q.has("lon")) setPosition(+q.get("lat"), +q.get("lon"), 10);
else locate();

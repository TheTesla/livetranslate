// Bedienseite. Texte kommen immer über textContent in die Seite, nie als HTML.
const $ = id => document.getElementById(id);
const NAMES = {de: "Deutsch", en: "Englisch", es: "Spanisch", fr: "Französisch", it: "Italienisch", auto: "Automatisch erkennen"};
const STATES = {stopped: "Bereit", loading: "Lädt …", running: "Läuft", stopping: "Wird fertig …"};

function make(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in node ? node[k] = v : node.setAttribute(k, v);
  node.append(...children);
  return node;
}

async function api(path, options = {}) {
  if (options.json !== undefined) options = {...options, body: JSON.stringify(options.json), headers: {"content-type": "application/json"}};
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error("LiveTranslate antwortet nicht. Läuft das Programm noch?"); }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Fehler ${response.status}`);
  return data;
}

// ---------------------------------------------------------------- Zustand
let page = {state: "stopped", lines: [], open: "", preview: "", targets: [], time: 0, backlog: {}};
let info = {languages: {opus: {de: []}}, voices: []}, devices = [], upload = null, last = 0, ended = false;
const saved = JSON.parse(localStorage.getItem("settings") || "{}");
const chosen = {translate: new Set(saved.translate || ["en"]), speak: saved.speak || {}};

function notify(text) {
  for (const old of [...$("warnings").children]) if (old.firstChild.data === text) old.remove();      // nicht mehrfach
  const row = make("p", {}, text);
  row.append(make("button", {type: "button", ariaLabel: "Meldung schließen", onclick: () => row.remove()}, "✕"));
  $("warnings").append(row);
  while ($("warnings").children.length > 3) $("warnings").firstChild.remove();
}
const guard = fn => async (...args) => { try { return await fn(...args); } catch (e) { notify(e.message); } };

// ---------------------------------------------------------------- Mitschrift
const nearEnd = () => { const s = $("scroll"); return s.scrollHeight - s.scrollTop - s.clientHeight < 90; };
const toEnd = () => { $("scroll").scrollTop = $("scroll").scrollHeight; $("to-end").hidden = true; };

function cell(lang, text) {
  return make("p", {lang, "data-label": NAMES[lang] || lang, className: text === undefined ? "missing" : ""}, text ?? "…");
}
function addLine(line) {
  const said = make("p", {}, line.text);
  if ($("language").value === "auto" && line.language !== "auto") said.prepend(make("span", {className: "said", title: `Erkannt: ${NAMES[line.language]}`}, line.language.toUpperCase()));
  const row = make("div", {className: "line"}, said);
  for (const lang of page.targets) row.append(cell(lang, line.translations[lang]));
  $("lines").append(row);
}
function renderLive() {
  $("open").textContent = page.open;
  $("preview").textContent = page.preview;
  $("folder").hidden = page.state !== "stopped";
  $("empty").hidden = !!(page.lines.length || page.open || page.preview || page.state !== "stopped");
}
function renderState() {
  document.body.className = page.state;
  const busy = page.state !== "stopped";
  $("status-text").textContent = page.progress || STATES[page.state];
  $("start").textContent = busy ? "Stopp" : "Start";
  $("start").disabled = false;          // auch in "Wird fertig …": bricht das Vorlesen ab
  $("locked").disabled = busy;
  const s = Math.floor(page.time), two = n => String(n).padStart(2, "0");
  $("clock").textContent = page.time ? `${two(Math.floor(s / 3600))}:${two(Math.floor(s / 60) % 60)}:${two(s % 60)}` : "";
  const some = page.lines.length > 0;
  for (const id of ["save-txt", "save-srt"]) $(id).classList.toggle("off", !some);
}
function renderBacklog() {
  const {sound_s, sentences, lost_s} = page.backlog, late = [], parts = [];
  if (sound_s) late.push(`Ton ${Math.round(sound_s)} s`);
  if (sentences) late.push(`Übersetzung ${sentences} Sätze`);
  if (late.length) parts.push(`Verzug: ${late.join(", ")}`);
  if (lost_s) parts.push(`${Math.round(lost_s)} s Ton verloren`);
  $("backlog").textContent = parts.join(" · ");
  $("backlog").hidden = !parts.length;
}
function renderAll() {
  $("lines").replaceChildren();
  $("lines").style.setProperty("--columns", 1 + page.targets.length);
  page.lines.forEach(addLine);
  const spoken = $("language").value;
  $("head").textContent = page.targets.length ? [spoken, ...page.targets].map(l => l === "auto" ? "Original" : NAMES[l]).join("  |  ") : "";
  $("save-lang").replaceChildren(make("option", {value: ""}, "Original"),
    ...page.targets.map(l => make("option", {value: l}, NAMES[l])));
  links();
  renderBacklog();
  renderLive();
  renderState();
  toEnd();
}
function links() {
  const lang = $("save-lang").value;
  $("save-txt").href = `/api/export?format=txt&lang=${lang}`;
  $("save-srt").href = `/api/export?format=srt&lang=${lang}`;
}

const on = {
  state(d) {
    if (d.state === "loading") {
      folder(d.folder);
      page = {state: "loading", lines: [], open: "", preview: "", targets: d.targets, time: 0, backlog: {}};
      $("warnings").replaceChildren();
      renderAll();
    }
    page.state = d.state; page.progress = "";
    renderState(); renderLive();
  },
  progress(d) { page.progress = d.text; renderState(); },
  tick(d) { page.time = d.time; renderState(); },
  backlog(d) { page.backlog = d; renderBacklog(); },
  final(d) { page.open = `${page.open} ${d.text}`.trim(); renderLive(); },
  preview(d) { page.preview = d.text; renderLive(); },
  line(d) {
    const line = {text: d.text, language: d.language, translations: {}};
    page.lines.push(line); page.open = d.open;
    addLine(line); renderLive(); renderState();
  },
  translation(d) {
    page.lines[d.line].translations[d.lang] = d.text;
    const old = $("lines").children[d.line].children[1 + page.targets.indexOf(d.lang)];
    old.replaceWith(cell(d.lang, d.text));
  },
  warning(d) { notify(d.text); },
  error(d) { notify(d.text); },
};

// ---------------------------------------------------------------- Verbindung
async function load() {
  info = await api("/api/state");
  const {lines, open, preview, state, targets, time, progress, backlog} = info;
  page = {lines, open, preview, state, targets, time, progress, backlog};
  last = info.last;
  $("version").textContent = `LiveTranslate ${info.version}`;
  $("source-url").href = info.source_url;
  fillSettings();
  renderAll();
  folder(info.folder);
  $("projects").replaceChildren(...info.projects.map(p => make("option", {value: p})));
  $("warnings").replaceChildren();
  info.warnings.slice(-3).forEach(w => notify(w.text));
  connect();
}
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws?after=${last}`);
  ws.onmessage = m => {
    const e = JSON.parse(m.data);
    if (e.kind === "reload") { ws.onclose = null; ws.close(); return retry(0); }
    last = e.id;
    const follow = nearEnd();
    on[e.kind]?.(e.data);
    if (e.kind === "plugins") renderPlugins(e.data.plugins);
    if (["final", "preview", "line", "translation"].includes(e.kind)) follow ? toEnd() : $("to-end").hidden = false;
  };
  ws.onclose = () => { if (ended) return; $("status-text").textContent = "Keine Verbindung zum Programm"; $("start").disabled = true; retry(1500); };
}
function retry(ms) { setTimeout(() => load().catch(() => retry(1500)), ms); }

const folder = path => { $("folder").textContent = `Jede Mitschrift wird fortlaufend gesichert in ${path}`; };

// ---------------------------------------------------------------- Einstellungen
function fillSettings() {
  const language = $("language").value || saved.language || "de";
  $("language").replaceChildren(...["de", "en", "es", "fr", "auto"].map(l => make("option", {value: l, selected: l === language}, NAMES[l])));
  fillTargets();
}
function outputs(lang) {
  const list = devices.filter(d => d.outputs > 0);
  let selected = chosen.speak[lang];
  // Ein gemerktes Gerät, das es nicht mehr gibt: Standardausgabe nehmen, und zwar wirklich.
  if (devices.length && !["", "none"].includes(selected) && !list.some(d => String(d.id) === selected)) selected = chosen.speak[lang] = "";
  return [make("option", {value: "", selected: selected === ""}, "Standardausgabe"),
    ...list.map(d => make("option", {value: String(d.id), selected: String(d.id) === selected}, d.name)),
    make("option", {value: "none", selected: selected === "none"}, "Kein Lautsprecher (für Zuhörerseite und Projekt)")];
}
function fillTargets() {
  const possible = info.languages[$("translator").value]?.[$("language").value] || [];
  const rows = [];
  for (const lang of possible) {
    const reads = lang in chosen.speak;
    rows.push(
      make("label", {}, make("input", {type: "checkbox", checked: chosen.translate.has(lang) || reads, onchange: e => {
        e.target.checked ? chosen.translate.add(lang) : (chosen.translate.delete(lang), delete chosen.speak[lang]);
        fillTargets(); }}), ` ${NAMES[lang] || lang}`),
      make("label", {}, make("input", {type: "checkbox", checked: reads, disabled: !info.voices.includes(lang), onchange: e => {
        e.target.checked ? (chosen.speak[lang] = "", chosen.translate.add(lang)) : delete chosen.speak[lang];
        fillTargets(); }}), " vorlesen"));
    if (reads) rows.push(make("select", {ariaLabel: `Ausgabegerät für ${NAMES[lang]}`,
      onchange: e => { chosen.speak[lang] = e.target.value; store(); }}, ...outputs(lang)));
  }
  $("targets").replaceChildren(...rows);
  $("speak-hint").hidden = !Object.values(chosen.speak).some(d => d !== "none");
  store();
}
function current() {
  const possible = info.languages[$("translator").value]?.[$("language").value] || [];
  const mic = $("source").value;
  return {
    mode: document.querySelector("input[name=mode]:checked").value, language: $("language").value,
    translate: possible.filter(l => chosen.translate.has(l)),
    speak: Object.fromEntries(Object.entries(chosen.speak).filter(([l]) => possible.includes(l))),
    translator: $("translator").value, device: $("device").value,
    mic: mic === "file" || mic === "" ? null : Number(mic),
    project: $("project").value.trim(), save: [...document.querySelectorAll("input[name=save]:checked")].map(x => x.value),
  };
}
const store = () => localStorage.setItem("settings", JSON.stringify(current()));

async function loadDevices() {
  const answer = await api("/api/devices");
  devices = answer.devices;
  if (answer.error) notify(answer.error);
  const wanted = $("source").value || (saved.mic == null ? "" : String(saved.mic));
  $("source").replaceChildren(make("option", {value: ""}, "Mikrofon (Standard)"),
    ...devices.filter(d => d.inputs > 0).map(d => make("option", {value: String(d.id)}, d.name)),
    make("option", {value: "file"}, "Audiodatei …"));
  $("source").value = [...$("source").options].some(o => o.value === wanted) ? wanted : "";
  fillTargets();
}

$("start").onclick = guard(async () => {
  if (page.state !== "stopped") return api("/api/stop", {method: "POST"});
  const settings = current();
  if ($("source").value === "file") {
    if (!upload) throw new Error("Bitte zuerst eine Audiodatei wählen.");
    settings.upload = upload;
  }
  $("start").disabled = true;
  try { await api("/api/start", {method: "POST", json: settings}); } finally { $("start").disabled = false; }
});
$("source").onchange = () => { $("file-row").hidden = $("source").value !== "file"; store(); };
$("file").onchange = guard(async () => {
  upload = null;
  const file = $("file").files[0];
  if (!file) return;
  $("file-info").textContent = "Wird übernommen …";
  const body = new FormData();
  body.append("file", file);
  try {
    const got = await api("/api/upload", {method: "POST", body});
    upload = got.id;
    $("file-info").textContent = `${Math.floor(got.duration / 60)} min ${Math.round(got.duration % 60)} s, wird in Echtzeit abgespielt`;
  } catch (e) { $("file-info").textContent = ""; throw e; }
});
$("language").onchange = $("translator").onchange = fillTargets;
$("device").onchange = store;
document.querySelectorAll("input[name=mode]").forEach(r => r.onchange = store);
$("save-lang").onchange = links;
$("to-end").onclick = toEnd;
$("scroll").onscroll = () => { if (nearEnd()) $("to-end").hidden = true; };
$("quit").onclick = guard(async () => {
  if (page.state !== "stopped" && !confirm("Es läuft noch eine Aufnahme. Trotzdem beenden?")) return;
  await api("/api/quit", {method: "POST"});
  ended = true;
  document.body.replaceChildren(make("p", {id: "ended"}, "LiveTranslate ist beendet. Dieses Fenster kann geschlossen werden."));
});
$("settings").onsubmit = e => e.preventDefault();

// ---------------------------------------------------------------- Glossar
let glossary = [], columns = ["en", "es"];
function drawGlossary() {
  const field = (row, key, value, label) => make("td", {}, make("input", {value, ariaLabel: label, oninput: e => { row[key] = e.target.value; }}));
  $("glossary-head").replaceChildren(...["Begriff", "Hörvarianten", ...columns.map(c => NAMES[c] || c), ""].map(t => make("th", {}, t)));
  $("glossary-rows").replaceChildren(...glossary.map(row => make("tr", {}, field(row, "term", row.term, "Begriff"),
    field(row, "heard", row.heard, "Hörvarianten"), ...columns.map(c => field(row, c, row[c] || "", NAMES[c] || c)),
    make("td", {}, make("button", {type: "button", ariaLabel: `${row.term || "Zeile"} löschen`,
      onclick: () => { glossary = glossary.filter(x => x !== row); drawGlossary(); }}, "✕")))));
}
function takeGlossary(rows) {
  columns = [...new Set([...current().translate, ...rows.flatMap(r => Object.keys(r.translations)), "en", "es"])];
  glossary = rows.map(r => ({term: r.term, heard: r.heard.join(" | "), ...r.translations}));
  $("glossary-count").textContent = rows.length ? `(${rows.length})` : "";
}
$("open-glossary").onclick = guard(async () => {
  takeGlossary(await api("/api/glossary"));
  if (!glossary.length) glossary.push({term: "", heard: ""});
  $("glossary-error").textContent = "";
  drawGlossary();
  $("glossary").showModal();
});
$("glossary-add").onclick = () => {
  glossary.push({term: "", heard: ""});
  drawGlossary();
  $("glossary-rows").lastChild.querySelector("input").focus();
};
$("glossary-cancel").onclick = () => $("glossary").close();
$("glossary-save").onclick = async () => {
  const rows = glossary.filter(r => r.term.trim() || r.heard.trim()).map(r => ({term: r.term, heard: r.heard.split("|"),
    translations: Object.fromEntries(columns.map(c => [c, r[c] || ""]))}));
  try { takeGlossary(await api("/api/glossary", {method: "PUT", json: rows})); $("glossary").close(); }
  catch (e) { $("glossary-error").textContent = e.message; }
};
$("glossary-import").onchange = async e => {
  try {
    takeGlossary(await api("/api/glossary.csv", {method: "POST", body: await e.target.files[0].arrayBuffer()}));
    $("glossary-error").textContent = "";
    drawGlossary();
  } catch (error) { $("glossary-error").textContent = error.message; }
  e.target.value = "";
};

// ---------------------------------------------------------------- Profile
let profiles = {};
/** Einstellungen in die Seite eintragen. Was fehlt, bleibt, wie es ist. */
function apply(s) {
  if (s.mode) document.querySelector(`input[name=mode][value=${CSS.escape(s.mode)}]`)?.click();
  if (s.translator) $("translator").value = s.translator;
  if (s.device) $("device").value = s.device;
  if (s.language) $("language").value = s.language;
  if (s.translate) chosen.translate = new Set(s.translate);
  if (s.speak) chosen.speak = {...s.speak};
  if ("mic" in s && $("source").value !== "file") $("source").value = s.mic == null ? "" : String(s.mic);
  if ($("source").selectedIndex < 0) $("source").value = "";          // dieses Mikrofon gibt es gerade nicht
  if (s.project !== undefined) $("project").value = s.project;
  if (s.save) document.querySelectorAll("input[name=save]").forEach(x => { x.checked = s.save.includes(x.value); });
  $("save-parts").hidden = !$("project").value.trim();
}
function takeProfiles(list, selected = "") {
  profiles = list;
  $("profile").replaceChildren(make("option", {value: ""}, Object.keys(list).length ? "auswählen …" : "noch keins gespeichert"),
    ...Object.keys(list).map(n => make("option", {value: n, selected: n === selected}, n)));
  $("profile-delete").hidden = !$("profile").value;
}
$("profile").onchange = guard(async () => {
  const p = profiles[$("profile").value];
  $("profile-delete").hidden = !p;
  if (!p) return;
  apply(p);
  fillTargets();
  for (const x of p.plugins ? plugins : []) {
    const on = p.plugins.includes(x.name);
    if (on !== x.running) await api(`/api/plugins/${x.name}`, {method: "POST", json: {on}});
  }
});
$("profile-save").onclick = () => {
  $("profile-name").value = $("profile").value;
  $("profile-error").textContent = "";
  $("profile-dialog").showModal();
};
$("profile-cancel").onclick = () => $("profile-dialog").close();
$("profile-ok").onclick = async () => {
  const name = $("profile-name").value.trim();
  try {
    if (!name) throw new Error("Bitte einen Namen eingeben.");
    takeProfiles(await api(`/api/profiles/${encodeURIComponent(name)}`, {method: "PUT",
      json: {...current(), plugins: plugins.filter(p => p.running).map(p => p.name)}}), name);
    $("profile-dialog").close();
  } catch (e) { $("profile-error").textContent = e.message; }
};
$("profile-name").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); $("profile-ok").click(); } };
$("profile-delete").onclick = guard(async () => {
  const name = $("profile").value;
  if (confirm(`Profil „${name}“ löschen?`)) takeProfiles(await api(`/api/profiles/${encodeURIComponent(name)}`, {method: "DELETE"}));
});
$("project").oninput = () => { $("save-parts").hidden = !$("project").value.trim(); store(); };
document.querySelectorAll("input[name=save]").forEach(x => { x.onchange = store; });

// ---------------------------------------------------------------- Plugins
let plugins = [];
function renderPlugins(list) {
  plugins = list;
  $("plugins").replaceChildren(...list.map(p => {
    const box = make("div", {}, make("h2", {}, make("label", {}, make("input", {type: "checkbox", checked: p.running,
      onchange: guard(async e => {
        e.target.disabled = true;
        try { await api(`/api/plugins/${p.name}`, {method: "POST", json: {on: e.target.checked}}); }
        catch (error) { e.target.checked = !e.target.checked; throw error; }
        finally { e.target.disabled = false; }
      })}), ` ${p.title}`)), make("span", {className: "hint"}, p.hint));
    for (const link of p.info?.links || []) box.append(make("div", {}, make("a", {href: link.url, target: "_blank", rel: "noopener"}, link.title)));
    if (p.info?.qr) box.append(make("img", {src: p.info.qr, alt: "QR-Code zur Zuhörerseite"}));
    return box;
  }));
}

// ---------------------------------------------------------------- Anfang
apply(saved);
load().catch(e => { $("status-text").textContent = e.message; retry(1500); });
guard(loadDevices)();
guard(async () => takeGlossary(await api("/api/glossary")))();
guard(async () => takeProfiles(await api("/api/profiles")))();
api("/api/plugins").then(renderPlugins).catch(() => {});

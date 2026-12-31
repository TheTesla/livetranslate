// Songseite. Texte kommen nur über textContent in die Seite.
const $ = id => document.getElementById(id), BASE = "/plugins/songs/api/";
const show = new URLSearchParams(location.search).has("anzeige");
const settings = {view: "scroll", size: 3, mic: "", ...JSON.parse(localStorage.getItem("songs") || "{}")};
let state = {songs: [], song: null, line: 0, auto: true}, last = 0, editing = null;

async function api(path, method, body, base = BASE) {
  let r;
  try { r = await fetch(base + path, {method, headers: {"content-type": "application/json"}, body: body === undefined ? undefined : JSON.stringify(body)}); }
  catch { throw new Error("LiveTranslate antwortet nicht. Läuft das Programm noch?"); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `Fehler ${r.status}`);
  return data;
}
const tell = text => { $("status").textContent = text; };
const guard = fn => async (...a) => { try { await fn(...a); } catch (e) { tell(e.message); } };
const texts = () => state.songs.map(s => s.text);

// ---------------------------------------------------------------- Anzeige
function drawSong() {
  const nodes = [];
  let k = 0;
  if (state.song) nodes.push(Object.assign(document.createElement("div"), {className: "title", textContent: state.song.title}));
  for (const s of state.song?.stanzas || []) {
    const section = document.createElement("section");
    section.lang = s.lang;
    for (const text of s.lines) {
      const p = document.createElement("p"), line = k++;
      p.textContent = text;
      if (!show) p.onclick = guard(() => api("move", "POST", {to: line}));
      section.append(p);
    }
    nodes.push(section);
  }
  $("text").replaceChildren(...nodes);
  place(false);
}
function place(smooth = true) {
  const lines = $("text").querySelectorAll("section p"), now = lines[state.line];
  lines.forEach(p => p.classList.toggle("now", p === now));
  $("text").querySelectorAll("section").forEach(s => s.classList.toggle("now", s.contains(now)));
  if (now && settings.view === "scroll") {
    const quiet = !smooth || matchMedia("(prefers-reduced-motion: reduce)").matches;
    const stage = $("stage"), top = now.getBoundingClientRect().top - stage.getBoundingClientRect().top + stage.scrollTop;
    stage.scrollTo({top: top - stage.clientHeight * 0.38, behavior: quiet ? "auto" : "smooth"});
  }
  for (const id of ["back", "forward", "auto", "close"]) $(id).disabled = !state.song;
  $("auto").textContent = state.auto ? "Automatik an" : "Automatik aus";
  $("auto").setAttribute("aria-pressed", state.auto);
  tell(state.status || "");
}
function drawSettings() {
  document.body.className = `${settings.view} ${show ? "show" : ""}`;
  document.documentElement.style.setProperty("--size", `${settings.size}rem`);
  document.querySelector(`input[name=view][value=${settings.view}]`).checked = true;
  $("size").value = settings.size;
}
function store() { localStorage.setItem("songs", JSON.stringify(settings)); drawSettings(); place(false); }
addEventListener("storage", e => { if (e.key === "songs") { Object.assign(settings, JSON.parse(e.newValue)); drawSettings(); place(false); } });

function drawList() {
  $("none").hidden = state.songs.length > 0;
  $("songs").replaceChildren(...state.songs.map((s, i) => {
    const li = document.createElement("li");
    const button = (text, label, click, off) => {
      const b = Object.assign(document.createElement("button"), {textContent: text, onclick: click, disabled: !!off});
      if (label) b.ariaLabel = b.title = label;
      return b;
    };
    const open = button(`${i + 1}. ${s.title}`, "", guard(() => choose(i)));
    open.setAttribute("aria-current", i === state.selected);
    li.append(open, button("↑", `${s.title} nach oben`, guard(() => {
      const t = texts(); [t[i - 1], t[i]] = [t[i], t[i - 1]]; return save(t);
    }), i === 0), button("✎", `${s.title} bearbeiten`, () => edit(i)));
    return li;
  }));
}
const choose = i => api("select", "POST", {song: i, mic: settings.mic === "" ? null : Number(settings.mic)});
async function save(list) { state = {...state, ...await api("songs", "PUT", list)}; drawList(); }

// ---------------------------------------------------------------- Bearbeiten
function edit(i) {
  editing = i;
  $("source").value = i === null ? "" : state.songs[i].text;
  $("problem").textContent = "";
  $("remove").hidden = i === null;
  $("editor").showModal();
}
const commit = change => async () => {
  const list = texts();
  change(list);
  try { await save(list); $("editor").close(); } catch (e) { $("problem").textContent = e.message; }
};
$("save").onclick = commit(list => { editing === null ? list.push($("source").value) : list[editing] = $("source").value; });
$("remove").onclick = commit(list => list.splice(editing, 1));
$("cancel").onclick = () => $("editor").close();
$("new").onclick = () => edit(null);
$("files").onchange = guard(async e => {
  const added = [];
  for (const f of e.target.files) {
    const bytes = await f.arrayBuffer();
    try { added.push(new TextDecoder("utf-8", {fatal: true}).decode(bytes)); }
    catch { added.push(new TextDecoder("windows-1252").decode(bytes)); }
  }
  e.target.value = "";
  await save([...texts(), ...added]);
});

// ---------------------------------------------------------------- Bedienen
$("back").onclick = guard(() => api("move", "POST", {lines: -1}));
$("forward").onclick = guard(() => api("move", "POST", {lines: 1}));
$("auto").onclick = guard(() => api("auto", "POST", {on: !state.auto}));
$("close").onclick = guard(() => api("select", "POST", {song: null}));
document.querySelectorAll("input[name=view]").forEach(r => r.onchange = () => { settings.view = r.value; store(); });
$("size").oninput = e => { settings.size = Number(e.target.value); store(); };
$("mic").onchange = e => { settings.mic = e.target.value; store(); };
addEventListener("keydown", e => {
  if (!state.song || $("editor").open || e.target.matches("input, select, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
  const lines = {ArrowDown: 1, ArrowRight: 1, PageDown: 1, ArrowUp: -1, ArrowLeft: -1, PageUp: -1}[e.key];
  if (lines) { e.preventDefault(); guard(() => api("move", "POST", {lines}))(); }
  else if (e.key === "a") guard(() => api("auto", "POST", {on: !state.auto}))();
  else if (e.key === "f" && show) document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
});
$("stage").ondblclick = () => { if (show) document.documentElement.requestFullscreen(); };

// ---------------------------------------------------------------- Verbindung
async function load() {
  state = await api("state");
  last = state.last;
  drawList();
  drawSong();
}
async function connect() {
  try { await load(); } catch (e) { tell(e.message); return setTimeout(connect, 1500); }
  const ws = new WebSocket(`ws://${location.host}/plugins/songs/ws?after=${last}`);
  ws.onmessage = async m => {
    const e = JSON.parse(m.data);
    if (e.kind === "reload") return ws.close();
    last = e.id;
    if (e.kind === "song") await load().catch(() => ws.close());
    if (e.kind === "place") { Object.assign(state, e.data); place(); }
  };
  ws.onclose = () => { tell("Keine Verbindung zum Programm"); setTimeout(connect, 1500); };
}
drawSettings();
connect();
if (!show) guard(async () => {
  const {devices} = await api("devices", "GET", undefined, "/api/");
  $("mic").replaceChildren(new Option("Standard", ""), ...devices.filter(d => d.inputs > 0).map(d => new Option(d.name, d.id)));
  $("mic").value = [...$("mic").options].some(o => o.value === String(settings.mic)) ? settings.mic : "";
})();

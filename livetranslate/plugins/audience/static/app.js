// Zuhörerseite: lesen und hören. Texte kommen nur über textContent in die Seite.
const $ = id => document.getElementById(id);
const NAMES = {de: "Deutsch", en: "English", es: "Español", fr: "Français", it: "Italiano", auto: "Original"};
const TEXTS = {
  de: {on: "Ton an", off: "Ton aus", wait: "Der Text erscheint hier, sobald gesprochen wird.", lost: "Keine Verbindung …"},
  en: {on: "Sound on", off: "Sound off", wait: "The text appears here as soon as someone speaks.", lost: "No connection …"},
  es: {on: "Activar sonido", off: "Quitar sonido", wait: "El texto aparece aquí en cuanto alguien hable.", lost: "Sin conexión …"},
  fr: {on: "Activer le son", off: "Couper le son", wait: "Le texte apparaît ici dès que quelqu'un parle.", lost: "Pas de connexion …"},
  it: {on: "Attiva audio", off: "Disattiva audio", wait: "Il testo appare qui appena qualcuno parla.", lost: "Nessuna connessione …"},
};
const mine = navigator.languages.map(l => l.slice(0, 2));
let lang = localStorage.getItem("lang"), info = {languages: [], spoken: []}, socket = null, listening = false, queue = [];
const player = $("player");
const say = key => (TEXTS[lang] || TEXTS.en)[key];

const atEnd = () => document.documentElement.scrollHeight - scrollY - innerHeight < 140;
const toEnd = () => { scrollTo(0, document.documentElement.scrollHeight); $("to-end").hidden = true; };

function show(line, text) {
  const follow = atEnd();
  let p = $(`line-${line}`);
  if (!p) { p = document.createElement("p"); p.id = `line-${line}`; $("lines").append(p); }
  p.textContent = text;
  $("waiting").textContent = "";
  follow ? toEnd() : $("to-end").hidden = false;
}
function draw() {
  document.documentElement.lang = lang;
  $("languages").replaceChildren(...info.languages.map(l => {
    const b = document.createElement("button");
    b.textContent = NAMES[l] || l; b.lang = l;
    b.setAttribute("aria-pressed", l === lang);
    b.onclick = () => { lang = l; localStorage.setItem("lang", l); silence(); load(); };
    return b;
  }));
  $("sound").hidden = !info.spoken.includes(lang);
  $("sound").textContent = listening ? say("off") : say("on");
  $("sound").setAttribute("aria-pressed", listening);
}

// ---------------------------------------------------------------- Ton: Satz für Satz, nie überlappend
function next() {
  document.querySelector(".playing")?.classList.remove("playing");
  const item = queue.shift();
  if (!item || !listening) { player.dataset.busy = ""; return; }
  player.dataset.busy = "1";
  player.src = item.url;
  player.playbackRate = queue.length > 2 ? 1.25 : queue.length > 0 ? 1.12 : 1;
  $(`line-${item.line}`)?.classList.add("playing");
  player.play().catch(next);
}
player.onended = player.onerror = next;
function silence() { queue = []; player.pause(); player.removeAttribute("src"); player.dataset.busy = ""; }
$("sound").onclick = () => {
  listening = !listening;
  if (listening) {        // Browser erlauben Ton erst nach einem Tippen: hier einmal freischalten
    player.src = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";
    player.play().catch(() => {});
    player.dataset.busy = "";
  } else silence();
  draw();
};

// ---------------------------------------------------------------- Verbindung
async function load() {
  if (socket) { socket.onclose = null; socket.close(); socket = null; }
  try {
    let data = await (await fetch(`/text?lang=${encodeURIComponent(lang || "")}`)).json();
    if (data.languages.length && !data.languages.includes(lang)) {
      lang = mine.find(l => data.languages.includes(l)) || data.languages[1] || data.languages[0];
      data = await (await fetch(`/text?lang=${lang}`)).json();
    }
    lang ||= mine.find(l => TEXTS[l]) || "en";
    info = data;
  } catch { $("waiting").textContent = say("lost"); return setTimeout(load, 2000); }
  $("source-url").href = info.source_url;
  $("lines").replaceChildren();
  $("waiting").textContent = say("wait");
  draw();
  info.lines.forEach(x => show(x.line, x.text));
  toEnd();
  const ws = socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?lang=${lang}&after=${info.last}`);
  ws.onmessage = m => {
    const e = JSON.parse(m.data);
    if (e.kind === "reload" || e.kind === "reset") { silence(); return load(); }
    if (e.kind === "line") show(e.data.line, e.data.text);
    if (e.kind === "audio" && listening) { queue.push(e.data); if (!player.dataset.busy) next(); }
  };
  ws.onclose = () => setTimeout(load, 1500);
}
addEventListener("visibilitychange", () => { if (!document.hidden && socket?.readyState > 1) load(); });
addEventListener("scroll", () => { if (atEnd()) $("to-end").hidden = true; });
$("to-end").onclick = toEnd;
load();

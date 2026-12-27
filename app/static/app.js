// VieNeu TTS Studio — one page, no framework. Talks to the same FastAPI:
// /v1/voices, /v1/audio/speech (batch + SSE), /v1/voices/train*, /v1/config,
// /v1/activity.
"use strict";

const $ = (id) => document.getElementById(id);
const apiKey = () => $("api-key").value.trim();
const headers = () => {
  const h = { "Content-Type": "application/json" };
  if (apiKey()) h["X-Api-Key"] = apiKey();
  return h;
};

let audioCtx = null;
let streamStop = null;

// -- voices -------------------------------------------------------------------
async function loadVoices() {
  const res = await fetch("/v1/voices", { headers: headers() });
  const data = (await res.json()).data || [];
  const list = $("voice-list");
  const select = $("synth-voice");
  list.innerHTML = "";
  select.innerHTML = "";
  for (const voice of data) {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = `${voice.name} (${voice.kind})`;
    const play = document.createElement("button");
    play.textContent = "Nghe";
    play.onclick = () => preview(voice.id);
    li.append(name, play);
    list.append(li);
    const opt = document.createElement("option");
    opt.value = voice.id;
    opt.textContent = voice.name;
    select.append(opt);
  }
  $("status").textContent = `${data.length} giọng sẵn sàng`;
}

async function preview(voiceId) {
  const res = await fetch("/v1/audio/speech", {
    method: "POST",
    headers: headers(),
    body: JSON.stringify({ input: "Xin chào.", voice: voiceId, response_format: "wav" }),
  });
  const blob = await res.blob();
  const player = $("preview");
  player.src = URL.createObjectURL(blob);
  player.hidden = false;
  player.play();
}

// -- synthesis -----------------------------------------------------------------
$("synth-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = {
    input: $("synth-text").value,
    voice: $("synth-voice").value,
    speed: parseFloat($("synth-speed").value) || 1,
    response_format: $("synth-format").value,
  };
  if ($("synth-stream").checked) {
    body.stream = true;
    body.stream_format = "sse";
    streamSynth(body);
  } else {
    batchSynth(body);
  }
});

async function batchSynth(body) {
  const res = await fetch("/v1/audio/speech", {
    method: "POST",
    headers: headers(),
    body: JSON.stringify(body),
  });
  if (!res.ok) return showError(await res.text());
  const blob = await res.blob();
  const player = $("player");
  player.src = URL.createObjectURL(blob);
  player.hidden = false;
  $("synth-info").textContent = `${res.headers.get("X-Cache") || ""} ${blob.size} bytes`;
}

// SSE streaming: decode base64 PCM16 deltas and play them as they arrive.
async function streamSynth(body) {
  const res = await fetch("/v1/audio/speech", {
    method: "POST",
    headers: headers(),
    body: JSON.stringify(body),
  });
  if (!res.ok) return showError(await res.text());
  audioCtx = audioCtx || new AudioContext();
  await audioCtx.resume();
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let nextTime = 0;
  let bytes = 0;
  $("synth-stop").hidden = false;
  streamStop = () => reader.cancel();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index;
    while ((index = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, index);
      buffer = buffer.slice(index + 2);
      const line = block.split("\n").find((l) => l.startsWith("data: {"));
      if (!line) continue;
      const event = JSON.parse(line.slice(6));
      if (event.type !== "speech.audio.delta") continue;
      bytes += playPcm(base64ToBytes(event.audio));
      nextTime = Math.max(nextTime, audioCtx.currentTime + 0.05);
    }
  }
  $("synth-stop").hidden = true;
  $("synth-info").textContent = `streamed ${bytes} bytes`;
}

function playPcm(bytes) {
  const samples = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length >> 1);
  const buffer = audioCtx.createBuffer(1, samples.length, 48000);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
  const source = audioCtx.createBufferSource();
  source.buffer = buffer;
  source.connect(audioCtx.destination);
  source.start();
  return bytes.length;
}

function base64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

$("synth-stop").addEventListener("click", () => streamStop && streamStop());

function showError(text) {
  $("synth-info").textContent = text;
}

// -- training --------------------------------------------------------------------
$("train-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData();
  form.append("name", $("train-name").value);
  const files = $("train-files").files;
  const texts = $("train-texts").value.split("\n").filter((t) => t.trim());
  for (let i = 0; i < files.length; i++) {
    form.append("files", files[i]);
    form.append(`text_${i}`, texts[i] || "");
  }
  const res = await fetch("/v1/voices/train", {
    method: "POST",
    headers: apiKey() ? { "X-Api-Key": apiKey() } : {},
    body: form,
  });
  const job = await res.json();
  if (!res.ok) return ($("train-status").textContent = job.error?.message || res.statusText);
  pollJob(job.id);
});

async function pollJob(id) {
  for (let tick = 0; tick < 600; tick++) {
    const res = await fetch(`/v1/voices/train/${id}`, { headers: headers() });
    const job = await res.json();
    $("train-status").textContent = `${job.name}: ${job.state}${job.reason ? ` (${job.reason})` : ""}`;
    if (job.state === "ready" || job.state === "failed") {
      if (job.state === "ready") loadVoices();
      return;
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
}

// -- config ------------------------------------------------------------------------
async function loadConfig() {
  const res = await fetch("/v1/config", { headers: headers() });
  if (!res.ok) return;
  const config = await res.json();
  const form = $("config-form");
  for (const name of [
    "chunk_target_phonemes",
    "max_inflight_requests",
    "speed_max",
    "train_wer_max",
  ]) {
    if (form.elements[name]) form.elements[name].value = config[name];
  }
}

$("config-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const updates = {};
  for (const name of [
    "chunk_target_phonemes",
    "max_inflight_requests",
    "speed_max",
    "train_wer_max",
  ]) {
    const value = $("config-form").elements[name].value;
    if (value !== "") updates[name] = value;
  }
  const res = await fetch("/v1/config", {
    method: "PATCH",
    headers: headers(),
    body: JSON.stringify(updates),
  });
  $("config-status").textContent = res.ok ? "đã lưu" : (await res.json()).error?.message;
});

// -- activity ------------------------------------------------------------------------
async function loadActivity() {
  const res = await fetch("/v1/activity", { headers: headers() });
  if (!res.ok) return;
  const events = (await res.json()).events || [];
  $("activity").textContent = events
    .slice(-12)
    .reverse()
    .map((e) =>
      e.kind === "train"
        ? `${e.name}: ${e.state}`
        : `${e.method} ${e.path} ${e.status} ${e.latency_ms}ms`
    )
    .join("\n");
}

loadVoices().catch((e) => ($("status").textContent = String(e)));
loadConfig();
loadActivity();
setInterval(loadActivity, 5000);

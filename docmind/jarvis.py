"""Jarvis: hands-free voice conversation, as a full-screen view or a small floating bar.

The browser does the listening: it measures the microphone, starts a clip when you begin to talk and ends
it after a short pause, then sends the clip (16 kHz WAV) to Python. Python transcribes it with Whisper,
answers from the documents and sends back what to show and say. The browser reads the answer aloud with
its own speech voice and listens again; talking while it speaks stops it.
"""
import base64
import binascii
import re

import streamlit as st

MAX_CLIP_BYTES = 2_000_000  # about a minute of 16 kHz mono WAV; the browser stops a clip at 25 seconds


STOP_WORDS = {"stop", "stop it", "stop talking", "stop please", "please stop", "ok stop", "okay stop", "stop stop",
              "be quiet", "quiet", "shut up", "enough", "that's enough", "thats enough", "that is enough",
              "cancel", "never mind", "nevermind", "pause", "hold on", "wait", "thank you stop", "thanks stop"}


def is_stop_command(text: str) -> bool:
    """True when the user only said 'stop' (or a short way of saying it), not a new question."""
    words = " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())
    return words in STOP_WORDS or (words.startswith("stop") and len(words.split()) <= 3)


def clip_from_event(event) -> bytes:
    """The WAV bytes the browser sent ({'id': ..., 'wav': base64}). b'' when the event isn't a usable clip."""
    if not isinstance(event, dict) or not isinstance(event.get("wav"), str):
        return b""
    try:
        audio = base64.b64decode(event["wav"], validate=True)
    except (binascii.Error, ValueError):
        return b""
    if len(audio) > MAX_CLIP_BYTES or audio[:4] != b"RIFF":
        return b""
    return audio


ROBOT = """<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"
 stroke-linejoin="round" aria-hidden="true"><path d="M16 4v4"/><circle class="tip" cx="16" cy="3.4" r="1.4"/>
<rect x="6" y="8" width="20" height="16" rx="5"/><path d="M3.5 14v5M28.5 14v5"/><circle class="eye" cx="12" cy="15.5" r="2"/>
<circle class="eye" cx="20" cy="15.5" r="2"/><path d="M13 20.5h6"/><path d="M11 24v3h10v-3"/></svg>"""

HTML = f"""
<div class="jv" data-mini="0" data-state="listening">
  <section class="full" role="dialog" aria-modal="true" aria-label="Voice conversation with DocMind">
    <header>
      <span class="name">DocMind</span>
      <button type="button" class="ib minimise" aria-label="Minimise voice, keep talking while you use the chat">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 14h6v6M20 10h-6V4M14 10l7-7M3 21l7-7"/></svg></button>
      <button type="button" class="ib end" aria-label="End voice conversation">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
    </header>
    <div class="middle">
      <div class="ring" aria-hidden="true"><div class="bars"></div><span class="arc"></span><span class="robot">{ROBOT}</span></div>
      <p class="label" role="status">Listening</p>
      <div class="line" aria-live="polite"><p class="text">Ask anything about your files.</p><p class="sub"></p></div>
    </div>
    <footer>
      <div class="controls">
        <button type="button" class="mute" aria-label="Mute microphone" aria-pressed="false">
          <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/><path class="slash" d="M4 4l16 16"/></svg></button>
        <button type="button" class="primary">Done talking</button>
        <button type="button" class="endtext">End</button>
      </div>
      <p class="note">Answers only from the files ticked in this chat · start talking any time to interrupt</p>
    </footer>
  </section>
  <section class="mini" aria-label="Voice conversation, minimised">
    <div class="mring" aria-hidden="true"><div class="mbars"></div><span class="robot">{ROBOT}</span></div>
    <div class="mtext"><p class="mlabel" role="status">Listening</p><p class="mline">Ask anything about your files.</p></div>
    <button type="button" class="ib mstop" aria-label="Stop speaking" hidden>
      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2" class="fill"/></svg></button>
    <button type="button" class="ib expand" aria-label="Open voice full screen">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button>
    <button type="button" class="ib end" aria-label="End voice conversation">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
  </section>
</div>
"""

CSS = """
.jv { --bg: #070b12; --ink: #e8f1f8; --muted: #8c9db0; --dim: #4f6175; --line: #26354a; --ring: #5fd4f4;
  font-family: 'Red Hat Text', system-ui, sans-serif; color: var(--ink); }
.jv button { font-family: inherit; cursor: pointer; }
.jv :focus-visible { outline: 2px solid var(--ring); outline-offset: 3px; }
.jv svg { width: 20px; height: 20px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.jv .fill { fill: currentColor; stroke: none; }
.full { position: fixed; inset: 0; z-index: 999990; background: var(--bg); display: flex; flex-direction: column;
  align-items: center; padding: 28px 32px 32px; box-sizing: border-box; }
.jv[data-mini="1"] .full { display: none; }
header { width: 100%; display: flex; align-items: center; gap: 4px; }
.name { font-family: Saira, system-ui, sans-serif; font-weight: 500; font-size: 18px; color: var(--muted); margin-right: auto; }
.ib { width: 44px; height: 44px; border: 0; border-radius: 50%; background: transparent; color: var(--muted);
  display: inline-flex; align-items: center; justify-content: center; }
.ib:hover { color: var(--ink); background: rgba(255, 255, 255, 0.06); }
.middle { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; align-items: center; width: 100%; padding-top: 2vh; }
.ring { position: relative; width: 240px; height: 240px; flex: none; }
.bar { position: absolute; left: 119px; top: 0; width: 2px; height: 120px; transform-origin: 1px 120px; }
.bar i { position: absolute; left: 0; bottom: 78px; width: 2px; border-radius: 1px; background: var(--ring);
  transform-origin: 50% 100%; transition: transform 90ms linear; }
.jv[data-state="listening"] .bar i, .jv[data-state="recording"] .bar i { background: var(--ink); }
.jv[data-state="speaking"] .bar i { animation: jvpulse 0.9s ease-in-out infinite alternate; }
.arc { position: absolute; left: 30px; top: 30px; width: 180px; height: 180px; box-sizing: border-box; border-radius: 50%;
  border: 2px solid transparent; border-top-color: var(--ring); display: none; animation: jvspin 1.6s linear infinite; }
.jv[data-state="thinking"] .arc { display: block; }
.ring .robot { position: absolute; left: 88px; top: 86px; width: 64px; height: 64px; display: flex; align-items: center;
  justify-content: center; color: var(--ink); }
.ring .robot svg { width: 58px; height: 58px; stroke-width: 1.6; }
.robot .eye, .robot .tip { fill: var(--ring); stroke: none; }
.label { margin: 24px 0 12px; font-size: 13px; color: var(--ring); flex: none; }
.line { position: relative; width: 100%; max-width: 780px; flex: 1 1 auto; min-height: 0; overflow-y: auto; text-align: center;
  padding: 8px 16px 32px; box-sizing: border-box; scrollbar-width: thin; scrollbar-color: var(--line) transparent; overscroll-behavior: contain;
  -webkit-mask-image: linear-gradient(transparent, #000 16px, #000 calc(100% - 28px), transparent);
  mask-image: linear-gradient(transparent, #000 16px, #000 calc(100% - 28px), transparent); }
.text { margin: 0; font-family: Saira, system-ui, sans-serif; font-size: 30px; line-height: 1.4; }
.text .later { color: var(--dim); }
.text .s { border-radius: 8px; padding: 1px 4px; -webkit-box-decoration-break: clone; box-decoration-break: clone;
  transition: color 0.2s ease, background-color 0.2s ease; }
.text .s.done { color: var(--muted); }
.text .s.now { color: var(--ink); background: color-mix(in srgb, var(--ring) 20%, transparent); }
.text .s.later { color: var(--dim); }
.text .w { opacity: 0.15; transition: opacity 0.25s ease; }
.text .w.on { opacity: 1; }
.sub { margin: 12px 0 0; font-size: 13px; color: var(--muted); }
footer { flex: none; display: flex; flex-direction: column; align-items: center; padding-top: 12px; }
.controls { display: flex; align-items: center; gap: 14px; }
.mute { width: 52px; height: 52px; border: 1px solid var(--line); border-radius: 50%; background: transparent; color: var(--ink);
  display: inline-flex; align-items: center; justify-content: center; }
.mute .slash { display: none; }
.mute[aria-pressed="true"] { background: var(--ink); color: var(--bg); }
.mute[aria-pressed="true"] .slash { display: inline; }
.primary { height: 52px; min-width: 190px; border: 0; border-radius: 26px; background: var(--ink); color: var(--bg);
  padding: 0 24px; font-weight: 500; font-size: 16px; }
.primary:disabled { opacity: 0.45; cursor: default; }
.endtext { height: 52px; border: 0; background: transparent; color: var(--muted); padding: 0 12px; font-size: 15px; }
.endtext:hover { color: var(--ink); }
.note { margin: 18px 0 0; font-size: 12px; color: var(--muted); text-align: center; }
.mini { display: none; position: fixed; right: 24px; bottom: 128px; z-index: 999990; width: 500px; max-width: calc(100vw - 32px);
  box-sizing: border-box; background: var(--bg); border: 1px solid var(--line); border-radius: 22px; padding: 12px 12px 12px 14px;
  align-items: center; gap: 10px; box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25); }
.jv[data-mini="1"] .mini { display: flex; }
.mring { position: relative; width: 60px; height: 60px; flex-shrink: 0; }
.mbar { position: absolute; left: 29px; top: 0; width: 2px; height: 30px; transform-origin: 1px 30px; }
.mbar i { position: absolute; left: 0; bottom: 20px; width: 2px; border-radius: 1px; background: var(--ring); transform-origin: 50% 100%;
  transition: transform 90ms linear; }
.jv[data-state="speaking"] .mbar i { animation: jvpulse 0.9s ease-in-out infinite alternate; }
.mring .robot { position: absolute; left: 17px; top: 17px; width: 26px; height: 26px; color: var(--ink); }
.mring .robot svg { width: 26px; height: 26px; stroke-width: 2; }
.mtext { flex: 1; min-width: 0; }
.mlabel { margin: 0; font-size: 12px; color: var(--ring); }
.mline { margin: 2px 0 0; font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mstop { background: var(--ink); color: var(--bg); }
.mstop:hover { background: var(--ink); color: var(--bg); }
.mstop[hidden] { display: none; }
@keyframes jvpulse { 0% { transform: scaleY(0.3); } 100% { transform: scaleY(1); } }
@keyframes jvspin { to { transform: rotate(360deg); } }
@media (max-width: 640px) { .text { font-size: 22px; } .ring { transform: scale(0.8); } .primary { min-width: 0; } }
@media (prefers-reduced-motion: reduce) {
  .jv[data-state="speaking"] .bar i, .jv[data-state="speaking"] .mbar i, .arc { animation: none; }
  .text .w { transition: none; }
}
"""

JS = r"""
const FRAME = 2048            // samples per analysis step (about 43 ms at 48 kHz)
const RATE = 16000            // Whisper gets 16 kHz mono
const START_STEPS = 3         // this many loud steps in a row start a clip
const END_SILENCE_MS = 900    // a pause this long ends the clip
const MIN_SPEECH_MS = 300     // shorter than this is a cough, not a question
const MAX_CLIP_MS = 25000
const PREROLL_MS = 400        // keep the start of the first word

function wav(chunks, inRate) {
  let length = 0
  for (const c of chunks) length += c.length
  const ratio = inRate / RATE, outLen = Math.floor(length / ratio)
  const all = new Float32Array(length)
  let o = 0
  for (const c of chunks) { all.set(c, o); o += c.length }
  const pcm = new Int16Array(outLen)
  for (let i = 0; i < outLen; i++) {
    const a = Math.floor(i * ratio), b = Math.min(length, Math.floor((i + 1) * ratio))
    let sum = 0
    for (let j = a; j < b; j++) sum += all[j]
    const v = Math.max(-1, Math.min(1, sum / Math.max(1, b - a)))
    pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff
  }
  const buf = new ArrayBuffer(44 + pcm.length * 2), view = new DataView(buf)
  const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)) }
  str(0, "RIFF"); view.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE"); str(12, "fmt ")
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true)
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true); view.setUint16(32, 2, true)
  view.setUint16(34, 16, true); str(36, "data"); view.setUint32(40, pcm.length * 2, true)
  new Int16Array(buf, 44).set(pcm)
  const bytes = new Uint8Array(buf)
  let bin = ""
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000))
  return btoa(bin)
}

function setup(root) {
  const $ = s => root.querySelector(s), $$ = s => Array.from(root.querySelectorAll(s))
  const S = { root, state: "listening", mini: false, muted: false, turn: -1, chunks: [], preroll: [], loud: 0, quiet: 0,
              speechMs: 0, clipMs: 0, floor: 0.01, level: 0, sentences: [], send: null, closed: false }
  const bars = $(".bars"), mbars = $(".mbars")
  for (let i = 0; i < 48; i++) {
    const b = document.createElement("span"); b.className = "bar"; b.style.transform = `rotate(${i * 7.5}deg)`
    const bar = document.createElement("i"); bar.style.height = (8 + ((i * 37) % 22)) + "px"
    bar.style.animationDelay = (((i * 7) % 16) * 0.07).toFixed(2) + "s"; b.appendChild(bar); bars.appendChild(b)
  }
  for (let i = 0; i < 24; i++) {
    const b = document.createElement("span"); b.className = "mbar"; b.style.transform = `rotate(${i * 15}deg)`
    const bar = document.createElement("i"); bar.style.height = (3 + ((i * 37) % 6)) + "px"
    bar.style.animationDelay = (((i * 7) % 12) * 0.08).toFixed(2) + "s"; b.appendChild(bar); mbars.appendChild(b)
  }
  const jv = $(".jv")

  S.show = (label, text, sub, later) => {
    $(".label").textContent = label; $(".mlabel").textContent = label
    const line = $(".text"); line.textContent = text || ""
    if (later) { const span = document.createElement("span"); span.className = "later"; span.textContent = " " + later; line.appendChild(span) }
    $(".sub").textContent = sub || ""
    $(".mline").textContent = (text || "") + (later ? " " + later : "")
  }
  S.userScrolledAt = 0
  const line = $(".line")
  ;["wheel", "touchstart", "pointerdown", "keydown"].forEach(ev => line.addEventListener(ev, () => { S.userScrolledAt = Date.now() }, { passive: true }))
  S.follow = (el) => {  // keep the spoken sentence in view, unless the user is scrolling by hand
    if (!el || Date.now() - S.userScrolledAt < 4000) return
    const target = Math.max(0, el.offsetTop - line.clientHeight / 2 + el.offsetHeight / 2)
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { line.scrollTop = target; return }
    const from = line.scrollTop, started = performance.now(), touched = S.userScrolledAt
    const step = (now) => {  // our own short glide, so a wheel or touch by the user always wins at once
      if (S.userScrolledAt !== touched) return
      const t = Math.min(1, (now - started) / 300)
      line.scrollTop = from + (target - from) * (1 - Math.pow(1 - t, 3))
      if (t < 1) requestAnimationFrame(step)
    }
    requestAnimationFrame(step)
  }
  S.sentencesView = (label, all, now, sub) => {  // said = grey, being said = highlighted, still to say = dim
    $(".label").textContent = label; $(".mlabel").textContent = label
    const text = $(".text"); text.textContent = ""
    let current = null
    all.forEach((sentence, i) => {
      const span = document.createElement("span")
      span.className = "s " + (i < now ? "done" : i === now ? "now" : "later")
      span.textContent = sentence.trim() + " "
      text.appendChild(span)
      if (i === now) current = span
    })
    $(".sub").textContent = sub || ""
    $(".mline").textContent = (all[now] || all[all.length - 1] || "").trim()
    if (current) S.follow(current)
  }
  S.reveal = (text, label) => {  // the transcript: each word appears in turn, like live captions
    $(".label").textContent = label; $(".mlabel").textContent = label
    const line = $(".text"); line.textContent = ""
    text.split(/\s+/).filter(Boolean).forEach((w, i) => {
      const span = document.createElement("span"); span.className = "w"; span.textContent = w + " "; line.appendChild(span)
      setTimeout(() => span.classList.add("on"), 120 * i)
    })
    $(".sub").textContent = ""; $(".mline").textContent = text
  }
  S.setState = (state) => {
    S.state = state; jv.dataset.state = state
    const primary = $(".primary")
    primary.disabled = false
    if (state === "speaking") primary.textContent = "Stop speaking"
    else if (state === "thinking") { primary.textContent = "Searching…"; primary.disabled = true }
    else primary.textContent = "Done talking"
    $(".mstop").hidden = state !== "speaking"
  }
  S.listen = (text) => {
    S.setState("listening"); S.loud = 0
    if (S.muted) S.show("Microphone off", "Unmute to keep talking.", "")
    else S.show("Listening", text || "Ask anything about your files.", "")
  }
  S.stopSpeaking = () => { S.sentences = []; try { window.speechSynthesis.cancel() } catch (e) {} }
  S.speak = (text, sub, done) => {
    S.stopSpeaking()
    const synth = window.speechSynthesis
    // a sentence at a time (Chrome cuts off long ones); a sentence ends at . ! or ? followed by a space, so $6.95 stays whole
    const all = text ? text.split(/(?<=[.!?])\s+/).filter(Boolean) : []
    S.spoken = { all, sub }
    if (!synth || !text) { S.sentencesView("Answer", all, all.length, sub); done(); return }
    S.sentences = all.slice()
    S.userScrolledAt = 0; line.scrollTop = 0
    const voices = synth.getVoices(), english = voices.filter(v => /^en/i.test(v.lang))
    const voice = english.find(v => /natural|online|google|samantha|aria|jenny/i.test(v.name)) || english[0] || null
    const next = () => {
      if (S.state !== "speaking") return
      const sentence = S.sentences.shift()
      if (!sentence) { done(); return }
      S.sentencesView("Speaking", all, all.length - S.sentences.length - 1, sub)
      const u = new SpeechSynthesisUtterance(sentence.trim())
      if (voice) { u.voice = voice; u.lang = voice.lang } else u.lang = "en-US"
      u.onend = next; u.onerror = next
      synth.speak(u)
    }
    next()
  }
  S.finishClip = () => {
    const chunks = S.chunks; S.chunks = []
    const interrupted = S.interrupted; S.interrupted = false
    if (!chunks.length || S.speechMs < (interrupted ? 120 : MIN_SPEECH_MS)) {  // a word that cut it off is likely "stop"
      S.listen(interrupted ? "Stopped. Ask whenever you're ready." : undefined); return
    }
    S.setState("thinking")
    S.show("Transcribing", "…", "")
    if (S.send) S.send("utterance", { id: Date.now(), wav: wav(chunks, S.rate) })
  }
  S.mark = () => {  // the page hides its sidebar under the full view (see docmind.css)
    if (S.closed) delete document.body.dataset.jarvis
    else document.body.dataset.jarvis = S.mini ? "mini" : "full"
  }
  S.close = () => {
    S.closed = true; S.stopSpeaking(); S.mark()
    try { S.stream && S.stream.getTracks().forEach(t => t.stop()) } catch (e) {}
    try { S.ctx && S.ctx.close() } catch (e) {}
  }

  $(".primary").onclick = () => {
    if (S.state === "speaking") { S.stopSpeaking(); S.listen() }
    else if (S.state === "recording") S.finishClip()
  }
  $(".mstop").onclick = () => { S.stopSpeaking(); S.listen() }
  $(".mute").onclick = () => {
    S.muted = !S.muted; $(".mute").setAttribute("aria-pressed", String(S.muted))
    $(".mute").setAttribute("aria-label", S.muted ? "Unmute microphone" : "Mute microphone")
    if (S.state === "recording" || S.state === "listening") { S.chunks = []; S.listen() }
  }
  $(".minimise").onclick = () => { S.mini = true; jv.dataset.mini = "1"; S.mark(); $(".expand").focus() }
  $(".expand").onclick = () => { S.mini = false; jv.dataset.mini = "0"; S.mark(); $(".minimise").focus() }
  $$(".end, .endtext").forEach(b => b.onclick = () => { S.close(); if (S.send) S.send("end", Date.now()) })
  $(".full").addEventListener("keydown", e => { if (e.key === "Escape") $(".minimise").click() })

  navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
    .then(stream => {
      if (S.closed) { stream.getTracks().forEach(t => t.stop()); return }
      S.stream = stream
      const ctx = new (window.AudioContext || window.webkitAudioContext)()
      S.ctx = ctx; S.rate = ctx.sampleRate
      const source = ctx.createMediaStreamSource(stream), node = ctx.createScriptProcessor(FRAME, 1, 1)
      const stepMs = FRAME / ctx.sampleRate * 1000, prerollSteps = Math.ceil(PREROLL_MS / stepMs)
      node.onaudioprocess = (event) => {
        if (S.closed) return
        if (!jv.isConnected) { S.close(); return }  // voice mode was closed by the app
        const data = new Float32Array(event.inputBuffer.getChannelData(0))
        let sum = 0
        for (let i = 0; i < data.length; i++) sum += data[i] * data[i]
        const rms = Math.sqrt(sum / data.length)
        S.level = S.muted ? 0 : rms
        if (S.muted) return
        const speaking = S.state === "speaking"
        const loud = rms > Math.max(speaking ? 0.028 : 0.015, S.floor * (speaking ? 4 : 3))
        if (!loud && S.state !== "recording") S.floor = S.floor * 0.97 + rms * 0.03  // follow the room's noise
        if (S.state === "recording") {
          S.chunks.push(data); S.clipMs += stepMs
          if (loud) { S.quiet = 0; S.speechMs += stepMs } else S.quiet += stepMs
          if (S.quiet >= END_SILENCE_MS || S.clipMs >= MAX_CLIP_MS) S.finishClip()
          return
        }
        S.preroll.push(data); if (S.preroll.length > prerollSteps) S.preroll.shift()
        if (S.state !== "listening" && !speaking) return
        S.loud = loud ? S.loud + 1 : 0
        if (S.loud >= START_STEPS) {  // someone is talking: start a clip (and stop reading aloud)
          if (speaking) { S.stopSpeaking(); S.interrupted = true }
          S.setState("recording"); S.show("Listening", "…", "")
          S.chunks = S.preroll.slice(); S.preroll = []; S.speechMs = START_STEPS * stepMs
          S.clipMs = S.chunks.length * stepMs; S.quiet = 0; S.loud = 0
        }
      }
      source.connect(node); node.connect(ctx.destination)
      const draw = () => {  // the ring follows your voice while it listens
        if (S.closed) return
        const all = $$(".bar i, .mbar i")
        if (S.state === "listening" || S.state === "recording") {
          const scale = Math.min(1, 0.25 + S.level * 18)
          all.forEach((el, i) => el.style.transform = `scaleY(${Math.min(1, scale * (0.6 + ((i * 13) % 7) / 10)).toFixed(2)})`)
        } else if (S.state === "thinking") all.forEach(el => el.style.transform = "scaleY(0.3)")
        else all.forEach(el => el.style.transform = "")
        requestAnimationFrame(draw)
      }
      requestAnimationFrame(draw)
    })
    .catch(() => S.show("Microphone blocked", "Allow the microphone for this site, then open voice again.", ""))
  S.listen()
  S.mark()
  setTimeout(() => $(".minimise").focus(), 50)
  return S
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const S = parentElement.__jarvis || (parentElement.__jarvis = setup(parentElement))
  S.send = setTriggerValue
  if (!data || data.turn === undefined || data.turn === S.turn) return
  S.turn = data.turn
  if (data.status === "heard") {  // Whisper's transcript, word by word, while the answer is found
    S.setState("thinking")
    S.reveal(data.heard, "Searching your files")
  } else if (data.status === "answer") {
    S.setState("speaking")
    S.speak(data.speak, data.source ? "From " + data.source : "", () => {  // keep the answer on screen, listen again
      S.setState("listening"); S.loud = 0
      S.sentencesView(S.muted ? "Microphone off" : "Listening", S.spoken.all, S.spoken.all.length, "Ask your next question, or say stop.")
    })
  } else if (data.status === "stopped") {
    S.listen("Stopped. Ask whenever you're ready.")
  } else if (data.status === "not_heard") {
    S.listen("I didn't catch that. Try again a little closer to the microphone.")
  } else if (data.status === "error") {
    S.listen(data.error || "Something went wrong. Try again.")
  }
}
"""

JARVIS = st.components.v2.component("docmind_jarvis", html=HTML, css=CSS, js=JS)

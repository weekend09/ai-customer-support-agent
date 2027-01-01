"""Hands-free, voice-only stage for the Viable India agent.

A single microphone button is the whole interface: no text, no chat transcript,
no typed input. Browser-side voice activity detection records each utterance as
16 kHz PCM WAV and sends it to Python; spoken replies come back as WAV and play
automatically. Speaking while the agent replies interrupts (barge-in).
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

KEY = "viable_india_voice_session"

HTML = """
<div class="stage">
  <div class="orb" id="orb">
    <div class="ring ring-1"></div>
    <div class="ring ring-2"></div>
    <div class="bars" id="bars" aria-hidden="true">
      <span></span><span></span><span></span><span></span><span></span>
    </div>
    <button id="mic" type="button" aria-label="Start talking">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5-3c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"/>
      </svg>
    </button>
  </div>
  <span id="sr-status" class="sr-only" role="status" aria-live="polite"></span>
  <audio id="player" hidden></audio>
</div>
"""

CSS = """
:host {
  display: block;
}
.stage {
  height: 100vh;
  min-height: 400px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: transparent;
}
.orb {
  position: relative;
  width: 200px;
  height: 200px;
  display: grid;
  place-items: center;
}
#mic {
  width: 116px;
  height: 116px;
  border-radius: 50%;
  border: 2px solid rgba(255, 255, 255, 0.28);
  background: var(--st-primary-color, #16531d);
  color: #ffffff;
  cursor: pointer;
  display: grid;
  place-items: center;
  box-shadow: 0 12px 32px rgba(22, 83, 29, 0.25);
  transition: transform 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease;
}
#mic:hover:not(:disabled) {
  transform: scale(1.05);
}
#mic:focus-visible {
  outline: 3px solid var(--st-primary-color, #16531d);
  outline-offset: 5px;
}
#mic:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}
#mic svg {
  width: 46px;
  height: 46px;
  fill: currentColor;
}
.ring {
  position: absolute;
  inset: 0;
  border-radius: 50%;
  border: 2px solid var(--st-primary-color, #16531d);
  opacity: 0;
  pointer-events: none;
}
.bars {
  position: absolute;
  bottom: -38px;
  height: 24px;
  display: flex;
  align-items: flex-end;
  gap: 6px;
  opacity: 0;
  transition: opacity 0.2s ease;
}
.bars span {
  width: 6px;
  height: 6px;
  border-radius: 3px;
  background: var(--st-primary-color, #16531d);
}
.phase-idle .ring-1 {
  opacity: 0.22;
  animation: breathe 3.2s ease-in-out infinite;
}
.phase-listening .ring-1,
.phase-listening .ring-2 {
  animation: pulse 1.7s ease-out infinite;
}
.phase-listening .ring-2 {
  animation-delay: 0.85s;
}
.phase-listening .bars,
.phase-speaking .bars {
  opacity: 1;
}
.phase-thinking .ring-1 {
  border-style: dashed;
  opacity: 0.85;
  animation: spin 2.4s linear infinite;
}
.phase-speaking .ring-1 {
  animation: pulse 1.1s ease-out infinite;
}
.phase-error #mic {
  background: #b3261e;
  box-shadow: 0 12px 32px rgba(179, 38, 30, 0.28);
}
.phase-error .ring-1 {
  border-color: #b3261e;
  opacity: 0.8;
  animation: pulse 1s ease-out infinite;
}
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
  border: 0;
}
@keyframes breathe {
  0%, 100% { transform: scale(0.92); opacity: 0.15; }
  50% { transform: scale(1.04); opacity: 0.3; }
}
@keyframes pulse {
  0% { transform: scale(0.82); opacity: 0.7; }
  100% { transform: scale(1.38); opacity: 0; }
}
@keyframes spin {
  to { transform: rotate(360deg); }
}
@media (prefers-reduced-motion: reduce) {
  .ring, .bars { animation: none !important; }
  .phase-listening .ring-1, .phase-error .ring-1 { opacity: 0.45; }
}
"""

JS = r"""
const SESSIONS = new Map();
const TARGET_RATE = 16000;
const SILENCE_MS = 650;
const MIN_SPEECH_MS = 260;
const MAX_UTTERANCE_MS = 12000;

function phaseLabel(phase, ready) {
  if (!ready) return "Voice agent unavailable: Gemini API key is not configured";
  if (phase === "listening") return "Listening to you. Activate to stop.";
  if (phase === "thinking") return "Thinking of a spoken reply";
  if (phase === "speaking") return "Speaking. Start talking to interrupt.";
  if (phase === "error") return "Voice agent had a problem. Please try again.";
  return "Activate to start talking";
}

function setPhase(session, phase) {
  session.phase = phase;
  if (!session.orb) return;
  session.orb.className = "orb phase-" + phase;
  if (session.mic) {
    session.mic.setAttribute("aria-label", phaseLabel(phase, session.ready));
  }
  if (session.status) {
    session.status.textContent = phaseLabel(phase, session.ready);
  }
}

function flattenChunks(chunks) {
  let length = 0;
  for (const chunk of chunks) length += chunk.length;
  const out = new Float32Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

function downsample(samples, inputRate) {
  const step = Math.max(1, Math.round(inputRate / TARGET_RATE));
  const outRate = inputRate / step;
  const out = new Float32Array(Math.ceil(samples.length / step));
  for (let i = 0, j = 0; i < samples.length; i += step, j += 1) {
    let sum = 0;
    let count = 0;
    for (let k = i; k < Math.min(i + step, samples.length); k += 1) {
      sum += samples[k];
      count += 1;
    }
    out[j] = sum / count;
  }
  return { samples: out, rate: Math.round(outRate) };
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeText = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };
  writeText(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (const sample of samples) {
    const clamped = Math.max(-1, Math.min(1, sample));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function stopSession(session) {
  if (session.timer) {
    clearInterval(session.timer);
    session.timer = null;
  }
  if (session.processor) {
    session.processor.onaudioprocess = null;
    session.processor.disconnect();
    session.processor = null;
  }
  if (session.source) {
    session.source.disconnect();
    session.source = null;
  }
  if (session.sink) {
    session.sink.disconnect();
    session.sink = null;
  }
  if (session.analyser) {
    session.analyser.disconnect();
    session.analyser = null;
  }
  if (session.stream) {
    for (const track of session.stream.getTracks()) track.stop();
    session.stream = null;
  }
  if (session.audioCtx) {
    session.audioCtx.close().catch(() => {});
    session.audioCtx = null;
  }
  if (session.audio) {
    session.audio.pause();
    session.audio.currentTime = 0;
    session.audio.removeAttribute("src");
  }
  session.active = false;
  session.capturing = false;
  session.samples = [];
  session.speechCandidate = null;
}

async function startSession(session) {
  if (session.active) return;
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    },
  });
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  const audioCtx = new AudioContextClass();
  await audioCtx.resume();
  const source = audioCtx.createMediaStreamSource(stream);
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  analyser.smoothingTimeConstant = 0.2;
  const processor = audioCtx.createScriptProcessor(4096, 1, 1);
  const sink = audioCtx.createGain();
  sink.gain.value = 0;
  source.connect(analyser);
  analyser.connect(processor);
  processor.connect(sink);
  sink.connect(audioCtx.destination);
  processor.onaudioprocess = (event) => {
    if (session.capturing) {
      session.samples.push(new Float32Array(event.inputBuffer.getChannelData(0)));
    }
  };
  Object.assign(session, {
    stream,
    audioCtx,
    source,
    analyser,
    processor,
    sink,
    buffer: new Float32Array(analyser.fftSize),
    active: true,
    capturing: false,
    samples: [],
    noiseFloor: 0.006,
    lastVoice: 0,
    speechStart: 0,
    speechCandidate: null,
    ignoreUntil: performance.now() + 350,
  });
  session.timer = setInterval(() => tick(session), 40);
  setPhase(session, "listening");
}

function finishUtterance(session, now) {
  session.capturing = false;
  const chunks = session.samples;
  session.samples = [];
  if (!chunks.length) return;
  const pcm = downsample(flattenChunks(chunks), session.audioCtx.sampleRate);
  if (pcm.samples.length < TARGET_RATE * 0.15) return;
  const wav = encodeWav(pcm.samples, pcm.rate);
  const id = "u-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
  session.activeUtterance = id;
  session.ignoreUntil = now + 400;
  setPhase(session, "thinking");
  session.setTriggerValue("utterance", { id, wav });
}

function paintBars(session, rms, now) {
  if (!session.bars) return;
  const gain = Math.min(1, rms * 45);
  for (let i = 0; i < session.bars.length; i += 1) {
    const wave = 0.45 + 0.55 * Math.abs(Math.sin(now / 110 + i * 0.9));
    session.bars[i].style.height = Math.round(4 + 20 * gain * wave) + "px";
  }
}

function tick(session) {
  if (!session.active || !session.analyser) return;
  const now = performance.now();
  session.analyser.getFloatTimeDomainData(session.buffer);
  let sum = 0;
  for (let i = 0; i < session.buffer.length; i += 1) {
    sum += session.buffer[i] * session.buffer[i];
  }
  const rms = Math.sqrt(sum / session.buffer.length);
  paintBars(session, rms, now);

  const speakingNow = Boolean(session.audio && !session.audio.paused);
  const threshold = speakingNow
    ? Math.max(0.04, session.noiseFloor * 6)
    : Math.max(0.016, session.noiseFloor * 3.2);

  if (session.capturing) {
    if (rms > threshold) session.lastVoice = now;
    const elapsed = now - session.speechStart;
    if (
      (now - session.lastVoice > SILENCE_MS && elapsed >= MIN_SPEECH_MS) ||
      elapsed > MAX_UTTERANCE_MS
    ) {
      finishUtterance(session, now);
    } else if (rms < threshold * 0.5) {
      session.noiseFloor = session.noiseFloor * 0.98 + rms * 0.02;
    }
    return;
  }

  if (now < session.ignoreUntil) return;
  if (rms < threshold * 0.6) {
    session.noiseFloor = session.noiseFloor * 0.97 + rms * 0.03;
    session.speechCandidate = null;
    return;
  }
  if (!session.speechCandidate) {
    session.speechCandidate = now;
    return;
  }
  if (now - session.speechCandidate < 110) return;
  session.speechCandidate = null;

  if (speakingNow) {
    session.audio.pause();
    session.audio.currentTime = 0;
  }
  session.capturing = true;
  session.samples = [];
  session.speechStart = now;
  session.lastVoice = now;
  setPhase(session, "listening");
}

function playReply(session, wavBase64, replyId) {
  if (!wavBase64 || replyId === session.replyId || !session.active) return;
  session.replyId = replyId;
  const audio = session.audio;
  if (!audio) return;
  audio.src = "data:audio/wav;base64," + wavBase64;
  audio.onended = () => setPhase(session, session.active ? "listening" : "idle");
  audio.onerror = () => setPhase(session, "error");
  audio.play().then(() => {
    setPhase(session, "speaking");
    session.ignoreUntil = performance.now() + 400;
  }).catch(() => {
    setPhase(session, "error");
  });
}

export default function (component) {
  const { data, key, parentElement, setStateValue, setTriggerValue } = component;
  let session = SESSIONS.get(key);
  if (!session) {
    session = {
      key,
      ready: true,
      phase: "idle",
      active: false,
      capturing: false,
      samples: [],
      replyId: "",
      activeUtterance: "",
      setStateValue,
      setTriggerValue,
    };
    SESSIONS.set(key, session);
  }
  session.setStateValue = setStateValue;
  session.setTriggerValue = setTriggerValue;

  session.orb = parentElement.querySelector("#orb");
  session.mic = parentElement.querySelector("#mic");
  session.status = parentElement.querySelector("#sr-status");
  session.audio = parentElement.querySelector("#player");
  session.bars = parentElement
    ? Array.from(parentElement.querySelectorAll("#bars span"))
    : [];
  session.ready = data?.ready !== false;

  if (session.mic) {
    session.mic.disabled = !session.ready;
    session.mic.onclick = async () => {
      if (session.active) {
        stopSession(session);
        session.setStateValue("active", false);
        setPhase(session, "idle");
      } else if (session.ready) {
        try {
          await startSession(session);
          session.setStateValue("active", true);
        } catch (error) {
          stopSession(session);
          session.setStateValue("active", false);
          setPhase(session, "error");
        }
      }
    };
  }

  if (!session.ready) {
    stopSession(session);
    setPhase(session, "error");
    return () => {
      stopSession(session);
      SESSIONS.delete(key);
    };
  }

  if (data?.active === false && session.active) {
    stopSession(session);
    setPhase(session, "idle");
  }

  if (
    session.active &&
    data?.replyId &&
    data.replyId !== session.replyId &&
    (!data.replyFor || data.replyFor === session.activeUtterance)
  ) {
    playReply(session, data.reply, data.replyId);
  }

  if (data?.error) {
    setPhase(session, "error");
    const restore = session.active ? "listening" : "idle";
    setTimeout(() => {
      if (session.phase === "error") setPhase(session, restore);
    }, 2500);
  } else if (session.phase === "error") {
    setPhase(session, session.active ? "listening" : "idle");
  }

  return () => {
    stopSession(session);
    SESSIONS.delete(key);
  };
}
"""

_VOICE_STAGE = st.components.v2.component(
    "viable_india_voice_stage",
    html=HTML,
    css=CSS,
    js=JS,
)


def render_voice_stage(
    *,
    ready: bool,
    active: bool = False,
    reply: str = "",
    reply_id: str = "",
    reply_for: str = "",
    error: bool = False,
    height: int = 440,
):
    """Mount the single-button voice stage and return its result."""
    return _VOICE_STAGE(
        key=KEY,
        data={
            "ready": ready,
            "active": active,
            "reply": reply,
            "replyId": reply_id,
            "replyFor": reply_for,
            "error": error,
        },
        default={"active": active},
        on_active_change=lambda: None,
        on_utterance_change=lambda: None,
        height=height,
    )

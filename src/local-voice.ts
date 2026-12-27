/**
 * Zero-API Local Speech Synthesizer (`src/local-voice.ts`).
 *
 * Ensures Lily's 3D avatar ALWAYS speaks out loud with zero external cloud APIs:
 *   1. Out-of-the-box Host Voice (`macOS /usr/bin/say`): Even before a browser tab has
 *      received a user click (when browsers block WebAudio/WebSpeech autoplay), Node
 *      queues and speaks each sentence directly via macOS CoreAudio (`Ava (Premium)` or
 *      `Samantha`) while `bodyStream` drives her 3D VRM mouth and facial expressions.
 *   2. Exact Browser WebAudio Waveform Lip-Sync (`POST /tts`): Once the user clicks
 *      anywhere on `http://localhost:5173`, the browser claims audio playback via
 *      `POST /voice/claimed` (muting direct Node host playback so there is zero echo)
 *      and plays `/tts` 16-bit PCM WAV buffers synthesized locally by `/usr/bin/say`
 *      through a WebAudio `AnalyserNode` for frame-exact mouth-envelope lip-sync.
 */

import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { existsSync, readFileSync, unlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const SAY_BIN = "/usr/bin/say";
let cachedVoiceName: string | null = null;
let cachedNarratorVoice: string | null = null;
let cachedSamVoice: string | null = null;
let browserClaimedCount = 0;
let activeSayProc: ChildProcess | null = null;
let hostQueue: string[] = [];
let pumpingHost = false;
let ttsSynthChain: Promise<void> = Promise.resolve();
let hostMasterVolume = 0.45;

export function setHostMasterVolume(vol: number): number {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(vol) ? vol : 0.45));
  const prev = hostMasterVolume;
  hostMasterVolume = clamped;
  if (clamped <= 0.005 || clamped < prev - 0.12) {
    stopHostSpeech();
  }
  return hostMasterVolume;
}

export function getHostMasterVolume(): number {
  return hostMasterVolume;
}

export function cleanSpeechText(raw: string): string {
  return String(raw || "")
    .replace(/\\e\[[^\]]{0,40}\]/g, "")
    .replace(/@@[^@]*@@/g, "")
    .replace(/[*_`~#>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function detectMacVoice(): string {
  if (cachedVoiceName !== null) return cachedVoiceName;
  const envVoice = (process.env.KINDERA_VOICE || "").trim();
  if (envVoice) {
    cachedVoiceName = envVoice;
    return cachedVoiceName;
  }
  if (process.platform !== "darwin" || !existsSync(SAY_BIN)) {
    cachedVoiceName = "";
    return "";
  }
  try {
    const out = execFileSync(SAY_BIN, ["-v", "?"], { encoding: "utf-8", timeout: 2500 });
    for (const preferred of ["Ava (Premium)", "Ava (Enhanced)", "Samantha (Enhanced)", "Ava", "Samantha", "Victoria"]) {
      if (out.includes(preferred)) {
        cachedVoiceName = preferred;
        return cachedVoiceName;
      }
    }
  } catch {
    // fallback below
  }
  cachedVoiceName = "Samantha";
  return cachedVoiceName;
}

export function detectNarratorVoice(): string {
  if (cachedNarratorVoice !== null) return cachedNarratorVoice;
  const envNarr = (process.env.KINDERA_NARRATOR_VOICE || "").trim();
  if (envNarr) {
    cachedNarratorVoice = envNarr;
    return cachedNarratorVoice;
  }
  if (process.platform !== "darwin" || !existsSync(SAY_BIN)) {
    cachedNarratorVoice = "";
    return "";
  }
  try {
    const out = execFileSync(SAY_BIN, ["-v", "?"], { encoding: "utf-8", timeout: 2500 });
    for (const preferred of ["Daniel", "Reed (English (UK))", "Eddy (English (UK))", "Fred", "Alex"]) {
      if (out.includes(preferred)) {
        cachedNarratorVoice = preferred;
        return cachedNarratorVoice;
      }
    }
  } catch {
    // fallback below
  }
  cachedNarratorVoice = "Daniel";
  return cachedNarratorVoice;
}

export function detectSamVoice(): string {
  if (cachedSamVoice !== null) return cachedSamVoice;
  const envSam = (process.env.KINDERA_SAM_VOICE || "").trim();
  if (envSam) {
    cachedSamVoice = envSam;
    return cachedSamVoice;
  }
  if (process.platform !== "darwin" || !existsSync(SAY_BIN)) {
    cachedSamVoice = "";
    return "";
  }
  try {
    const out = execFileSync(SAY_BIN, ["-v", "?"], { encoding: "utf-8", timeout: 2500 });
    for (const preferred of ["Reed (English (US))", "Eddy (English (US))", "Aaron", "Alex", "Fred"]) {
      if (out.includes(preferred)) {
        cachedSamVoice = preferred;
        return cachedSamVoice;
      }
    }
  } catch {
    // fallback below
  }
  cachedSamVoice = "Fred";
  return cachedSamVoice;
}

export function setBrowserVoiceClaimed(claimed: boolean): void {
  if (claimed) {
    browserClaimedCount = Math.max(1, browserClaimedCount + 1);
    stopHostSpeech();
  } else {
    browserClaimedCount = Math.max(0, browserClaimedCount - 1);
  }
}

export function resetBrowserVoiceClaimsIfNoClients(activeSseClients: number): void {
  if (activeSseClients <= 0) {
    browserClaimedCount = 0;
  }
}

export function isBrowserVoiceClaimed(): boolean {
  return browserClaimedCount > 0;
}

export function stopHostSpeech(): void {
  hostQueue = [];
  if (activeSayProc) {
    try { activeSayProc.kill("SIGTERM"); } catch { /* ignore */ }
    activeSayProc = null;
  }
}

/** Estimate spoken duration in milliseconds (~192 WPM local TTS rate, zero trailing dead air). */
export function estimateSpeechDurationMs(rawText: string): number {
  const clean = cleanSpeechText(rawText);
  if (!clean) return 250;
  const words = clean.split(/\s+/).filter(Boolean).length;
  return Math.min(6200, Math.max(1050, words * 295 + 280));
}

export function enqueueHostSpeechIfUnclaimed(rawText: string): void {
  if (process.env.KINDERA_MUTE === "1" || process.env.NODE_ENV === "test" || process.env.VITEST) return;
  if (isBrowserVoiceClaimed() || hostMasterVolume <= 0.005) return;
  if (process.platform !== "darwin" || !existsSync(SAY_BIN)) return;
  const clean = cleanSpeechText(rawText);
  if (!clean) return;
  while (hostQueue.length > 16) hostQueue.shift();
  hostQueue.push(clean);
  void pumpHostSpeech();
}

async function pumpHostSpeech(): Promise<void> {
  if (pumpingHost) return;
  pumpingHost = true;
  try {
    while (hostQueue.length > 0) {
      if (isBrowserVoiceClaimed()) {
        hostQueue = [];
        break;
      }
      const next = hostQueue.shift();
      if (!next || hostMasterVolume <= 0.005) continue;
      const voice = detectMacVoice();
      const volTagged = `[[volm ${hostMasterVolume.toFixed(2)}]] ${next}`;
      const args = voice ? ["-v", voice, "-r", "188", volTagged] : ["-r", "188", volTagged];
      await new Promise<void>((resolve) => {
        const child = spawn(SAY_BIN, args, { stdio: "ignore" });
        activeSayProc = child;
        child.on("close", () => {
          if (activeSayProc === child) activeSayProc = null;
          resolve();
        });
        child.on("error", () => {
          if (activeSayProc === child) activeSayProc = null;
          resolve();
        });
      });
    }
  } finally {
    pumpingHost = false;
  }
}

/** Synthesize a 16-bit 22.05 kHz mono PCM WAV buffer via local `/usr/bin/say` (`0` cloud APIs). */
export async function synthesizeLocalWav(
  rawText: string,
  rateWpm = 188,
  speaker: "lily" | "lily_thought" | "twin" | "narrator" | "sam" = "lily",
): Promise<Buffer | null> {
  if (process.platform !== "darwin" || !existsSync(SAY_BIN)) return null;
  const clean = cleanSpeechText(rawText);
  if (!clean) return null;
  const voice = speaker === "narrator"
    ? detectNarratorVoice()
    : speaker === "sam"
      ? detectSamVoice()
      : speaker === "twin"
        ? "Samantha"
        : detectMacVoice();
  const tmpWav = join(tmpdir(), `kindera_tts_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.wav`);
  const clampedRate = String(Math.max(130, Math.min(260, Math.round(rateWpm))));
  const args = voice
    ? ["-v", voice, "-r", clampedRate, "-o", tmpWav, "--data-format=LEI16@22050", clean]
    : ["-r", clampedRate, "-o", tmpWav, "--data-format=LEI16@22050", clean];

  const runOne = async (): Promise<Buffer | null> => {
    try {
      await new Promise<void>((resolve, reject) => {
        const child = spawn(SAY_BIN, args, { stdio: "ignore" });
        const killTimer = setTimeout(() => {
          try { child.kill("SIGKILL"); } catch { /* ignore */ }
          reject(new Error("say timed out"));
        }, 7000);
        killTimer.unref?.();
        child.on("close", (code) => {
          clearTimeout(killTimer);
          if (code === 0) resolve();
          else reject(new Error(`say exited ${code}`));
        });
        child.on("error", (err) => {
          clearTimeout(killTimer);
          reject(err);
        });
      });
      if (!existsSync(tmpWav)) return null;
      return readFileSync(tmpWav);
    } catch {
      return null;
    } finally {
      try { unlinkSync(tmpWav); } catch { /* ignore */ }
    }
  };

  // Serialize macOS /usr/bin/say invocations so speechsynthesisd never wedges under concurrent spawns
  const resultPromise = ttsSynthChain.then(runOne, runOne);
  ttsSynthChain = resultPromise.then(() => undefined, () => undefined);
  return resultPromise;
}

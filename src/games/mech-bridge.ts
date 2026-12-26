/**
 * Live Mechanistic Interpretability & Online ΔW Plasticity Bridge (`src/games/mech-bridge.ts`).
 *
 * Streams Bigger-Lily's (`201.94M`, `20` layers, `d=896`, `16` heads) live:
 *   - `activation_matrix` (`[20 x 32]` per-layer residual neuron channels),
 *   - `attention_head_matrix` (`[20 x 16]` per-head attention focus),
 *   - `weight_matrix` (`[24 x 32]` live `ffn19.W2` weights `W`),
 *   - `delta_w_matrix` & `step_delta_w_matrix` (`[24 x 32]` live `ΔW` policy-gradient updates!)
 * directly into Kindera's SSE `bodyStream` so you see neural activations and weight updates
 * happen in real time as Lily plays Zork I and TextArena!
 */

import { bodyStream } from "../body-stream.js";

function serverBase(): string {
  const v1 = (process.env.KINDERA_BIGBABYTALK_URL || "http://127.0.0.1:8421/v1").replace(/\/+$/, "");
  return v1;
}

export async function fetchAndBroadcastMechInterp(): Promise<unknown | null> {
  if (process.env.KINDERA_MUTE === "1") return null;
  try {
    const resp = await fetch(`${serverBase()}/mech_interp`);
    if (!resp.ok) return null;
    const data = await resp.json();
    bodyStream.publishMech(data);
    return data;
  } catch {
    return null;
  }
}

export async function applyGameRewardWeightUpdate(
  reward: number,
  actionText: string,
  lr = 3.5e-4,
  targetText = "",
  factor?: number,
): Promise<unknown | null> {
  if (process.env.KINDERA_MUTE === "1") return null;
  try {
    const resp = await fetch(`${serverBase()}/mech_interp/update`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reward, action_text: actionText, lr, target_text: targetText, factor }),
    });
    if (!resp.ok) return null;
    const data = await resp.json();
    bodyStream.publishMech(data);
    return data;
  } catch {
    return null;
  }
}

export async function resetLiveWeightsToAnchor(): Promise<unknown | null> {
  try {
    const resp = await fetch(`${serverBase()}/mech_interp/update`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reset_weights: true }),
    });
    if (!resp.ok) return null;
    const data = await resp.json();
    bodyStream.publishMech(data);
    return data;
  } catch {
    return null;
  }
}

export async function setImpactTrackingEnabled(enabled: boolean, resetCounters = false): Promise<unknown | null> {
  try {
    const resp = await fetch(`${serverBase()}/mech_interp/impact_tracking`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled, reset_counters: resetCounters }),
    });
    if (!resp.ok) return null;
    const data = await resp.json();
    bodyStream.publishMech(data);
    return data;
  } catch {
    return null;
  }
}

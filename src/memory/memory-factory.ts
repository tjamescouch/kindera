/**
 * Memory instance creation and sensory memory wiring.
 */

import { Logger, C } from "../logger.js";
import { SimpleMemory } from "./simple/simple-memory.js";
import { SlidingMemory } from "./sliding/sliding-memory.js";
import { VirtualMemory } from "./virtual/virtual-memory.js";
import { SensoryMemory } from "./sensory/sensory-memory.js";
import { createDefaultFactory } from "./sensory/sensory-view-factory.js";
import { spendMeter } from "../spend-meter.js";
import { saveSensoryState, loadSensoryState } from "../session.js";
import { SelfSource } from "./sensory/self-source.js";
import type { AgentMemory } from "./lib/agent-memory.js";
import type { AwarenessSource } from "./sensory/awareness-source.js";
import type { ChatDriver } from "../drivers/types.js";
import type { GroConfig } from "../gro-types.js";
import type { FamiliarityTracker } from "../runtime/familiarity.js";
import type { DejaVuTracker } from "../runtime/deja-vu.js";

export async function createMemory(cfg: GroConfig, driver: ChatDriver, requestedMode?: string, sessionId?: string): Promise<AgentMemory> {
  const memoryMode = requestedMode ?? process.env.KINDERA_MEMORY ?? process.env.KALDERA_MEMORY ?? "sliding";

  // Default for Kindera's ~4,000-character BigBabyTalk window: summary-free FIFO sliding memory
  // that archives evicted turns to ~/.kindera/pages/ with zero summarizer inference calls.
  if (memoryMode === "sliding") {
    const maxChars = Math.max(1024, Math.round(cfg.contextTokens * 4.0));
    Logger.telemetry(
      `${C.cyan("MemoryMode=Sliding")} ${C.gray(`(default) maxChars=${maxChars} (~${cfg.contextTokens} tokens), summaries=${cfg.selfSummarize ? "self" : "off"}`)}`,
    );
    const sm = new SlidingMemory({
      systemPrompt: cfg.systemPrompt || undefined,
      maxChars,
      avgCharsPerToken: 4.0,
      sessionId,
      selfSummarize: cfg.selfSummarize,
      driver: cfg.selfSummarize ? driver : null,
      model: cfg.model,
    });
    sm.setProvider(cfg.provider);
    sm.setModel(cfg.model);
    return sm;
  }

  // Opt-in: SimpleMemory (unbounded buffer)
  if (memoryMode === "simple") {
    Logger.telemetry(`${C.cyan("MemoryMode=Simple")} ${C.gray("(KINDERA_MEMORY=simple)")}`);
    const mem = new SimpleMemory(cfg.systemPrompt || undefined);
    mem.setMeta(cfg.provider, cfg.model);
    return mem;
  }

  // No external APIs exist in Kindera: summarization stays off unless --self-summarize is enabled.
  const summarizerDriver: ChatDriver | undefined = cfg.selfSummarize ? driver : undefined;
  const effectiveSummarizerModel = cfg.summarizerModel ?? cfg.model;
  Logger.telemetry(`Summarizer: ${cfg.selfSummarize ? `self (${effectiveSummarizerModel})` : "disabled (no summaries)"}`);

  // Fragmentation memory (stochastic sampling)
  if (memoryMode === "fragmentation") {
    Logger.telemetry(`${C.cyan("MemoryMode=Fragmentation")} ${C.gray(`workingMemory=${cfg.contextTokens} tokens`)}`);
    const { FragmentationMemory } = await import("./experimental/fragmentation-memory.js");
    const fm = new FragmentationMemory({
      systemPrompt: cfg.systemPrompt || undefined,
      workingMemoryTokens: cfg.contextTokens,
    });
    fm.setProvider(cfg.provider);
    fm.setModel(cfg.model);
    return fm;
  }

  // HNSW memory (semantic similarity retrieval)
  if (memoryMode === "hnsw") {
    Logger.telemetry(`${C.cyan("MemoryMode=HNSW")} ${C.gray(`workingMemory=${cfg.contextTokens} tokens, semantic retrieval`)}`);
    const { HNSWMemory } = await import("./experimental/hnsw-memory.js");
    const hm = new HNSWMemory({
      driver: summarizerDriver ?? driver,
      summarizerModel: effectiveSummarizerModel,
      systemPrompt: cfg.systemPrompt || undefined,
      workingMemoryTokens: cfg.contextTokens,
    });
    hm.setProvider(cfg.provider);
    hm.setModel(cfg.model);
    return hm;
  }

  // PerfectMemory (fork-based persistent recall)
  if (memoryMode === "perfect") {
    Logger.telemetry(`${C.cyan("MemoryMode=Perfect")} ${C.gray(`workingMemory=${cfg.contextTokens} tokens, fork-based recall`)}`);
    const { PerfectMemory } = await import("./experimental/perfect-memory.js");
    const pm = new PerfectMemory({
      driver: summarizerDriver ?? driver,
      summarizerModel: effectiveSummarizerModel,
      systemPrompt: cfg.systemPrompt || undefined,
      workingMemoryTokens: cfg.contextTokens,
      enableBatchSummarization: cfg.batchSummarization,
    });
    pm.setProvider(cfg.provider);
    pm.setModel(cfg.model);
    return pm;
  }

    Logger.telemetry(`${C.cyan("MemoryMode=Virtual")} ${C.gray(`workingMemory=${cfg.contextTokens} tokens, summaries=${cfg.selfSummarize ? "self" : "off"}`)}`);
  const vm = new VirtualMemory({
    driver: summarizerDriver,
    enableSummarization: cfg.selfSummarize,
    summarizerModel: effectiveSummarizerModel,
    systemPrompt: cfg.systemPrompt || undefined,
    workingMemoryTokens: cfg.contextTokens,
    pageSlotTokens: Math.max(256, Math.floor(cfg.contextTokens * 0.25)),
    avgCharsPerToken: 4.0,
    enableBatchSummarization: false,
    sessionId,
  });
  vm.setProvider(cfg.provider);
  vm.setModel(cfg.model);
  return vm;
}

/** Dependencies for sensory memory wiring. */
export interface SensoryDeps {
  familiarityTracker: FamiliarityTracker;
  dejaVuTracker: DejaVuTracker;
}

/**
 * Wrap an AgentMemory with SensoryMemory decorator + ContextMapSource.
 * Three-slot camera system:
 *   slot0 = "context" (fill bars, runtime health)
 *   slot1 = "time"    (wall clock, uptime, gap since last spoke)
 *   slot2 = "body"    (her face + felt bodily state — always on, embodiment)
 * Slots are agent-switchable via the @@view('x')@@ marker.
 * Returns the wrapped memory. If wrapping fails, returns the original.
 */
export function wrapWithSensory(inner: AgentMemory, deps: SensoryDeps): AgentMemory {
  try {
    const sensory = new SensoryMemory(inner, { totalBudget: 1400 });
    const factory = createDefaultFactory();
    const memDeps = { memory: inner, spendMeter };

    for (const spec of factory.specs()) {
      sensory.addChannel({
        name: spec.name,
        maxTokens: spec.maxTokens,
        updateMode: spec.updateMode,
        content: "",
        enabled: spec.enabled,
        source: factory.create(spec.name, memDeps),
        width: spec.width,
        height: spec.height,
        viewable: spec.viewable,
      });
    }

    // Wire awareness trackers
    const awarenessSource = sensory.getChannelSource("awareness") as AwarenessSource | undefined;
    if (awarenessSource) {
      awarenessSource.setFamiliarity(deps.familiarityTracker);
      awarenessSource.setDejaVu(deps.dejaVuTracker);
    }

    // Default camera slots — body is always on so she can feel her face + state
    sensory.setSlot(0, "context");
    sensory.setSlot(1, "time");
    sensory.setSlot(2, "body");
    return sensory;
  } catch (err) {
    Logger.warn(`Failed to initialize sensory memory: ${err}`);
    return inner;
  }
}

/** Unwrap SensoryMemory decorator to get the underlying memory for duck-typed method calls. */
export function unwrapMemory(mem: AgentMemory): AgentMemory {
  return mem instanceof SensoryMemory ? (mem as SensoryMemory).getInner() : mem;
}

/** No-op retained for call-site compatibility (plastic self-modification removed in Kaldera). */
export function injectPlasticSourcePages(_mem: AgentMemory): void {
  /* intentionally empty */
}

/** Capture and save sensory channel state alongside session data. */
export function saveSensorySnapshot(mem: AgentMemory, sessionId: string): void {
  if (!(mem instanceof SensoryMemory)) return;
  const sensory = mem as SensoryMemory;
  const selfSrc = sensory.getChannelSource("self");
  const selfContent = selfSrc && "getContent" in selfSrc
    ? (selfSrc as SelfSource).getContent()
    : "";
  saveSensoryState(sessionId, {
    selfContent,
    channelDimensions: sensory.getChannelDimensions(),
    slotAssignments: [sensory.getSlot(0), sensory.getSlot(1), sensory.getSlot(2)],
  });
}

/** Restore sensory channel state after session load. */
export function restoreSensorySnapshot(mem: AgentMemory, sessionId: string): void {
  if (!(mem instanceof SensoryMemory)) return;
  const state = loadSensoryState(sessionId);
  if (!state) return;
  const sensory = mem as SensoryMemory;
  // Restore self content
  if (state.selfContent) {
    const selfSrc = sensory.getChannelSource("self");
    if (selfSrc && "setContent" in selfSrc) {
      (selfSrc as SelfSource).setContent(state.selfContent);
    }
  }
  // Restore channel dimensions
  if (state.channelDimensions) {
    sensory.restoreChannelDimensions(state.channelDimensions);
  }
  // Restore slot assignments
  if (state.slotAssignments) {
    state.slotAssignments.forEach((ch, i) => {
      if (ch) sensory.setSlot(i as 0 | 1 | 2, ch);
    });
  }
  // Body is always on. A session saved before the body existed (or that dropped
  // it) would otherwise hide it forever via stale slots — force it back into view.
  const slots = [sensory.getSlot(0), sensory.getSlot(1), sensory.getSlot(2)];
  if (!slots.includes("body")) {
    sensory.setSlot(2, "body");
  }
  Logger.debug(`Restored sensory state for session ${sessionId}`);
}

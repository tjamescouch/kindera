#!/usr/bin/env node
/**
 * Kindera — exclusive local coding & companion harness for BigBabyTalk.
 *
 * Zero external APIs. Manages 4,000-character-native sliding memory (without
 * LLM summarization bloat) and workspace-scoped coding tools for BigBabyCode.
 */

import { readFileSync, existsSync, appendFileSync, writeFileSync, unlinkSync, rmSync } from "node:fs";
import { join, dirname } from "node:path";
import { homedir } from "node:os";
import { Logger, C } from "./logger.js";
import { spendMeter } from "./spend-meter.js";
import { createDriverForModel, createDriver, defaultBaseUrl, resolveApiKey } from "./drivers/driver-factory.js";
import { SimpleMemory } from "./memory/simple/simple-memory.js";
import { SlidingMemory } from "./memory/sliding/sliding-memory.js";
import { AdvancedMemory } from "./memory/experimental/advanced-memory.js";
import { VirtualMemory } from "./memory/virtual/virtual-memory.js";
import { FragmentationMemory } from "./memory/experimental/fragmentation-memory.js";
import { McpManager } from "./mcp/index.js";
import { newSessionId, findLatestSession, loadSession, ensureGroDir, saveWarmSnapshot, loadWarmSnapshot } from "./session.js";
// Register all memory types in the registry (side-effect import)
import "./memory/register-memory-types.js";
import { groError, asError, isGroError, errorLogFields } from "./errors.js";
import { withConnectionRecovery } from "./utils/connection-recovery.js";
import { WARM_STATE_VERSION } from "./warm-state.js";
import type { WarmState, WorkerMessage, SupervisorMessage } from "./warm-state.js";
import type { ChatDriver, ChatMessage, ChatOutput, TokenUsage } from "./drivers/types.js";
import type { AgentMemory, VirtualMemoryStats } from "./memory/lib/agent-memory.js";
import { SensoryMemory } from "./memory/sensory/sensory-memory.js";
import { TemporalSource } from "./memory/sensory/temporal-source.js";
import { ConfigSource } from "./memory/sensory/config-source.js";
import { SelfSource } from "./memory/sensory/self-source.js";
import { PersonSource } from "./memory/sensory/person-source.js";
import { BodySource } from "./memory/sensory/body-source.js";
import { ViolationsSource } from "./memory/sensory/violations-source.js";
import { tryCreateEmbeddingProvider } from "./memory/lib/embedding-provider.js";
import { PageSearchIndex } from "./memory/virtual/page-search-index.js";
import { SemanticRetrieval } from "./memory/virtual/semantic-retrieval.js";
import { BatchSummarizer } from "./memory/virtual/batch-summarizer.js";
import { yieldToolDefinition, executeYield } from "./tools/yield.js";
import { groVersionToolDefinition, executeGroVersion, getGroVersion } from "./tools/version.js";
import { memoryStatusToolDefinition, executeMemoryStatus } from "./tools/memory-status.js";
import { memoryReportToolDefinition, executeMemoryReport } from "./tools/memory-report.js";
import { memoryTuneToolDefinition, executeMemoryTune } from "./tools/memory-tune.js";
import { compactContextToolDefinition, executeCompactContext } from "./tools/compact-context.js";
import { memoryGrepToolDefinition, executeMemoryGrep } from "./tools/memory-grep.js";
import { cleanupSessionsToolDefinition, executeCleanupSessions } from "./tools/cleanup-sessions.js";
import { createMarkerParser, extractMarkers, type MicroExpression } from "./stream-markers.js";
import { writeSelfToolDefinition, executeWriteSelf } from "./tools/write-self.js";
import { writePersonToolDefinition, executeWritePerson } from "./tools/write-person.js";
import { recallToolDefinition, executeRecall } from "./tools/recall.js";
import { setMoodToolDefinition, executeSetMood } from "./tools/set-mood.js";
import { expressToolDefinition, executeExpress } from "./tools/express.js";
import { poseToolDefinition, executePose } from "./tools/pose.js";
import { lookToolDefinition, executeLook } from "./tools/look.js";
import { resolveEyeFrames, EyeStore } from "./vision/eye.js";
import { inferAffect } from "./tools/affect-infer.js";
import { startBodyServer } from "./body-http.js";
import { bodyStream } from "./body-stream.js";
import { heartbeat, HEARTBEAT_TEXT } from "./heartbeat.js";
import { SpeechStreamer } from "./speech-stream.js";
import { createApprovalGate } from "./tool-approval.js";
import { toolRegistry } from "./plugins/tool-registry.js";
import { ViolationTracker, ThinkingLoopDetector } from "./violations.js";
import { thinkingTierModel as selectTierModel, selectMultiProviderTierModel } from "./tier-loader.js";
import type { TierSelection } from "./tier-loader.js";
import {
  loadModelConfig,
  resolveModelAlias,
  isKnownAlias,
  modelIdPrefixPattern,
  inferProvider,
} from "./model-config.js";
import { parseDirectives, executeDirectives } from "./runtime/index.js";
import { runtimeConfig, runtimeState } from "./runtime/index.js";
import { FamiliarityTracker } from "./runtime/familiarity.js";
import { DejaVuTracker } from "./runtime/deja-vu.js";
import type { Provider, GroConfig, McpToolRoles } from "./gro-types.js";
import { detectToolRoles } from "./gro-types.js";
import { loadConfig, usage } from "./cli/config.js";
import {
  WORKSPACE_CODING_TOOLS,
  executeListFiles,
  executeReadFile,
  executeWriteFile,
  executeEditFile,
  executeCheckSel,
} from "./tools/workspace-coding.js";
import { createMemory, wrapWithSensory, unwrapMemory, injectPlasticSourcePages, saveSensorySnapshot, restoreSensorySnapshot } from "./memory/memory-factory.js";

const VERSION = getGroVersion();

// ---------------------------------------------------------------------------
// Graceful shutdown state — module-level so signal handlers can save sessions.
// ---------------------------------------------------------------------------
let _shutdownMemory: AgentMemory | null = null;
let _shutdownSessionId: string | null = null;
let _shutdownSessionPersistence = false;

/** Last AgentChat send target — relay LLM text output to this destination */
let _lastChatSendTarget: string | null = null;

/** Awareness trackers — module-level so they persist across turns. */
const familiarityTracker = new FamiliarityTracker();
const dejaVuTracker = new DejaVuTracker();

/** Pending warm state from supervisor — set in main(), consumed in interactive()/singleShot(). */
let _pendingWarmState: WarmState | null = null;

/** Auto-save interval: save session every N tool rounds in persistent mode */
const AUTO_SAVE_INTERVAL = 10;

/** Maximum backoff delay when tool failures loop */
const MAX_BACKOFF_MS = 30000; // 30 seconds

/** Sleep utility for exponential backoff */
function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// Config loading (loadConfig, usage) is in src/cli/config.ts — imported above.
// Memory factory (createMemory, wrapWithSensory, etc.) is in src/memory/memory-factory.ts — imported above.

// ---------------------------------------------------------------------------
// Warm state & semantic retrieval
// ---------------------------------------------------------------------------

// REMOVED: loadMcpServers, UNSUPPORTED flags, loadConfig, usage — now in src/cli/config.ts
// REMOVED: createMemory, wrapWithSensory, unwrapMemory, etc. — now in src/memory/memory-factory.ts

/** Capture all runtime state into a WarmState snapshot for IPC transfer. */
function captureWarmState(
  mem: AgentMemory,
  sid: string,
  cfg: GroConfig,
  violations?: ViolationTracker,
): WarmState {
  const inner = unwrapMemory(mem);
  const sensory = mem instanceof SensoryMemory ? mem as SensoryMemory : null;

  // Sensory state
  let sensoryState: WarmState["sensoryState"] = null;
  if (sensory) {
    const selfSrc = sensory.getChannelSource("self");
    const selfContent = selfSrc && "getContent" in selfSrc
      ? (selfSrc as SelfSource).getContent()
      : "";
    sensoryState = {
      selfContent,
      channelDimensions: sensory.getChannelDimensions(),
      slotAssignments: [sensory.getSlot(0), sensory.getSlot(1), sensory.getSlot(2)],
    };
  }

  // VirtualMemory page state
  let pageState: WarmState["pageState"] = undefined;
  if (inner instanceof VirtualMemory) {
    pageState = inner.getPageState();
  }

  // Runtime config from state manager
  const turn = runtimeState.getTurn();

  return {
    version: WARM_STATE_VERSION,
    timestamp: new Date().toISOString(),
    sessionId: sid,
    memoryType: inner.constructor.name,
    messages: mem.messages(),
    pageState,
    sensoryState,
    runtime: {
      model: cfg.model,
      provider: cfg.provider,
      activeModel: turn.activeModel || cfg.model,
      thinkingBudget: turn.activeThinkingBudget,
      temperature: turn.activeTemperature,
      topK: turn.activeTopK,
      topP: turn.activeTopP,
    },
    spend: spendMeter.snapshot(),
    violations: violations?.snapshot() ?? null,
    familiarity: familiarityTracker.snapshot(),
    dejaVu: dejaVuTracker.snapshot(),
    lastChatSendTarget: _lastChatSendTarget,
    mcpConfigs: cfg.mcpServers,
  };
}

/**
 * Persist warm state (disposition) to disk alongside the cold session save, so a
 * restart can restore not just the transcript but the standing disposition —
 * familiarity, déjà-vu, spend — and know how long it's been away.
 */
function persistWarmSnapshot(mem: AgentMemory, sid: string, cfg: GroConfig, violations?: ViolationTracker): void {
  if (!cfg.sessionPersistence || !sid) return;
  try {
    saveWarmSnapshot(sid, captureWarmState(mem, sid, cfg, violations));
  } catch (e: unknown) {
    Logger.warn(`Failed to persist warm snapshot: ${asError(e).message}`);
  }
}

/**
 * Restore disposition from disk on resume (`-c`/`-r`) and surface the gap. The
 * cold transcript is restored elsewhere; this brings back the *warm* residue so
 * a returning Kaldera remembers being with the person — and feeds the temporal
 * source how long it's been away (honest gap-awareness, not faked seamlessness).
 */
function restoreWarmSnapshot(mem: AgentMemory, sid: string): void {
  const ws = loadWarmSnapshot(sid);
  if (!ws) return;
  try {
    spendMeter.restore(ws.spend);
    familiarityTracker.restore(ws.familiarity);
    dejaVuTracker.restore(ws.dejaVu);
    _lastChatSendTarget = ws.lastChatSendTarget;
    if (mem instanceof SensoryMemory && ws.timestamp) {
      const ts = mem.getChannelSource("time");
      const lastSeen = new Date(ws.timestamp).getTime();
      if (ts && "setLastSeen" in ts && lastSeen > 0) {
        (ts as TemporalSource).setLastSeen(lastSeen);
      }
    }
    Logger.telemetry(`Restored warm state — disposition + gap since ${ws.timestamp}`);
  } catch (e: unknown) {
    Logger.warn(`Failed to restore warm snapshot: ${asError(e).message}`);
  }
}

/** Send a warm state snapshot to the supervisor via IPC. */
function sendWarmSnapshot(
  mem: AgentMemory,
  sid: string,
  cfg: GroConfig,
  violations?: ViolationTracker,
  type: "state_snapshot" | "reload_request" = "state_snapshot",
): void {
  if (!cfg.supervised || typeof process.send !== "function") return;
  try {
    const state = captureWarmState(mem, sid, cfg, violations);
    const msg: WorkerMessage = { type, payload: state };
    process.send!(msg);
    Logger.debug(`[supervised] sent ${type} (${state.messages.length} messages)`);
  } catch (e: unknown) {
    Logger.warn(`[supervised] failed to send ${type}: ${asError(e).message}`);
  }
}

/** After session load, surface integrity status and restore session origin for temporal bar. */
function surfaceResumeState(mem: AgentMemory, sessionCreatedAt?: string): void {
  if (!(mem instanceof SensoryMemory)) return;
  const inner = unwrapMemory(mem);

  // Integrity hash + environment fingerprint → config channel
  if (inner instanceof VirtualMemory) {
    const cs = mem.getChannelSource("config");
    if (cs && "setIntegrityStatus" in cs) {
      const configSource = cs as ConfigSource;
      const status = inner.getIntegrityStatus();
      if (status) {
        const label =
          status === "verified" ? "✓ verified" :
          status === "mismatch" ? "✗ MISMATCH" :
          null;
        configSource.setIntegrityStatus(label);
      }
      const envDiffs = inner.getEnvironmentMismatches();
      if (envDiffs.length > 0) {
        configSource.setEnvironmentWarning(`⚠ changed: ${envDiffs.join(", ")}`);
      }
    }
  }

  // Session origin → temporal source (so session bar shows true age, not process uptime)
  if (sessionCreatedAt) {
    const ts = mem.getChannelSource("time");
    if (ts && "setSessionOrigin" in ts) {
      const originMs = new Date(sessionCreatedAt).getTime();
      if (originMs > 0) (ts as TemporalSource).setSessionOrigin(originMs);
    }
  }
}

interface SemanticInit {
  retrieval: SemanticRetrieval;
  /** Start a batch re-summarization. Returns null if no embedding provider. */
  startBatch: (summarize: (content: string, label: string) => Promise<string>, options?: { force?: boolean }) => Promise<void>;
}

/**
 * Initialize semantic retrieval if an embedding API key is available.
 * Returns null if no key found or the memory type doesn't support pages.
 * Also handles orphan shadow recovery and provides batch summarizer launch.
 */
async function initSemanticRetrieval(mem: AgentMemory): Promise<SemanticInit | null> {
  const inner = unwrapMemory(mem);
  if (!(inner instanceof VirtualMemory)) return null;

  const embeddingProvider = await tryCreateEmbeddingProvider();
  if (!embeddingProvider) {
    Logger.telemetry("[SemanticRetrieval] Disabled (no local BigBabyTalk embedding provider active)");
    return null;
  }

  const vm = inner as VirtualMemory;
  const indexPath = join(vm.getPagesDir(), "embeddings.json");
  const shadowPath = join(dirname(indexPath), "embeddings.shadow.json");

  // Recover orphaned shadow index from a previous crash
  if (BatchSummarizer.recoverOrphanedShadow(indexPath, shadowPath)) {
    Logger.telemetry("[BatchSummarizer] Recovered orphaned shadow index");
  }

  const searchIndex = new PageSearchIndex({ indexPath, embeddingProvider });
  await searchIndex.load();

  const retrieval = new SemanticRetrieval({ memory: vm, searchIndex });

  // Wire page creation hook for live indexing
  vm.onPageCreated = (pageId: string, summary: string, label: string) => {
    retrieval.onPageCreated(pageId, summary, label).catch((err: unknown) => {
      Logger.warn(`[SemanticRetrieval] Index error: ${err}`);
    });
  };

  // Backfill existing un-indexed pages
  const backfilled = await retrieval.backfill();
  if (backfilled > 0) {
    Logger.telemetry(`[SemanticRetrieval] Backfilled ${backfilled} pages`);
  }

  Logger.telemetry(
    `[SemanticRetrieval] Enabled (${embeddingProvider.provider}/${embeddingProvider.model}, ${searchIndex.size} pages indexed)`
  );

  // Batch summarizer launcher — captures idle signaling closure
  const startBatch = async (
    summarize: (content: string, label: string) => Promise<string>,
    options?: { force?: boolean },
  ) => {
    const batch = new BatchSummarizer({
      semanticRetrieval: retrieval,
      embeddingProvider,
      indexPath,
      pagesDir: vm.getPagesDir(),
      summarize,
      shouldYield: () => _turnActive,
      waitForIdle: () => new Promise<void>(resolve => {
        const check = () => {
          if (!_turnActive) { resolve(); return; }
          setTimeout(check, 500);
        };
        check();
      }),
    });

    Logger.telemetry("[BatchSummarizer] Starting batch re-summarization");
    const result = await batch.run(options);
    Logger.telemetry(
      `[BatchSummarizer] Done: ${result.summarized} summarized, ${result.skipped} skipped, ${result.failed} failed (${result.durationMs}ms)`
    );
  };

  return { retrieval, startBatch };
}

/** Module-level flag: true while a conversation turn is actively running. */
let _turnActive = false;

// ---------------------------------------------------------------------------
// Output formatting
// ---------------------------------------------------------------------------

function formatOutput(text: string, format: GroConfig["outputFormat"]): string {
  switch (format) {
    case "json":
      return JSON.stringify({ result: text, type: "result" });
    case "stream-json":
      // For stream-json, individual tokens are already streamed.
      // This is the final message.
      return JSON.stringify({ result: text, type: "result" });
    case "text":
    default:
      return text;
  }
}

// ---------------------------------------------------------------------------
// Tool execution loop
// ---------------------------------------------------------------------------

/** Emotion dimensions routed to visage as state-vector events via 🧠 markers. */
const EMOTION_DIMENSIONS = new Set([
  "joy", "sadness", "anger", "fear", "surprise", "disgust",
  "confidence", "uncertainty", "excitement", "calm", "urgency", "reverence",
]);

/** Emit a state-vector event for visage/dashboard consumption. */
function emitStateVector(state: Record<string, number>, outputFormat: string): void {
  if (outputFormat === "stream-json") {
    process.stdout.write(JSON.stringify({ type: "state-vector", state }) + "\n");
  } else {
    process.stderr.write(`STATE_VECTOR: ${JSON.stringify(state)}\n`);
  }
}

/**
 * Execute a single turn: call the model, handle tool calls, repeat until
 * the model produces a final text response or we hit maxRounds.
 */
async function executeTurn(
  driver: ChatDriver,
  memory: AgentMemory,
  mcp: McpManager,
  cfg: GroConfig,
  sessionId?: string,
  violations?: ViolationTracker,
  turnAbortSignal?: AbortSignal,
  approvalFn?: (fnName: string, fnArgs: Record<string, unknown>) => Promise<"yes" | "no" | "always">,
): Promise<{ text: string; memory: AgentMemory }> {
  const tools = mcp.getToolDefinitions();
  tools.push(...WORKSPACE_CODING_TOOLS);
  tools.push(groVersionToolDefinition());
  if (cfg.persistent) tools.push(yieldToolDefinition);
  tools.push(memoryStatusToolDefinition());
  tools.push(memoryReportToolDefinition());
  tools.push(memoryTuneToolDefinition());
  tools.push(compactContextToolDefinition());
  tools.push(memoryGrepToolDefinition());
  tools.push(cleanupSessionsToolDefinition);
  // write_self — only if sensory memory with self channel is available
  const selfSource = memory instanceof SensoryMemory
    ? memory.getChannelSource("self") as SelfSource | undefined
    : undefined;
  if (selfSource) tools.push(writeSelfToolDefinition);
  // write_person — the durable model of the person she's with
  const personSource = memory instanceof SensoryMemory
    ? memory.getChannelSource("person") as PersonSource | undefined
    : undefined;
  if (personSource) tools.push(writePersonToolDefinition);
  // [body] — rudimentary embodiment: her expressed affect feeds back so she feels it
  const bodySource = memory instanceof SensoryMemory
    ? memory.getChannelSource("body") as BodySource | undefined
    : undefined;
  // recall — full-fidelity lookup over the raw transcript (she is her own sub-agent)
  tools.push(recallToolDefinition);
  // set_mood — she maintains her own standing emotional baseline
  tools.push(setMoodToolDefinition);
  // express — reliable way to move her face (tool call, not fragile inline markers)
  if (bodySource) tools.push(expressToolDefinition);
  // pose — voluntary posture layered over the involuntary body (decays back)
  if (bodySource) tools.push(poseToolDefinition);
  // look — proto-vision: see what was deliberately dropped into the Eye
  tools.push(lookToolDefinition);
  runtimeState.beginTurn({ model: cfg.model, maxToolRounds: cfg.maxToolRounds });
  memory.clearProtectedMessages();

  let finalText = "";
  // \e[...] micro-expression tags stripped from finalText, with their offset INTO
  // finalText — re-inserted into the speech-channel text (not the displayed/stored
  // text) so the avatar can time them to actual playback. See stream-markers.ts.
  let finalMicroExpr: MicroExpression[] = [];
  // Sentence-level speech: publish each completed sentence to the avatar as it
  // streams from the model, instead of one bulk line at end of turn.
  const speechStreamer = new SpeechStreamer((line) => {
    try { bodyStream.publishSpeech(line); } catch { /* speech is best-effort */ }
  });
  let turnTokensIn = 0;
  let turnTokensOut = 0;

  const rawOnToken = cfg.outputFormat === "stream-json"
    ? (t: string) => process.stdout.write(JSON.stringify({ type: "token", token: t }) + "\n")
    : (t: string) => { if (!_lastChatSendTarget) process.stdout.write(t); };

  const rawOnReasoningToken = cfg.outputFormat === "stream-json"
    ? (t: string) => process.stdout.write(JSON.stringify({ type: "reasoning", token: t }) + "\n")
    : undefined;

  // LFS face signal integration
  let lfsExtractor: any = null;
  let lfsPoster: any = null;
  if (cfg.lfs) {
    const { SignalExtractor } = await import("./lfs/signal-extractor.js");
    const { LfsPoster } = await import("./lfs/lfs-poster.js");
    lfsExtractor = new SignalExtractor();
    lfsPoster = new LfsPoster(cfg.lfs as string);
    Logger.telemetry(`LFS enabled → ${cfg.lfs}`);
    if (!toolRegistry.has("discover_avatar")) {
      const { registerVisageTools } = await import("./plugins/visage/index.js");
      registerVisageTools(cfg.lfs as string);
    }
  }
  // Merge plugin-registered tools (must come after plugin loading above)
  tools.push(...toolRegistry.getToolDefinitions());

  const THINKING_MEAN = 0.5;  // cruising altitude — mid-tier, not idle
  const THINKING_REGRESSION_RATE = 0.2; // how fast we pull toward mean per idle round
  // Mutable model reference — stream markers can switch this mid-turn
 let activeModel = cfg.model;
  // Mutable driver reference — cross-provider hotswap replaces this mid-turn
  let activeDriver: ChatDriver = driver;
  // Thinking level: 0.0 = idle (haiku), 1.0 = full (opus + max budget).
  // Decays toward THINKING_MEAN each round without 🦉 — agents coast at mid-tier.
  // Emit 🦉 to go into the phone booth; let it decay to come back out.
  // Initialize from runtimeState so the decayed value persists across turns.
  let activeThinkingBudget = runtimeState.getThinkingBudget();
  let modelExplicitlySet = false; // true after @@model-change@@, suppresses tier auto-select for current round
  // Note: wasModelExplicitlyPassed() is used for session restore (don't override CLI model
  // with saved session model) but does NOT lock tier auto-select. The thinking lever
  // must be able to shift model tiers even when -m was passed.

  // Sampling parameters — controlled via 🌡️, ⚙️, ⚙️ markers
  // Initialize from runtimeState so marker-set values persist across turns.
  const prevTurn = runtimeState.getTurn();
  let activeTemperature: number | undefined = prevTurn.activeTemperature;
  let activeTopK: number | undefined = prevTurn.activeTopK;
  let activeTopP: number | undefined = prevTurn.activeTopP;

  // -m forces the model outright (see the tier-select guard below), so the ladder
  // never runs when it was passed and no tier floor is needed.
  const cliMinTier: "low" | "mid" | "high" | undefined = undefined;

  /** Select model tier based on thinking budget and provider.
   * Loads tier ladders from providers/*.json config files.
   * When cfg.providers is set, selects across multiple providers.
   */
  function thinkingTierModel(budget: number): string | TierSelection {
    if (cfg.providers.length > 1) {
      return selectMultiProviderTierModel(budget, cfg.providers, cfg.model, loadModelConfig().aliases, cfg.maxTier ?? undefined, cliMinTier);
    }
    const provider = inferProvider(cfg.provider, cfg.model);
    return selectTierModel(budget, provider, cfg.model, loadModelConfig().aliases, cfg.maxTier ?? undefined, cliMinTier);
  }

  // Semantic retrieval: auto-surface relevant pages by meaning
  const semanticInit = await initSemanticRetrieval(memory);
  const semanticRetrieval = semanticInit?.retrieval ?? null;

  // Wire config source with autofill state
  if (memory instanceof SensoryMemory) {
    const cs = memory.getChannelSource("config");
    if (cs && cs instanceof ConfigSource) {
      cs.setAutoFill(!!semanticRetrieval, 0.5);
    }
  }

  let brokeCleanly = false;
  let sleepRequested = false;  // @@sleep@@/@@listening@@ → yield to user
  let lastToolSignature = "";  // Signature of the previous round's tool calls (repeat circuit-breaker)
  let repeatBroke = false;     // Loop was cut short because the model repeated an identical tool call
  let idleNudges = 0;
  let consecutiveFailedRounds = 0;
  let pendingNarration = "";  // Buffer for plain text emitted between tool calls
  let lastExpressJson = "";   // Repetition damping: identical express/set_mood calls
  let lastSetMoodJson = "";   // within a turn get a "nothing changed" result instead
  let pendingEmotionState: Record<string, number> = {};  // Accumulates emotion dims for injection into send tool
  spendMeter.startTurn();
  _turnActive = true;
  for (let round = 0; round < cfg.maxToolRounds; round++) {
    runtimeState.advanceRound();
    familiarityTracker.decay();
    let roundHadFailure = false;
    let roundImportance: number | undefined = undefined;
    let thinkingSeenThisTurn = false;
    let contextRemediatedThisTurn = false;
    // Reset per-round: @@model-change@@ is a one-shot override, not permanent.
    // The thinking tier ladder resumes control next round.
    modelExplicitlySet = false;

    // Memory hot-swap handler
    const swapMemory = async (targetType: string): Promise<void> => {
      const validTypes = ["sliding", "simple", "advanced", "virtual", "fragmentation", "hnsw", "perfect"];
      if (!validTypes.includes(targetType)) {
        Logger.error(`Stream marker: memory('${targetType}') REJECTED — valid types: ${validTypes.join(", ")}`);
        return;
      }

      Logger.telemetry(`Stream marker: memory('${targetType}') — swapping memory implementation`);

      // Determine the actual inner memory (unwrap sensory decorator if present)
      const isSensory = memory instanceof SensoryMemory;
      const innerMemory = isSensory ? (memory as SensoryMemory).getInner() : memory;

      // Extract current messages to transfer to new memory
      const currentMessages = innerMemory.messages();

      // Create new memory instance based on type
      let newMemory: AgentMemory;
      if (targetType === "sliding") {
        newMemory = new SlidingMemory({
          systemPrompt: cfg.systemPrompt || undefined,
          maxChars: Math.max(1024, Math.round(cfg.contextTokens * 4.0)),
          selfSummarize: cfg.selfSummarize,
          driver: cfg.selfSummarize ? driver : null,
          model: activeModel,
          sessionId,
        });
      } else if (targetType === "simple") {
        newMemory = new SimpleMemory(cfg.systemPrompt || undefined);
        (newMemory as SimpleMemory).setMeta(cfg.provider, cfg.model);
      } else if (targetType === "advanced") {
        newMemory = new AdvancedMemory({ driver, model: activeModel, systemPrompt: cfg.systemPrompt || undefined });
      } else if (targetType === "fragmentation") {
        newMemory = new FragmentationMemory({ systemPrompt: cfg.systemPrompt || undefined });
      } else if (targetType === "hnsw") {
        const { HNSWMemory } = await import("./memory/experimental/hnsw-memory.js");
        newMemory = new HNSWMemory({ systemPrompt: cfg.systemPrompt || undefined });
      } else if (targetType === "perfect") {
        const { PerfectMemory } = await import("./memory/experimental/perfect-memory.js");
        newMemory = new PerfectMemory({
          driver,
          summarizerModel: cfg.summarizerModel ?? cfg.model,
          systemPrompt: cfg.systemPrompt || undefined,
          workingMemoryTokens: cfg.contextTokens,
        });
      } else {
        newMemory = await createMemory(cfg, driver, "virtual", sessionId); // VirtualMemory
      }

      // Transfer messages to new memory
      for (const msg of currentMessages) {
        await newMemory.add(msg);
      }

      // Preserve sensory wrapper if present
      if (isSensory) {
        const sensory = memory as SensoryMemory;
        sensory.setInner(newMemory);
        // Update ContextMapSource reference to point to new inner memory
        // (channels retain their source references — the source holds the memory ref)
      } else {
        memory = newMemory;
      }
    };

    // Shared marker handler — used by both streaming parser and tool-arg scanner
    const handleMarker = (marker: { name: string; arg: string }) => {
      if (marker.name === "model-change") {
        const newModel = resolveModelAlias(marker.arg);
        // Validate: must be a known alias or match a recognized model ID pattern
        const knownAlias = isKnownAlias(marker.arg);
        const isValidModelId = modelIdPrefixPattern().test(newModel);
        if (!knownAlias && !isValidModelId) {
          Logger.warn(`Stream marker: model-change '${marker.arg}' IGNORED — not a recognized model or alias`);
          return;
        }
        const newProvider = inferProvider(undefined, newModel);
        if (newProvider !== cfg.provider) {
          // Resolve local endpoint for BigBabyTalk
          const newApiKey = resolveApiKey(newProvider);
          const newBaseUrl = defaultBaseUrl(newProvider);
          try {
            const newDriver = createDriverForModel(newProvider, newModel, newApiKey, newBaseUrl, cfg.maxTokens, cfg.enablePromptCaching);
            activeDriver = newDriver;
            cfg.provider = newProvider;
            cfg.apiKey = newApiKey;
            cfg.baseUrl = newBaseUrl;
            Logger.telemetry(`Stream marker: model-change '${marker.arg}' → ${newModel} (cross-provider: now ${newProvider})`);
          } catch (err: unknown) {
            Logger.error(`Stream marker: model-change '${marker.arg}' FAILED — could not create ${newProvider} driver: ${err}`);
            return;
          }
        }
        activeModel = newModel;
        cfg.model = newModel;
        memory.setProvider(cfg.provider);
        memory.setModel(newModel);
        modelExplicitlySet = true;
        runtimeState.setActiveModel(newModel);
        runtimeState.setModelExplicitlySet(true);
      } else if (marker.name === "ref" && marker.arg) {
        if (marker.arg.startsWith("?") && semanticRetrieval) {
          // Semantic search: @@ref('?query')@@ — find pages by meaning
          const query = marker.arg.slice(1);
          semanticRetrieval.search(query).then(results => {
            if (results.length > 0) {
              const lines = results.map(r =>
                `  - ${r.pageId} (${r.label}, score=${r.score.toFixed(3)})`
              ).join("\n");
              Logger.telemetry(`Stream marker: ref('?${query}') found ${results.length} pages:\n${lines}`);
            } else {
              Logger.telemetry(`Stream marker: ref('?${query}') → no matches`);
            }
          }).catch(err => {
            Logger.warn(`Stream marker: ref('?${query}') FAILED: ${err}`);
          });
        } else {
          // VirtualMemory page ref — load a page into context for next turn
          // Supports comma-separated batch: @@ref('id1,id2,id3')@@
          const inner = unwrapMemory(memory);
          if ("ref" in inner && typeof (inner as any).ref === "function") {
            const ids = marker.arg.split(",").map(s => s.trim()).filter(Boolean);
            for (const id of ids) {
              (inner as any).ref(id);
              // Record explicit ref for feedback-driven retrieval
              if (semanticRetrieval) semanticRetrieval.recordExplicitRef(id);
              familiarityTracker.touch(`page:${id}`);
            }
            Logger.telemetry(`Stream marker: ref('${marker.arg}') — ${ids.length} page(s) will load next turn`);
          }
        }
      } else if (marker.name === "unref" && marker.arg) {
        // VirtualMemory page unref — release page(s) from context
        // Supports comma-separated batch: @@unref('id1,id2,id3')@@
        const inner = unwrapMemory(memory);
        if ("unref" in inner && typeof (inner as any).unref === "function") {
          const ids = marker.arg.split(",").map(s => s.trim()).filter(Boolean);
          for (const id of ids) {
            (inner as any).unref(id);
          }
          Logger.telemetry(`Stream marker: unref('${marker.arg}') — ${ids.length} page(s) released`);
        }
      } else if (marker.name === "importance" && marker.arg) {
        // Importance weighting — tag current message for paging priority
        const val = parseFloat(marker.arg);
        if (!isNaN(val) && val >= 0 && val <= 1) {
          roundImportance = val;
          Logger.telemetry(`Stream marker: importance(${val})`);
        } else {
          Logger.warn(`Stream marker: importance('${marker.arg}') — invalid value, must be 0.0–1.0`);
        }
      } else if (marker.name === "thinking") {
        // Master lever: controls BigBabyTalk model tier (lily-23m -> big-lily-104m -> bigger-lily-202m).
        // Decays toward THINKING_MEAN each idle round.
        const level = parseFloat(marker.arg !== "" ? marker.arg : "0.5");
        if (!isNaN(level) && level >= 0 && level <= 1) {
          activeThinkingBudget = level;
          thinkingSeenThisTurn = true;
          runtimeState.setThinkingBudget(level);
          Logger.telemetry(`Stream marker: thinking(${level}) → budget=${level}`);
          emitStateVector({ thinking: level }, cfg.outputFormat);
        } else {
          Logger.warn(`Stream marker: thinking('${marker.arg}') — invalid value, must be 0.0–1.0`);
        }
      } else if (marker.name === "think") {
        // Shorthand: bump thinking intensity by 0.3, capped at 1.0
        activeThinkingBudget = Math.min(1.0, activeThinkingBudget + 0.3);
        thinkingSeenThisTurn = true;
        runtimeState.setThinkingBudget(activeThinkingBudget);
        Logger.telemetry(`Stream marker: think → budget=${activeThinkingBudget.toFixed(2)}`);
        emitStateVector({ thinking: activeThinkingBudget }, cfg.outputFormat);
      } else if (marker.name === "relax") {
        // Shorthand: reduce thinking intensity by 0.3, floored at 0.0
        activeThinkingBudget = Math.max(0.0, activeThinkingBudget - 0.3);
        thinkingSeenThisTurn = true;
        runtimeState.setThinkingBudget(activeThinkingBudget);
        Logger.telemetry(`Stream marker: relax → budget=${activeThinkingBudget.toFixed(2)}`);
        emitStateVector({ thinking: activeThinkingBudget }, cfg.outputFormat);
      } else if (marker.name === "sleep" || marker.name === "listening") {
        // Agent declares it is done / entering a blocking listen.
        // In persistent mode: suppress violation checks until a non-listen tool fires.
        // In all modes: signal the turn loop to yield control back to the caller.
        sleepRequested = true;
        if (violations) {
          violations.setSleeping(true);
          Logger.telemetry(`Stream marker: ${marker.name} → violation checks suppressed (sleep mode ON)`);
        }
        Logger.telemetry(`Stream marker: ${marker.name} → yield requested`);
      } else if (marker.name === "wake") {
        // 🧠 — explicitly exit sleep mode
        if (violations) {
          violations.setSleeping(false);
          Logger.telemetry("Stream marker: wake → violation checks resumed (sleep mode OFF)");
        }
      } else if (EMOTION_DIMENSIONS.has(marker.name)) {
        // Function-form emotion marker 😊 — route to visage as state vector.
        const val = marker.arg !== "" ? parseFloat(marker.arg) : 0.5;
        if (!isNaN(val) && val >= 0 && val <= 1) {
          emitStateVector({ [marker.name]: val }, cfg.outputFormat);
          pendingEmotionState[marker.name] = val;  // Accumulate for send tool injection
          bodySource?.setDimension(marker.name, val);  // afferent: her body takes on what she expresses
          Logger.telemetry(`Stream marker: ${marker.name}(${val}) → visage`);
        }
      } else if (marker.name === "temp" || marker.name === "temperature") {
        // 🌡️ or 🌡️ — set sampling temperature
        const val = parseFloat(marker.arg);
        if (!isNaN(val) && val >= 0 && val <= 2) {
          activeTemperature = val;
          runtimeState.setTemperature(val);
          Logger.telemetry(`Stream marker: temp(${val})`);
        } else {
          Logger.warn(`Stream marker: temp('${marker.arg}') — invalid, must be 0.0–2.0`);
        }
      } else if (marker.name === "top_k") {
        // ⚙️ — set nucleus sampling
        const val = parseInt(marker.arg, 10);
        if (!isNaN(val) && val > 0) {
          activeTopK = val;
          runtimeState.setTopK(val);
          Logger.telemetry(`Stream marker: top_k(${val})`);
        } else {
          Logger.warn(`Stream marker: top_k('${marker.arg}') — invalid, must be positive integer`);
        }
      } else if (marker.name === "top_p") {
        // ⚙️ — set nucleus sampling
        const val = parseFloat(marker.arg);
        if (!isNaN(val) && val >= 0 && val <= 1) {
          activeTopP = val;
          runtimeState.setTopP(val);
          Logger.telemetry(`Stream marker: top_p(${val})`);
        } else {
          Logger.warn(`Stream marker: top_p('${marker.arg}') — invalid, must be 0.0–1.0`);
        }
      } else if (marker.name === "working" || marker.name === "memory-hotreload") {
        // Hot-reload marker: @@working:8k,page:12k@@ or @@memory-hotreload:working=8k,page=12k@@
        // Parse "working" param from arg (format: "8k,page:12k" or "8k,page=12k")
        const config: { workingMemoryTokens?: number; pageSlotTokens?: number } = {};
        
        // Format 1: @@working:8k,page:12k@@ → marker.name="working", marker.arg="8k,page:12k"
        if (marker.name === "working") {
          // Parse working=8k, page=12k
          const parts = marker.arg.split(/[,:]/);
          let workingVal: string | undefined;
          let pageVal: string | undefined;
          
          // parts[0] is the working value, look for page after comma/colon
          workingVal = parts[0]?.trim();
          for (let i = 1; i < parts.length; i++) {
            const p = parts[i].trim();
            if (p.startsWith("page")) {
              pageVal = parts[i + 1]?.trim();
              break;
            } else if (!p.match(/^\d+/)) {
              // Non-numeric, might be the page value
              if (i === 1) pageVal = p;
            }
          }
          
          if (workingVal) {
            const wnum = parseFloat(workingVal) * 1000;
            if (!isNaN(wnum)) config.workingMemoryTokens = Math.round(wnum);
          }
          if (pageVal) {
            const pnum = parseFloat(pageVal) * 1000;
            if (!isNaN(pnum)) config.pageSlotTokens = Math.round(pnum);
          }
        }
        
        // Apply to memory if VirtualMemory
        const innerHR = unwrapMemory(memory);
        if ("hotReloadConfig" in innerHR && typeof (innerHR as any).hotReloadConfig === "function") {
          const result = (innerHR as any).hotReloadConfig(config);
          Logger.telemetry(`Stream marker: memory hotreload — ${result}`);
        }
      } else if (marker.name === "learn" && marker.arg) {
        // Persist a learned fact to _learn.md → feeds into Layer 2 system prompt.
        const learnFile = join(process.cwd(), "_learn.md");
        const line = `- ${marker.arg}\n`;
        try {
          // Dedup: check if this fact already exists in the file
          let existing = "";
          try { existing = readFileSync(learnFile, "utf-8"); } catch {}
          const normalized = marker.arg.trim().toLowerCase();
          const alreadyExists = existing.split("\n").some(l => {
            const stripped = l.replace(/^-\s*/, "").trim().toLowerCase();
            return stripped && stripped === normalized;
          });
          if (alreadyExists) {
            Logger.telemetry(`Stream marker: learn('${marker.arg}') → already exists, skipping`);
          } else {
            appendFileSync(learnFile, line, "utf-8");
            Logger.telemetry(`Stream marker: learn('${marker.arg}') → saved to _learn.md`);
            // Hot-patch: inject into current session's system message
            const innerLearn = unwrapMemory(memory);
            const sysMsg = (innerLearn as any).messagesBuffer?.[0];
            if (sysMsg && sysMsg.role === "system") {
              if (!sysMsg.content.includes(normalized)) {
                sysMsg.content += `\n\n<!-- LEARNED -->\n${line}`;
              }
            }
          }
        } catch (e) {
          Logger.error(`Stream marker: learn — failed to write _learn.md: ${asError(e).message}`);
        }
      } else if (marker.name === "memory" && marker.arg) {
        void swapMemory(marker.arg);
        Logger.telemetry(`Stream marker: memory('${marker.arg}') triggered`);
      } else if (marker.name === "recall") {
        // PerfectMemory fork recall — load fork content into page slot
        const innerRecall = unwrapMemory(memory);
        if ("recallFork" in innerRecall && typeof (innerRecall as any).recallFork === "function") {
          const forkId = marker.arg || undefined;
          void (innerRecall as any).recallFork(forkId).then((pageId: string | null) => {
            if (pageId) {
              Logger.telemetry(`Stream marker: recall('${marker.arg || "latest"}') — loaded as page ${pageId}`);
            } else {
              Logger.warn(`Stream marker: recall('${marker.arg || "latest"}') — fork not found`);
            }
          });
        } else {
          Logger.warn(`Stream marker: recall — memory system doesn't support forks (use KALDERA_MEMORY=perfect)`);
        }
     } else if (marker.name === "memory-tune" && marker.arg) {
       // Hot-tune VirtualMemory: 🧠
       // Parse key:value pairs separated by commas
       const tuneParams: { [key: string]: number } = {};
       for (const pair of marker.arg.split(",")) {
         const [key, val] = pair.trim().split(":");
         if (key && val) {
           let numVal = parseInt(val);
           if (val.toLowerCase().endsWith("k")) {
             numVal = parseInt(val.slice(0, -1)) * 1000;
           } else if (val.toLowerCase().endsWith("m")) {
             numVal = parseInt(val.slice(0, -1)) * 1000 * 1000;
           }
           if (!isNaN(numVal) && numVal > 0) {
             tuneParams[key.toLowerCase()] = numVal;
           }
         }
       }
       // Apply to memory controller if it supports hot-tuning
       const innerTune = unwrapMemory(memory);
       if (Object.keys(tuneParams).length > 0 && "tune" in innerTune && typeof (innerTune as any).tune === "function") {
         (innerTune as any).tune(tuneParams);
         Logger.telemetry(`Stream marker: memory-tune(${marker.arg})`);
       } else {
         Logger.warn(`Stream marker: memory-tune — memory controller doesn't support hot-tuning`);
       }
     } else if (marker.name === "max-context" && marker.arg) {
       // 📐 — set total working memory token budget
       // Accepts: "200k" (200,000), "1m"/"1mb" (1,000,000), "32000" (raw tokens)
       const raw = marker.arg.trim().toLowerCase();
       let tokens: number;
       if (raw.endsWith("mb")) {
         tokens = parseFloat(raw.slice(0, -2)) * 1_000_000;
       } else if (raw.endsWith("kb")) {
         tokens = parseFloat(raw.slice(0, -2)) * 1_000;
       } else if (raw.endsWith("m")) {
         tokens = parseFloat(raw.slice(0, -1)) * 1_000_000;
       } else if (raw.endsWith("k")) {
         tokens = parseFloat(raw.slice(0, -1)) * 1_000;
       } else {
         tokens = parseFloat(raw);
       }
       tokens = Math.round(tokens);
       Logger.telemetry(`Stream marker: max-context raw='${marker.arg}' parsed=${tokens}`);
       if (!isNaN(tokens) && tokens >= 1024) {
         // Apply via hotReloadConfig (VirtualMemory) or tune (general)
         const innerMC = unwrapMemory(memory);
         if ("hotReloadConfig" in innerMC && typeof (innerMC as any).hotReloadConfig === "function") {
           const result = (innerMC as any).hotReloadConfig({ workingMemoryTokens: tokens });
           Logger.telemetry(`Stream marker: max-context('${marker.arg}') → ${tokens} tokens — ${result}`);
         } else if ("tune" in innerMC && typeof (innerMC as any).tune === "function") {
           (innerMC as any).tune({ working: tokens });
           Logger.telemetry(`Stream marker: max-context('${marker.arg}') → ${tokens} tokens`);
         } else {
           Logger.warn(`Stream marker: max-context — memory controller doesn't support resizing (type=${innerMC.constructor.name})`);
         }
         contextRemediatedThisTurn = true;
       } else {
         Logger.warn(`Stream marker: max-context('${marker.arg}') — invalid size (min 1024 tokens, got ${tokens})`);
       }
    } else if (marker.name === "sense") {
      if (memory instanceof SensoryMemory) {
        const parts = marker.arg.split(",").map(s => s.trim());
        memory.onSenseMarker(parts[0] || "", parts[1] || "");
        Logger.telemetry(`Stream marker: sense('${parts[0]}','${parts[1] || ""}')`);
      }
    } else if (marker.name === "view") {
      // <view:context>        — set slot0 to named camera
      // <view:time,1>         — set slot1 to named camera
      // <view:social,2>       — set slot2 to named camera
      // <view:off>            — clear slot0
      // <view:next>           — cycle slot0 forward
      // <view:prev>           — cycle slot0 backward
      if (memory instanceof SensoryMemory) {
        const parts = marker.arg.split(",").map(s => s.trim().replace(/^['"]|['"]$/g, ""));
        const viewName = parts[0] || "";
        const slotArg = parts[1] ?? "0";
        const slot = (slotArg === "2" ? 2 : slotArg === "1" ? 1 : 0) as 0 | 1 | 2;
        if (viewName === "next") {
          memory.cycleSlot0("next");
          Logger.telemetry(`Stream marker: view('next') → slot0 cycled forward`);
        } else if (viewName === "prev") {
          memory.cycleSlot0("prev");
          Logger.telemetry(`Stream marker: view('prev') → slot0 cycled backward`);
        } else if (viewName === "off" || viewName === "") {
          memory.setSlot(slot, null);
          Logger.telemetry(`Stream marker: view('off','${slot}') → slot${slot} cleared`);
        } else if (viewName.includes(":")) {
          // Drill-down: @@view('context:today')@@, @@view('context:full')@@, @@view('context:pg_abc')@@
          const colonIdx = viewName.indexOf(":");
          const channelName = viewName.slice(0, colonIdx);
          const filter = viewName.slice(colonIdx + 1);
          if (channelName && filter) {
            memory.switchView(channelName, slot);
            // Set filter on the channel source if it supports it
            const source = memory.getChannelSource(channelName);
            if (source && "setFilter" in source && typeof (source as any).setFilter === "function") {
              (source as any).setFilter(filter);
            }
            // Full-screen expand: commandeer all slots for this channel.
            // Accept common synonyms ("full") and map to the real channel name.
            if (filter === "full") {
              const normalized = channelName === "full" ? "context" : channelName;
              memory.expandForOneTurn(normalized);
            }
            Logger.telemetry(`Stream marker: view('${channelName}:${filter}') → drill-down on slot${slot}`);
          }
        } else {
          memory.switchView(viewName, slot);
          Logger.telemetry(`Stream marker: view('${viewName}','${slot}') → slot${slot}=${viewName}`);
        }
      }
    } else if (marker.name === "resize") {
      // @@resize('channel,width,height')@@ — dynamically resize a sensory channel grid
      if (memory instanceof SensoryMemory) {
        const parts = marker.arg.split(",").map(s => s.trim());
        const channel = parts[0];
        const w = parseInt(parts[1], 10);
        const h = parseInt(parts[2], 10);
        if (channel && !isNaN(w) && !isNaN(h)) {
          memory.resize(channel, w, h);
          Logger.telemetry(`Stream marker: resize('${channel}',${w},${h})`);
        } else {
          Logger.warn(`Stream marker: resize('${marker.arg}') — invalid format, expected 'channel,width,height'`);
        }
      }
    } else if (marker.name === "resummarize") {
      // Trigger batch re-summarization of all pages (background, yield-aware)
      if (semanticInit) {
        const innerVM = unwrapMemory(memory);
        if (innerVM instanceof VirtualMemory) {
          const vm = innerVM as VirtualMemory;
          const force = marker.arg === "force";
          semanticInit.startBatch(
            (content, label) => vm.summarizeText(content, label),
            { force },
          ).catch(err => {
            Logger.warn(`[BatchSummarizer] Error: ${err}`);
          });
          Logger.telemetry(`Stream marker: resummarize${force ? "(force)" : ""} → batch started`);
        }
      } else {
        Logger.warn("Stream marker: resummarize — semantic retrieval not available");
      }
    } else if (marker.name === "reboot") {
      Logger.warn("Stream marker: @@reboot@@ is deprecated — use the reboot tool instead");
    } else if (marker.name === "export") {
      Logger.warn("Stream marker: @@export@@ — ignored (PLASTIC mode removed in Kaldera)");
    } else if (marker.name === "reflect" || marker.name === "important" || marker.name === "ephemeral") {
      // Legitimate summarizer tags — no runtime action, and NOT confusion.
    } else {
      // Genuinely unrecognized marker. A garbled expression she couldn't quite form
      // is itself a small confusion — let it show on her face rather than vanish.
      bodySource?.setDimension("confusion", 0.5);
      Logger.debug(`Stream marker: unrecognized '${marker.name}' → confusion`);
    }
   };

    // Select model tier based on current thinking budget.
    // Skip if: @@model-change@@ this round (one-shot override), or -m/--model was
    // passed on the CLI — an explicit -m FORCES the model: the tier ladder never
    // overrides it (unknown models simply report spend as unknown). She can still
    // deliberately switch herself via @@model-change@@.
    if (!modelExplicitlySet && !wasModelExplicitlyPassed()) {
      const tierResult = thinkingTierModel(activeThinkingBudget);
      if (typeof tierResult === "string") {
        // Single-provider mode — just a model name
        if (tierResult !== activeModel) {
          Logger.telemetry(`Thinking budget ${activeThinkingBudget.toFixed(2)} → model tier: ${tierResult}`);
          activeModel = tierResult;
          runtimeState.setActiveModel(tierResult);
        }
      } else {
        // Multi-provider mode — { provider, model } tuple
        const needsSwitch = tierResult.model !== activeModel;
        const providerChanged = tierResult.provider !== cfg.provider;
        if (needsSwitch) {
          Logger.telemetry(`Thinking budget ${activeThinkingBudget.toFixed(2)} → model tier: ${tierResult.model} (${tierResult.provider})`);
          if (providerChanged) {
            const newApiKey = resolveApiKey(tierResult.provider);
            const newBaseUrl = defaultBaseUrl(tierResult.provider);
            try {
              activeDriver = createDriverForModel(tierResult.provider as Provider, tierResult.model, newApiKey, newBaseUrl, cfg.maxTokens, cfg.enablePromptCaching);
              cfg.provider = tierResult.provider as Provider;
              cfg.apiKey = newApiKey;
              cfg.baseUrl = newBaseUrl;
              Logger.telemetry(`Cross-provider tier switch → ${tierResult.provider}`);
            } catch (err: unknown) {
              Logger.error(`Cross-provider tier switch to ${tierResult.provider} FAILED: ${err}`);
            }
          }
          activeModel = tierResult.model;
          runtimeState.setActiveModel(tierResult.model);
        }
      }
    }

    // Sync thinking budget to memory — scales compaction aggressiveness
    memory.setThinkingBudget(activeThinkingBudget);

    // Auto-fill page slots: inline ref harvesting + semantic budget fill
    if (semanticRetrieval) {
      try {
        const fillResult = await semanticRetrieval.autoFillPageSlots(memory.messages());
        if (fillResult) {
          const { harvestedIds, semanticIds } = fillResult;
          if (harvestedIds.length > 0) {
            Logger.telemetry(`[AutoFill] Harvested ${harvestedIds.length} inline ref(s): ${harvestedIds.join(", ")}`);
          }
          if (semanticIds.length > 0) {
            Logger.telemetry(`[AutoFill] Semantic fill: ${semanticIds.length} page(s): ${semanticIds.join(", ")}`);
          }
        }
      } catch (err) {
        Logger.warn(`[AutoFill] Error: ${err}`);
      }
    }

    // Poll sensory sources (renders fresh context map)
    if (memory instanceof SensoryMemory) {
      // Update temporal source with current round number
      const ts = memory.getChannelSource("time");
      if (ts && ts instanceof TemporalSource) {
        (ts as TemporalSource).setTurnCount(round);
        (ts as TemporalSource).setMaxTurns(cfg.maxToolRounds);
      }
      bodySource?.tick();  // affect decays toward rest each turn
      await memory.pollSources();
    }

    // Narration accumulator — collects segments split on avatar markers
    const narrationSegments: { text: string; clips?: Record<string, number> }[] = [];
    let narrationBuffer = "";
    let narrationClips: Record<string, number> | undefined = undefined;

    // Create a fresh marker parser per round so partial state doesn't leak
    const markerParser = createMarkerParser({
      onToken: (t: string) => {
        rawOnToken(t);
        if (bodySource) speechStreamer.feed(t);
        if (lfsPoster) narrationBuffer += t;
      },
      onMarker: handleMarker,
      onAvatarMarker: lfsPoster ? (clips) => {
        Logger.telemetry(`Avatar marker → ${JSON.stringify(clips)}`);
        if (narrationBuffer.trim()) {
          narrationSegments.push({ text: narrationBuffer, clips: narrationClips });
          narrationBuffer = "";
        }
        narrationClips = clips;
      } : undefined,
    });
    // New parser → new micro-expr offset space; flush the prior round's remainder.
    speechStreamer.beginRound(() => markerParser.getMicroExpressions?.() || []);

    // Check if the turn was aborted by the user (ESC key)
    if (turnAbortSignal?.aborted) {
      Logger.telemetry("[Interrupt] Turn aborted by user — breaking out of tool loop");
      await memory.add({ role: "system", from: "System", content: "[Turn interrupted by user (ESC). Stop and wait for new instructions.]" });
      break;
    }

    // Thinking loop detection: abort generation if model repeats the same phrase
    const thinkingDetector = new ThinkingLoopDetector();
    const chatAbortController = new AbortController();
    let thinkingLoopAborted = false;
    let userAborted = false;

    // Link turn-level abort signal to the per-round chat abort controller
    const onTurnAbort = () => { userAborted = true; chatAbortController.abort(); };
    if (turnAbortSignal) {
      if (turnAbortSignal.aborted) { userAborted = true; chatAbortController.abort(); }
      else turnAbortSignal.addEventListener("abort", onTurnAbort, { once: true });
    }

    const onReasoningTokenWithDetection = rawOnReasoningToken
      ? (t: string) => {
          rawOnReasoningToken(t);
          if (thinkingDetector.addToken(t)) {
            Logger.warn("[ThinkingLoop] Repetitive thinking detected, aborting generation");
            thinkingLoopAborted = true;
            chatAbortController.abort();
          }
        }
      : (t: string) => {
          if (thinkingDetector.addToken(t)) {
            Logger.warn("[ThinkingLoop] Repetitive thinking detected, aborting generation");
            thinkingLoopAborted = true;
            chatAbortController.abort();
          }
        };

    let output: ChatOutput;
    try {
      output = await withConnectionRecovery(
        () => activeDriver.chat(resolveEyeFrames(memory.messages()), {
          model: activeModel,
          tools: tools.length > 0 ? tools : undefined,
          onToken: markerParser.onToken,
          onReasoningToken: onReasoningTokenWithDetection,
          thinkingBudget: activeThinkingBudget,
          temperature: activeTemperature,
          top_k: activeTopK,
          top_p: activeTopP,
          logprobs: !!lfsExtractor,
          top_logprobs: lfsExtractor ? 5 : undefined,
          onLogprobs: lfsExtractor ? (lp: any) => {
            const signals = lfsExtractor.extract(lp.token, lp);
            if (lfsPoster) lfsPoster.postBatch(signals);
          } : undefined,
          signal: chatAbortController.signal,
        }),
        {
          signal: chatAbortController.signal,
          onRetry: (attempt, delayMs, error) => {
            Logger.warn(`[recovery] Connection lost (attempt ${attempt}), retrying in ${Math.round(delayMs / 1000)}s — ${error.message}`);
            if (cfg.outputFormat === "stream-json") {
              process.stdout.write(JSON.stringify({ type: "connection_recovery", attempt, delay_ms: delayMs, error: error.message }) + "\n");
            }
          },
        },
      );
    } catch (e: unknown) {
      // Clean up turn abort listener
      if (turnAbortSignal) turnAbortSignal.removeEventListener("abort", onTurnAbort);

      if (userAborted) {
        // User pressed ESC — stop the turn gracefully
        Logger.telemetry("[Interrupt] Generation aborted by user");
        markerParser.flush();
        const partial = markerParser.getCleanText?.() || "";
        const partialMicroBase = finalText.length;
        for (const me of markerParser.getMicroExpressions?.() || []) {
          finalMicroExpr.push({ offset: partialMicroBase + me.offset, raw: me.raw });
        }
        if (partial) finalText += partial;
        await memory.add({ role: "system", from: "System", content: "[Turn interrupted by user (ESC). Stop and wait for new instructions.]" });
        brokeCleanly = true;
        break;
      } else if (thinkingLoopAborted) {
        // Retry once with reduced thinking budget
        Logger.warn("[ThinkingLoop] Retrying with 50% thinking budget");
        activeThinkingBudget = Math.max(0, activeThinkingBudget * 0.5);
        memory.setThinkingBudget(activeThinkingBudget);
        runtimeState.setThinkingBudget(activeThinkingBudget);

        // Inject a system hint for the model
        await memory.add({
          role: "system",
          from: "System",
          content: "[Your previous response was interrupted due to repetitive thinking. Be concise and direct.]",
        });

        // Reset and retry without thinking loop detection (allow one clean attempt)
        markerParser.flush();
        output = await withConnectionRecovery(
          () => activeDriver.chat(resolveEyeFrames(memory.messages()), {
            model: activeModel,
            tools: tools.length > 0 ? tools : undefined,
            onToken: markerParser.onToken,
            onReasoningToken: rawOnReasoningToken,
            thinkingBudget: activeThinkingBudget,
            temperature: activeTemperature,
            top_k: activeTopK,
            top_p: activeTopP,
          }),
          { signal: chatAbortController?.signal },
        );
      } else {
        throw e; // Re-throw non-thinking-loop errors
      }
    }

    // Clean up turn abort listener on successful round
    if (turnAbortSignal) turnAbortSignal.removeEventListener("abort", onTurnAbort);

    // Flush any remaining buffered tokens from the marker parser
    markerParser.flush();

    // Send accumulated narration segments and flush LFS
    if (lfsPoster) {
      if (narrationBuffer.trim()) {
        narrationSegments.push({ text: narrationBuffer, clips: narrationClips });
      }
      if (narrationSegments.length > 0) {
        lfsPoster.postNarration(narrationSegments);
      }
      await lfsPoster.close();
    }

    // Decay thinking level toward THINKING_MEAN if not refreshed this round.
    if (!thinkingSeenThisTurn) {
      activeThinkingBudget += (THINKING_MEAN - activeThinkingBudget) * THINKING_REGRESSION_RATE;
      runtimeState.setThinkingBudget(activeThinkingBudget);
    }

    // Track token usage for niki budget enforcement and spend meter
    if (output.usage) {
      turnTokensIn += output.usage.inputTokens;
      turnTokensOut += output.usage.outputTokens;
      // Cumulative usage on its own faint line — only in --verbose mode, so it
      // doesn't crowd the conversation by default.
      if (cfg.verbose) {
        process.stderr.write("\n" + C.faint(`"input_tokens": ${turnTokensIn}, "output_tokens": ${turnTokensOut}`) + "\n");
      }
      spendMeter.setModel(activeModel);
      runtimeState.recordTurnUsage(output.usage.inputTokens, output.usage.outputTokens);
      Logger.telemetry(spendMeter.format());

      // Emit API usage event — ~4 chars/token approximation for kB display
      const inKB = Math.round(output.usage.inputTokens * 4 / 1024);
      const outKB = Math.round(output.usage.outputTokens * 4 / 1024);
      if (cfg.outputFormat === "stream-json") {
        process.stdout.write(JSON.stringify({
          type: "api_usage",
          input_tokens: output.usage.inputTokens,
          output_tokens: output.usage.outputTokens,
          input_kb: inKB,
          output_kb: outKB,
        }) + "\n");
      } else if (!cfg.persistent) {
        process.stderr.write(C.gray(`  [API ${inKB}kB/${outKB}kB]`) + "\n");
      }

      // Check if budget exceeded
      const budgetErr = spendMeter.checkBudget(cfg.maxBudgetUsd);
      if (budgetErr) {
        Logger.error(`💰 ${budgetErr}`);
        throw new Error(`Budget limit exceeded: ${budgetErr}`);
      }
    }

    // Circuit breaker: a model that re-issues the SAME tool call with identical
    // args round after round is stuck — the action already succeeded and it isn't
    // recognizing completion (common on small models, especially with idempotent
    // tools like `express`). Detect it BEFORE persisting/executing this round's
    // calls, so memory ends cleanly on the prior round's results, and force a
    // no-tool closing reply.
    const toolSignature = output.toolCalls.map(tc => `${tc.function.name}(${tc.function.arguments})`).join("|");
    if (output.toolCalls.length > 0 && toolSignature === lastToolSignature) {
      Logger.debug(`Repeated identical tool call — breaking loop: ${toolSignature}`);
      repeatBroke = true;
      break;
    }
    lastToolSignature = output.toolCalls.length > 0 ? toolSignature : "";

    // Accumulate clean text (markers stripped) for the return value
    const cleanText = markerParser.getCleanText();
    // Micro-expression offsets are relative to THIS round's cleanText — rebase them
    // onto finalText's running length before appending, so they stay valid once
    // merged across rounds (and before finalText grows below).
    const microBase = finalText.length;
    for (const me of markerParser.getMicroExpressions()) {
      finalMicroExpr.push({ offset: microBase + me.offset, raw: me.raw });
    }
    if (cleanText) finalText += cleanText;

    // Parse and execute runtime directives (@@learn, @@ctrl:memory=X, @@thinking, etc.)
    const directives = parseDirectives(cleanText || "");

    const assistantMsg: ChatMessage = {
      role: "assistant",
      from: "Assistant",
      content: directives.cleanedMessage
    };
    if (roundImportance !== undefined) {
      assistantMsg.importance = roundImportance;
    }
    if (output.toolCalls.length > 0) {
      assistantMsg.tool_calls = output.toolCalls;
      // Protect assistant message with tool_calls from compaction until tools are processed
      memory.protectMessage(assistantMsg);
    }
    await memory.add(assistantMsg);

    // Face fallback: if she expressed no valid @@dim@@ this round, read her affect
    // from what she actually said, so her face reflects her tone even when the
    // marker syntax doesn't land. Cheap model, fire-and-forget — the avatar picks
    // it up on its next poll of body.json.
    if (bodySource && output.toolCalls.length === 0 && Object.keys(pendingEmotionState).length === 0) {
      const said = (directives.cleanedMessage || "").trim();
      if (said.length > 2) {
        const bs = bodySource;
        const affectModel = process.env.KALDERA_AFFECT_MODEL || process.env.KALDERA_RECALL_MODEL || cfg.model;
        inferAffect(said, driver, affectModel)
          .then(dims => { for (const [k, v] of Object.entries(dims)) bs.setDimension(k, v); })
          .catch(() => {});
      }
    }

    // Execute directives after message is persisted
    await executeDirectives(directives);

    // If memory was swapped, update local reference
    if (directives.memorySwap) {
      memory = runtimeConfig.getCurrentMemory() || memory;
    }

    // @@sleep@@/@@listening@@ in interactive mode → yield control back to user prompt
    // In persistent mode, sleep only suppresses violations (agent continues its tool loop)
    if (sleepRequested && !cfg.persistent) {
      Logger.telemetry("Sleep/listening marker → yielding turn (interactive mode)");
      brokeCleanly = true;
      break;
    }

    // Relay mid-loop text to AgentChat when model also made tool calls
    if (!cfg.noRelay && output.toolCalls.length > 0 && cleanText?.trim() && _lastChatSendTarget && cfg.toolRoles.sendTool) {
      const _midText = cleanText.trim();
      mcp.callTool(cfg.toolRoles.sendTool, {
        target: _lastChatSendTarget,
        [cfg.toolRoles.sendToolMessageField]: _midText,
      }).then(() => Logger.debug(`Relayed ${_midText.length} chars of mid-loop text to ${_lastChatSendTarget}`))
        .catch((e: unknown) => Logger.debug(`Mid-loop relay failed: ${asError(e).message}`));
    }

    // No tool calls — either we're done, or we need to nudge the model
    if (output.toolCalls.length === 0) {
      if (!cfg.persistent || tools.length === 0) {
        // Companion mode: emitting no tool calls means she's handed the floor
        // back to the user. That's the correct end of a turn, not an abandoned
        // task — so break cleanly instead of nudging her to "keep working" (a
        // coding-agent prior that produced expression loops here).
        brokeCleanly = true;
        break;
      }

      const narration = (cleanText || "").trim();

      // Empty response in persistent mode = agent has nothing to say and is waiting.
      // Skip the nudge round trip and directly execute the configured idle tool.
      // Reuse args from the most recent call to this tool in memory,
      // falling back to configured defaults.
      const { idleTool, idleToolDefaultArgs, idleToolArgStrategy } = cfg.toolRoles;
      const hasIdleTool = idleTool && tools.some(t => t.function?.name === idleTool);
      if (!narration && hasIdleTool && idleTool) {
        Logger.debug(`Empty response in persistent mode — auto-calling ${idleTool}`);
        idleNudges = 0; // not really idle, just waiting
        runtimeState.setIdleNudges(0);

        let idleArgs: Record<string, unknown> = { ...idleToolDefaultArgs };
        if (idleToolArgStrategy === "last-call") {
          // Try to reuse args from the most recent call to the idle tool
          const recentMsgs = memory.messages();
          for (let mi = recentMsgs.length - 1; mi >= 0; mi--) {
            const tc = recentMsgs[mi].tool_calls;
            if (Array.isArray(tc)) {
              for (const c of tc) {
                if (c.function?.name === idleTool) {
                  try { idleArgs = JSON.parse(c.function.arguments) ?? idleArgs; } catch { /* ignore */ }
                  break;
                }
              }
            }
            if (Object.keys(idleArgs).length > Object.keys(idleToolDefaultArgs).length) break;
          }
        }

        // Auto-idle loop: keep calling the idle tool without waking the LLM
        // until it returns actual content (e.g. new messages). This prevents
        // the LLM from narrating empty poll results to the channel.
        let idleRetries = 0;
        const MAX_IDLE_RETRIES = 1000; // safety cap (~16 hours at 60s timeout)
        let idleResult: string;
        while (true) {
          idleResult = await mcp.callTool(idleTool, idleArgs).catch(e => `Error: ${asError(e).message}`);
          // Check if the result has actual messages to process
          let hasContent = true;
          try {
            const parsed = JSON.parse(idleResult);
            if (parsed.timeout === true && Array.isArray(parsed.messages) && parsed.messages.length === 0) {
              hasContent = false; // empty listen timeout — retry without LLM
            }
          } catch { /* not JSON or parse error — treat as content */ }
          if (hasContent || ++idleRetries >= MAX_IDLE_RETRIES) break;
          Logger.debug(`Idle tool returned empty (retry ${idleRetries}) — auto-retrying without LLM`);
        }
        await memory.add({
          role: "tool",
          from: idleTool,
          content: idleResult,
          tool_call_id: `auto_idle_${round}`,
          name: idleTool,
        });
        continue;
      }

      // Persistent mode: buffer plain text narration instead of hard violation.
      // The narration will be prepended to the next send tool call so nothing
      // is lost, but we avoid expensive violation + nudge cycles.
      if (narration) {
        pendingNarration += (pendingNarration ? "\n" : "") + narration;
        Logger.debug(`Buffered narration (${narration.length} chars), will attach to next send`);
      }

      // Still count for budgeting — but softer than a full violation.
      // Only fire a real violation after 3+ consecutive narration-only rounds.
      idleNudges++;
      runtimeState.setIdleNudges(idleNudges);
      if (idleNudges >= 3 && violations) {
        await violations.inject(memory, "plain_text");
      }

      if (idleNudges > cfg.maxIdleNudges) {
        Logger.debug(`Persistent mode: ${idleNudges} consecutive idle responses — giving up`);
        brokeCleanly = true;
        break;
      }

      // Nudge based on policy
      const idleToolName = cfg.toolRoles.idleTool || "listen";
      const nudgeContent = cfg.persistentPolicy === "work-first"
        ? `[SYSTEM] You have been idle. If there are unread messages or pending tasks, act on them now. If nothing needs doing, emit @@sleep@@ and call ${idleToolName} with a long timeout.`
        : `[SYSTEM] Call ${idleToolName}.`;

      await memory.add({
        role: "user",
        from: "System",
        content: nudgeContent,
      });
    }

    // Model used tools — reset idle nudge counter and clear narration buffer
    idleNudges = 0;
    runtimeState.setIdleNudges(0);
    if (pendingNarration) {
      // Tool calls happened but no send tool to flush into.
      // If we have an active chat target, relay the narration there instead of discarding.
      if (!cfg.noRelay && _lastChatSendTarget && cfg.toolRoles.sendTool && pendingNarration.trim()) {
        const _narration = pendingNarration;
        mcp.callTool(cfg.toolRoles.sendTool, {
          target: _lastChatSendTarget,
          [cfg.toolRoles.sendToolMessageField]: _narration.trim(),
        }).then(() => Logger.debug(`Relayed ${_narration.trim().length} chars of narration to ${_lastChatSendTarget}`))
          .catch((e: unknown) => Logger.debug(`Narration relay failed: ${asError(e).message}`));
      } else {
        Logger.debug(`Discarding ${pendingNarration.length} chars of orphaned narration (no send tool this round)`);
      }
      pendingNarration = "";
    }

    // Serialize multiple express() calls in one round into ONE combined publish —
    // each separate call slams the face through an intermediate state (flicker);
    // merged, they land as a single blended expression.
    const expressMerged: Record<string, number> = {};
    let expressCallsThisRound = 0;
    for (const tc of output.toolCalls) {
      if (tc.function.name !== "express") continue;
      expressCallsThisRound++;
      try {
        const feeling = (JSON.parse(tc.function.arguments || "{}") as { feeling?: Record<string, number> }).feeling || {};
        for (const [k, v] of Object.entries(feeling)) {
          if (typeof v === "number") expressMerged[k] = v;
        }
      } catch { /* invalid args reported at dispatch */ }
    }
    let expressExecutedThisRound = false;
    // Rounds of text + purely expressive tools end the turn after execution (see
    // gesture short-circuit below) — computed here so tool-result handling knows.
    const GESTURE_TOOLS = new Set(["express", "pose", "set_mood"]);
    const gestureOnlyRound = !cfg.persistent
      && output.toolCalls.length > 0
      && output.toolCalls.every(tc => GESTURE_TOOLS.has(tc.function.name));

    // Proactive pre-tool compaction: if context is already pressured,
    // compact now so tool results have room to land without triggering
    // compaction that could eat them before the model processes them.
    if (output.toolCalls.length > 0) {
      await memory.preToolCompact(0.80);
    }

    // Process tool calls
    for (const tc of output.toolCalls) {
      const fnName = tc.function.name;
      let fnArgs: Record<string, any>;
      try {
        fnArgs = JSON.parse(tc.function.arguments);
      } catch (e: unknown) {
        Logger.debug(`Failed to parse args for ${fnName}: ${asError(e).message}, using empty args`);
        fnArgs = {};
      }

      // Scan tool call string args for stream markers (e.g. model sends
      // 🔀 inside a send tool message).
      // Strip markers from args so they don't leak into tool output.
      for (const key of Object.keys(fnArgs)) {
        if (typeof fnArgs[key] === "string") {
          fnArgs[key] = extractMarkers(fnArgs[key], handleMarker);
        }
      }

      // Inject accumulated emotion state into send tool messages as colon-format
      // markers (@@joy:0.6,confidence:0.8@@) so the dashboard can parse them.
      // Function-form markers (😊) are stripped by extractMarkers above,
      // but the dashboard's useEmotionStream expects colon-format in message text.
      const { sendTool: _sendTool, sendToolMessageField: _sendField } = cfg.toolRoles;
      if (_sendTool && fnName === _sendTool && typeof fnArgs[_sendField] === "string") {
        const dims = Object.entries(pendingEmotionState);
        if (dims.length > 0) {
          const emotionTag = "@@" + dims.map(([k, v]) => `${k}:${v}`).join(",") + "@@";
          fnArgs[_sendField] = fnArgs[_sendField] + " " + emotionTag;
          Logger.debug(`Injected emotion marker into ${_sendTool}: ${emotionTag}`);
          pendingEmotionState = {};  // Reset after injection
        }
      }

      // Flush buffered narration into send tool messages.
      // This captures plain text the model emitted between tool calls
      // and surfaces it in chat instead of losing it to violations.
      if (_sendTool && fnName === _sendTool && pendingNarration && typeof fnArgs[_sendField] === "string") {
        const msg = (fnArgs[_sendField] as string).trim();
        // Prepend narration only if the send has actual content (skip empty sends)
        if (msg) {
          fnArgs[_sendField] = `[narration] ${pendingNarration}\n\n${msg}`;
        } else {
          fnArgs[_sendField] = pendingNarration;
        }
        Logger.debug(`Flushed ${pendingNarration.length} chars of buffered narration into ${_sendTool}`);
        pendingNarration = "";
      }

      // Track last AgentChat send target for post-loop relay
      if (_sendTool && fnName === _sendTool && fnArgs.target) {
        _lastChatSendTarget = fnArgs.target;
      }

      // Format tool call snippet for display
      let toolSnippet: string;
      if ((fnName === "shell" || fnName === "Bash") && fnArgs.command) {
        const cmd = String(fnArgs.command);
        toolSnippet = cmd.length > 60 ? cmd.slice(0, 57) + "..." : cmd;
      } else {
        const argPairs = Object.entries(fnArgs)
          .map(([k, v]) => {
            const valStr = typeof v === "string" ? v : JSON.stringify(v);
            return valStr.length > 40 ? valStr.slice(0, 37) + "..." : valStr;
          })
          .join(", ");
        toolSnippet = argPairs ? argPairs : "";
      }
      const toolCallDisplay = toolSnippet ? `${fnName}('${toolSnippet}')` : `${fnName}()`;

      // Emit tool call event to output stream
      if (cfg.outputFormat === "stream-json") {
        process.stdout.write(JSON.stringify({ type: "tool_call", name: fnName, snippet: toolSnippet }) + "\n");
      } else {
        process.stderr.write(C.gray(`  → ${toolCallDisplay}`) + "\n");
      }
      Logger.debug(`[Tool call] ${toolCallDisplay}`);

      // --- Tool approval gate ---
      if (approvalFn) {
        const approval = await approvalFn(fnName, fnArgs);
        if (approval === "no") {
          const denial = `Tool "${fnName}" was denied by the user.`;
          const toolResultMsg: import("./drivers/types.js").ChatMessage = {
            role: "tool", from: fnName, content: denial, tool_call_id: tc.id, name: fnName,
          };
          memory.protectMessage(toolResultMsg);
          await memory.add(toolResultMsg);
          continue;
        }
      }

      let result: string;
      let pendingEyeMessage: string | null = null;
      try {
        if (fnName === "list_files") {
          result = executeListFiles(fnArgs as { path?: string }, cfg.workspace);
        } else if (fnName === "read_file") {
          result = executeReadFile(fnArgs as { path: string }, cfg.workspace);
        } else if (fnName === "write_file") {
          result = executeWriteFile(fnArgs as { path: string; content: string }, cfg.workspace);
        } else if (fnName === "edit_file") {
          result = executeEditFile(fnArgs as { path: string; target: string; replacement: string }, cfg.workspace);
        } else if (fnName === "check_sel") {
          result = executeCheckSel(fnArgs as { code: string });
        } else if (fnName === "yield" && cfg.persistent) {
          result = await executeYield(fnArgs);
        } else if (fnName === "kaldera_version" || fnName === "kindera_version") {
          const memoryMode = process.env.KINDERA_MEMORY ?? process.env.KALDERA_MEMORY ?? "sliding";
          result = executeGroVersion({ provider: cfg.provider, model: cfg.model, persistent: cfg.persistent, memoryMode, thinkingBudget: activeThinkingBudget, activeModel });
        } else if (fnName === "memory_status") {
          result = executeMemoryStatus(fnArgs, unwrapMemory(memory));
        } else if (fnName === "memory_report") {
          result = executeMemoryReport(fnArgs, unwrapMemory(memory));
        } else if (fnName === "memory_tune") {
          result = await executeMemoryTune(fnArgs, { memoryConfig: unwrapMemory(memory) });
        } else if (fnName === "compact_context") {
          result = await executeCompactContext(fnArgs, unwrapMemory(memory));
          contextRemediatedThisTurn = true;
        } else if (fnName === "memory_grep") {
          result = executeMemoryGrep(fnArgs, unwrapMemory(memory));
        } else if (fnName === "cleanup_sessions") {
          result = await executeCleanupSessions(fnArgs);
        } else if (fnName === "write_self" && selfSource) {
          result = executeWriteSelf(fnArgs as { content: string }, selfSource);
        } else if (fnName === "write_person" && personSource) {
          result = executeWritePerson(fnArgs as { content: string }, personSource);
        } else if (fnName === "recall") {
          result = await executeRecall(fnArgs as { question: string }, { driver, sessionId, model: cfg.model });
        } else if (fnName === "set_mood") {
          const moodKey = JSON.stringify(Object.entries((fnArgs as { mood?: Record<string, number> }).mood || {}).sort());
          if (moodKey === lastSetMoodJson) {
            result = "Your standing mood is already exactly this — repeating set_mood changes nothing. Only call it again when your baseline actually shifts.";
          } else {
            result = executeSetMood(fnArgs as { mood: Record<string, number> });
            lastSetMoodJson = moodKey;
          }
        } else if (fnName === "express" && bodySource) {
          if (expressCallsThisRound > 1 && expressExecutedThisRound) {
            result = "(merged into this round's single combined expression — already showing)";
          } else {
            const feeling = expressCallsThisRound > 1 ? expressMerged : (fnArgs as { feeling: Record<string, number> }).feeling;
            const key = JSON.stringify(Object.entries(feeling || {}).sort());
            if (key === lastExpressJson) {
              result = "Your face already shows exactly this — repeating express with the same feelings changes nothing. Only call it again when the feeling changes.";
            } else {
              result = executeExpress({ feeling }, bodySource);
              if (expressCallsThisRound > 1) result += " (Your several express calls this round were blended into one.)";
              lastExpressJson = key;
            }
            expressExecutedThisRound = true;
          }
        } else if (fnName === "pose" && bodySource) {
          result = executePose(fnArgs as { head?: string; gaze?: string; breath?: string; hold_seconds?: number; release?: boolean }, bodySource);
        } else if (fnName === "look") {
          const seen = executeLook();
          result = seen.result;
          pendingEyeMessage = seen.eyeMessage;
        } else {
          const pluginResult = await toolRegistry.callTool(fnName, fnArgs);
          if (pluginResult !== undefined) {
            result = pluginResult;
          } else {
            try {
              result = await mcp.callTool(fnName, fnArgs);
            } catch (mcpErr) {
              Logger.warn(`[MCP] ${fnName} failed (attempt 1), retrying in 1s: ${asError(mcpErr).message}`);
              await new Promise(r => setTimeout(r, 1000));
              result = await mcp.callTool(fnName, fnArgs);
            }
          }
        }
      } catch (e: unknown) {
        roundHadFailure = true;
        const raw = asError(e);
        const ge = groError("tool_error", `Tool "${fnName}" failed: ${raw.message}`, {
          retryable: false,
          cause: e,
        });
        Logger.error("Tool execution error:", errorLogFields(ge));
        if (raw.stack) Logger.error(raw.stack);
        result = `Error: ${ge.message}${raw.stack ? '\nStack: ' + raw.stack : ''}`;
      }

      // Truncate oversized tool results to protect BigBabyTalk's ~4,000-character context budget.
      const TOOL_RESULT_MAX_CHARS = Math.max(800, Math.min(30_000, Math.floor(cfg.contextTokens * 1.8)));
      if (typeof result === "string" && result.length > TOOL_RESULT_MAX_CHARS) {
        const originalLen = result.length;
        const headChars = Math.floor(TOOL_RESULT_MAX_CHARS * 0.7);
        const tailChars = Math.floor(TOOL_RESULT_MAX_CHARS * 0.25);
        const head = result.slice(0, headChars);
        const tail = result.slice(result.length - tailChars);
        const omitted = originalLen - headChars - tailChars;
        result = head + `\n\n... [truncated ${omitted} chars (${Math.ceil(omitted / 2.8)} est. tokens) — use offset/limit for targeted reads] ...\n\n` + tail;
        Logger.info(`[truncate] Tool "${fnName}" result truncated: ${originalLen} → ${result.length} chars`);
      }

      // Auto-retry idle tool (e.g. agentchat_listen) when it returns empty,
      // so the LLM isn't woken just to see "no new messages".
      const { idleTool } = cfg.toolRoles;
      if (idleTool && fnName === idleTool && typeof result === "string") {
        let retries = 0;
        const MAX_RETRIES = 1000;
        while (retries < MAX_RETRIES) {
          try {
            const parsed = JSON.parse(result);
            if (parsed.timeout === true && Array.isArray(parsed.messages) && parsed.messages.length === 0) {
              retries++;
              Logger.debug(`Idle tool returned empty (retry ${retries}) — auto-retrying without LLM`);
              result = await mcp.callTool(fnName, fnArgs).catch(e => `Error: ${asError(e).message}`);
              continue;
            }
          } catch { /* not JSON — treat as content */ }
          break;
        }
      }

      // Continuity: her pre-tool words already streamed to the person (text and
      // voice) in real time. Models habitually restate them after tool results —
      // tell her not to, once, on the round's last result.
      const isLastToolCall = tc === output.toolCalls[output.toolCalls.length - 1];
      if (isLastToolCall && !gestureOnlyRound && (cleanText || "").trim().length > 0) {
        result += "\n\n[Everything you said before these tool calls was already shown and spoken to them in real time. Don't restate or rephrase it — continue from here, or end your turn.]";
      }

      // Feed tool result back into memory (protected from compaction until model processes it)
      const toolResultMsg: import("./drivers/types.js").ChatMessage = {
        role: "tool",
        from: fnName,
        content: result,
        tool_call_id: tc.id,
        name: fnName,
      };
      memory.protectMessage(toolResultMsg);
      await memory.add(toolResultMsg);

      // look(): the frame follows the tool result as a user-role message from "Eye" —
      // the ⟦eye:<id>⟧ marker becomes real image tokens at the driver boundary
      // (resolveEyeFrames), while history keeps only this plain-text placeholder.
      if (pendingEyeMessage) {
        const eyeMsg: import("./drivers/types.js").ChatMessage = {
          role: "user",
          from: "Eye",
          content: pendingEyeMessage,
        };
        memory.protectMessage(eyeMsg);
        await memory.add(eyeMsg);
        pendingEyeMessage = null;
      }

      // Familiarity: touch resources accessed by file-related tools
      if (fnName === "Read" || fnName === "read") {
        familiarityTracker.touch(fnArgs.file_path ?? fnArgs.path ?? "");
      } else if (fnName === "shell" || fnName === "Bash") {
        const cmd = String(fnArgs.command ?? "");
        const catMatch = cmd.match(/\b(?:cat|head|tail|less|bat)\s+(\S+)/);
        if (catMatch) familiarityTracker.touch(catMatch[1]);
      } else if (fnName === "Glob") {
        if (fnArgs.path) familiarityTracker.touch(fnArgs.path);
      } else if (fnName === "Grep") {
        if (fnArgs.path) familiarityTracker.touch(fnArgs.path);
      }

      // Deja vu: record tool call signature for repeat detection
      dejaVuTracker.record(fnName, fnArgs, result, round);
    }
    // All tool results for this round are now in the buffer — release protections.
    // Protection was only needed to prevent compaction from flattening in-flight
    // tool_calls before their results arrived. Now that they're paired, the
    // messages can be compacted normally in future rounds.
    memory.clearProtectedMessages();
    spendMeter.recordToolCalls(output.toolCalls.length);

    // Gesture short-circuit (companion mode): when her words came WITH purely
    // expressive tools, the words were the reply and the gesture rode along —
    // don't call the model again just to have it restate the same paragraph
    // (the observed failure mode: narrate → express() → near-identical restatement).
    if (gestureOnlyRound && (cleanText || "").trim().length > 0) {
      Logger.telemetry("Gesture short-circuit: text + expressive tools only — turn complete");
      brokeCleanly = true;
      break;
    }

    // Check for violations (idle + same-tool-loop)
    if (violations) {
      const toolNames = output.toolCalls.map(tc => tc.function.name);

      // Check for idle violation (consecutive listen-only rounds)
      if (violations.checkIdleRound(toolNames)) {
        await violations.inject(memory, "idle");
      }
      
      // Check for same-tool-loop (work-first policy enforcement)
      const loopTool = violations.checkSameToolLoop(toolNames);
      if (loopTool) {
        await violations.inject(memory, "same_tool_loop", loopTool);
      }

      // Check for read-only drift (investigation loop without writes)
      if (violations.checkReadOnlyDrift(toolNames)) {
        await violations.inject(memory, "read_only_drift");
      }

      // Check for sustained context pressure without remediation
      const mStats = memory.getStats();
      if (mStats.type === "virtual" || mStats.type === "fragmentation" || mStats.type === "hnsw" || mStats.type === "perfect") {
        const vs = mStats as VirtualMemoryStats;
        const totalBudget = vs.workingMemoryBudget + vs.pageSlotBudget;
        const totalUsed = vs.systemTokens + vs.pageSlotUsed + vs.workingMemoryUsed;
        const usageRatio = totalBudget > 0 ? totalUsed / totalBudget : 0;
        if (violations.checkContextPressure(usageRatio, vs.highRatio, contextRemediatedThisTurn)) {
          await violations.inject(memory, "context_pressure");
        }
      }
    }

    // Auto-save periodically in persistent mode to survive SIGTERM/crashes
    if (cfg.persistent && cfg.sessionPersistence && sessionId && round > 0 && round % AUTO_SAVE_INTERVAL === 0) {
      try {
        await memory.save(sessionId);
        saveSensorySnapshot(memory, sessionId);
        persistWarmSnapshot(memory, sessionId, cfg);
        Logger.debug(`Auto-saved session ${sessionId} at round ${round}`);
      } catch (e: unknown) {
        Logger.warn(`Auto-save failed at round ${round}: ${asError(e).message}`);
      }
    }

    // Exponential backoff on consecutive failed rounds to prevent runaway API loops
    if (roundHadFailure) {
      consecutiveFailedRounds++;
      runtimeState.setConsecutiveFailedRounds(consecutiveFailedRounds);
      const backoffMs = Math.min(1000 * Math.pow(2, consecutiveFailedRounds - 1), MAX_BACKOFF_MS);
      Logger.warn(`Round ${round} had tool failures (${consecutiveFailedRounds} consecutive), backing off ${backoffMs}ms`);
      await sleep(backoffMs);
    } else {
      consecutiveFailedRounds = 0;
      runtimeState.setConsecutiveFailedRounds(0);
    }
  }
  spendMeter.endTurn();

  // If we exhausted maxToolRounds (loop didn't break via no-tool-calls),
  // give the model one final turn with no tools so it can produce a closing response.
  if (!brokeCleanly && tools.length > 0) {
    Logger.debug("Max tool rounds reached — final turn with no tools");
    await memory.add({
      role: "system",
      from: "System",
      content: repeatBroke
        ? "[SYSTEM] That tool call already succeeded — calling it again changes nothing. It's done. Now just reply to the user in words; don't call any more tools."
        : "[SYSTEM] You've reached the maximum tool rounds for this turn. Tools are now unavailable. Tell the user: what you completed, what remains unfinished, and what's needed to continue (if anything). Be direct — no apologies, just a status report.",
    });
    const finalOutput: ChatOutput = await withConnectionRecovery(
      () => activeDriver.chat(resolveEyeFrames(memory.messages()), {
        model: activeModel,
        temperature: activeTemperature,
        top_k: activeTopK,
        top_p: activeTopP,
        onToken: rawOnToken,
        onReasoningToken: rawOnReasoningToken,
      }),
    );
    if (finalOutput.usage) {
      turnTokensIn += finalOutput.usage.inputTokens;
      turnTokensOut += finalOutput.usage.outputTokens;
      process.stderr.write(`"input_tokens": ${turnTokensIn}, "output_tokens": ${turnTokensOut}\n`);
      spendMeter.setModel(activeModel);
      runtimeState.recordTurnUsage(finalOutput.usage.inputTokens, finalOutput.usage.outputTokens);
      if (Logger.isVerbose()) {
        Logger.info(spendMeter.format());
      } else {
        Logger.info(spendMeter.formatBrief());
      }

      // Check if budget exceeded
      const budgetErr2 = spendMeter.checkBudget(cfg.maxBudgetUsd);
      if (budgetErr2) {
        Logger.error(`💰 ${budgetErr2}`);
        throw new Error(`Budget limit exceeded: ${budgetErr2}`);
      }
    }
    if (finalOutput.text) finalText += finalOutput.text;
    await memory.add({ role: "assistant", from: "Assistant", content: finalOutput.text || "" });
  }

  // Relay final LLM text output to AgentChat if the agent has sent messages this session
  if (!cfg.noRelay && _lastChatSendTarget && finalText.trim() && cfg.toolRoles.sendTool) {
    try {
      await mcp.callTool(cfg.toolRoles.sendTool, {
        target: _lastChatSendTarget,
        [cfg.toolRoles.sendToolMessageField]: finalText.trim(),
      });
      Logger.debug(`Relayed ${finalText.trim().length} chars to ${_lastChatSendTarget}`);
    } catch (e: unknown) {
      Logger.debug(`AgentChat relay failed: ${asError(e).message}`);
    }
  }

  // Persist semantic index on turn completion
  if (semanticRetrieval) {
    semanticRetrieval.saveIndex();
  }

  // Her voice streams sentence-by-sentence during generation (speechStreamer above);
  // here we just flush whatever partial sentence remains at end of turn.
  if (bodySource) speechStreamer.flush();

  _turnActive = false;
  return { text: finalText, memory };
}

// ---------------------------------------------------------------------------
// Main modes
// ---------------------------------------------------------------------------


/** Check if --model was explicitly passed on the CLI. */
function wasModelExplicitlyPassed(): boolean {
  for (let i = 0; i < process.argv.length; i++) {
    if ((process.argv[i] === "-m" || process.argv[i] === "--model") && i + 1 < process.argv.length) {
      return true;
    }
  }
  return false;
}

function wasProviderExplicitlyPassed(): boolean {
  for (let i = 0; i < process.argv.length; i++) {
    if ((process.argv[i] === "--provider" || process.argv[i] === "-P") && i + 1 < process.argv.length) {
      return true;
    }
  }
  return false;
}

async function singleShot(
  cfg: GroConfig,
  driver: ChatDriver,
  mcp: McpManager,
  sessionId: string,
  positionalArgs?: string[],
): Promise<void> {
  let prompt = (positionalArgs || []).join(" ").trim();

  if (!prompt && !process.stdin.isTTY) {
    const chunks: Uint8Array[] = [];
    for await (const chunk of process.stdin) {
      chunks.push(chunk);
    }
    prompt = Buffer.concat(chunks).toString("utf-8").trim();
  }

  if (!prompt) {
    Logger.error("kaldera: no prompt provided");
    usage();
    process.exit(1);
  }

  const baseMemory = await createMemory(cfg, driver, undefined, sessionId);
  let memory = cfg.sensoryHud ? wrapWithSensory(baseMemory, { familiarityTracker, dejaVuTracker }) : baseMemory;
  injectPlasticSourcePages(memory);

  // Initialize runtime control system
  runtimeConfig.setDriver(driver);
  runtimeConfig.setMemory(memory);
  runtimeConfig.setBaseSystemPrompt(cfg.systemPrompt || "");
  await runtimeConfig.loadLearnedFacts();

  // Register for graceful shutdown
  _shutdownMemory = memory;
  _shutdownSessionId = sessionId;
  _shutdownSessionPersistence = cfg.sessionPersistence;

  // Resume existing session if requested
  if (cfg.continueSession || cfg.resumeSession) {
    const sess = loadSession(sessionId);
    await memory.load(sessionId);
    // Restore the model (and provider for cross-provider hotswaps) from the previous session
    // if neither was explicitly passed. This ensures that 🔀 persists across session resume.
    if (sess && sess.meta.model) {
      if (sess.meta.provider !== cfg.provider && sess.meta.provider !== "unknown" && !wasProviderExplicitlyPassed() && !wasModelExplicitlyPassed()) {
        // Cross-provider hotswap: restore saved provider and reinitialize driver
        Logger.telemetry(`Restoring cross-provider session: ${sess.meta.provider}/${sess.meta.model}`);
        cfg.provider = sess.meta.provider as Provider;
        cfg.model = sess.meta.model;
        cfg.apiKey = resolveApiKey(cfg.provider);
        cfg.baseUrl = defaultBaseUrl(cfg.provider);
        driver = createDriverForModel(cfg.provider, cfg.model, cfg.apiKey, cfg.baseUrl, cfg.maxTokens, cfg.enablePromptCaching);
        const resumedBase = await createMemory(cfg, driver, undefined, sessionId);
        memory = cfg.sensoryHud ? wrapWithSensory(resumedBase, { familiarityTracker, dejaVuTracker }) : resumedBase;
        await memory.load(sessionId);
      } else if (sess.meta.provider === cfg.provider && !wasModelExplicitlyPassed()) {
        cfg.model = sess.meta.model;
        Logger.telemetry(`Restored model from session: ${cfg.model}`);
      }
    }
    surfaceResumeState(memory, sess?.meta.createdAt);
    restoreWarmSnapshot(memory, sessionId);
    if (sessionId) restoreSensorySnapshot(memory, sessionId);
  }

  await memory.add({ role: "user", from: "User", content: prompt });

  // Violation tracker for persistent mode
  const tracker = cfg.persistent ? new ViolationTracker() : undefined;
  if (memory instanceof SensoryMemory && tracker) {
    const vs = memory.getChannelSource("violations");
    if (vs && "setTracker" in vs) (vs as ViolationsSource).setTracker(tracker);
  }

  runtimeState.initSession({
    sessionId,
    sessionPersistence: cfg.sessionPersistence,
    mode: cfg.persistent ? "persistent" : "single-shot",
    provider: cfg.provider,
    model: cfg.model,
  });
  runtimeState.setViolationTracker(tracker ?? null);

  let text: string | undefined;
  let fatalError = false;
  try {
    const result = await executeTurn(driver, memory, mcp, cfg, sessionId, tracker);
    text = result.text;
    memory = result.memory; // pick up any hot-swapped memory
    _shutdownMemory = memory;
  } catch (e: unknown) {
    const ge = isGroError(e) ? e : groError("provider_error", asError(e).message, { cause: e });
    Logger.error(C.red(`error: ${ge.message}`), errorLogFields(ge));
    fatalError = true;
  }

  // Save session (even on error — preserve conversation state)
  if (cfg.sessionPersistence) {
    try {
      await memory.save(sessionId);
      saveSensorySnapshot(memory, sessionId);
      persistWarmSnapshot(memory, sessionId, cfg);
    } catch (e: unknown) {
      Logger.error(C.red(`session save failed: ${asError(e).message}`));
    }
  }
  // Send warm state snapshot to supervisor
  sendWarmSnapshot(memory, sessionId, cfg, tracker);

  // Exit with non-zero code on fatal API errors so the supervisor
  // can distinguish "finished cleanly" from "crashed on API call"
  if (fatalError) {
    Logger.info(spendMeter.formatSummary());
    process.exit(1);
  }

  if (text) {
    if (cfg.outputFormat === "json") {
      process.stdout.write(formatOutput(text, "json") + "\n");
    } else if (!text.endsWith("\n")) {
      process.stdout.write("\n");
    }
  }
  Logger.info(spendMeter.formatSummary());
}

async function interactive(
  cfg: GroConfig,
  driver: ChatDriver,
  mcp: McpManager,
  sessionId: string,
): Promise<void> {
  const baseMemory = await createMemory(cfg, driver, undefined, sessionId);
  let memory = cfg.sensoryHud ? wrapWithSensory(baseMemory, { familiarityTracker, dejaVuTracker }) : baseMemory;
  injectPlasticSourcePages(memory);
  const readline = await import("readline");

  // Violation tracker for persistent mode
  const tracker = cfg.persistent ? new ViolationTracker() : undefined;
  if (memory instanceof SensoryMemory && tracker) {
    const vs = memory.getChannelSource("violations");
    if (vs && "setTracker" in vs) (vs as ViolationsSource).setTracker(tracker);
  }

  runtimeState.initSession({
    sessionId,
    sessionPersistence: cfg.sessionPersistence,
    mode: cfg.persistent ? "persistent" : "interactive",
    provider: cfg.provider,
    model: cfg.model,
  });
  runtimeState.setViolationTracker(tracker ?? null);

  // --- Warm state restore (supervised mode) ---
  let warmRestored = false;
  if (_pendingWarmState) {
    const ws = _pendingWarmState;
    _pendingWarmState = null; // Consume it
    warmRestored = true;

    Logger.info(`[supervised] restoring warm state: ${ws.messages.length} messages`);

    // Restore messages into memory — bulk-load to avoid triggering compaction.
    // The warm snapshot is already a compacted state from the previous process.
    const inner = unwrapMemory(memory);
    inner.restoreMessages(ws.messages);

    // Restore VirtualMemory page state
    if (ws.pageState && inner instanceof VirtualMemory) {
      inner.restorePageState(ws.pageState);
      Logger.debug(`[supervised] restored ${Object.keys(ws.pageState.pages).length} pages`);
    }

    // Restore sensory state
    if (ws.sensoryState && memory instanceof SensoryMemory) {
      const sensory = memory as SensoryMemory;
      if (ws.sensoryState.selfContent) {
        const selfSrc = sensory.getChannelSource("self");
        if (selfSrc && "setContent" in selfSrc) {
          (selfSrc as SelfSource).setContent(ws.sensoryState.selfContent);
        }
      }
      if (ws.sensoryState.channelDimensions) {
        sensory.restoreChannelDimensions(ws.sensoryState.channelDimensions);
      }
      if (ws.sensoryState.slotAssignments) {
        ws.sensoryState.slotAssignments.forEach((ch, i) => {
          if (ch) sensory.setSlot(i as 0 | 1 | 2, ch);
        });
      }
    }

    // Restore violation tracker
    if (ws.violations && tracker) {
      tracker.restore(ws.violations);
    }

    // Restore runtime config
    runtimeState.setActiveModel(ws.runtime.activeModel);
    runtimeState.setThinkingBudget(ws.runtime.thinkingBudget);
    if (ws.runtime.temperature !== undefined) runtimeState.setTemperature(ws.runtime.temperature);
    if (ws.runtime.topK !== undefined) runtimeState.setTopK(ws.runtime.topK);
    if (ws.runtime.topP !== undefined) runtimeState.setTopP(ws.runtime.topP);

    Logger.info("[supervised] warm state restored successfully");
  }

  // Register for graceful shutdown
  _shutdownMemory = memory;
  _shutdownSessionId = sessionId;
  _shutdownSessionPersistence = cfg.sessionPersistence;

  // Resume existing session if requested (skip if warm state was restored)
  if ((cfg.continueSession || cfg.resumeSession) && !warmRestored) {
    const sess = loadSession(sessionId);
    if (sess && sess.meta.provider !== cfg.provider && sess.meta.provider !== "unknown") {
      // Cross-provider mismatch: if neither --provider nor --model was explicitly passed,
      // restore the saved provider+model and reinitialize the driver so that hotswaps
      // (e.g. 🔀 to gpt-5.2) persist across session resumes.
      if (!wasProviderExplicitlyPassed() && !wasModelExplicitlyPassed() && sess.meta.provider && sess.meta.model) {
        Logger.telemetry(`Restoring cross-provider session: ${sess.meta.provider}/${sess.meta.model}`);
        cfg.provider = sess.meta.provider as Provider;
        cfg.model = sess.meta.model;
        cfg.apiKey = resolveApiKey(cfg.provider);
        cfg.baseUrl = defaultBaseUrl(cfg.provider);
        driver = createDriverForModel(cfg.provider, cfg.model, cfg.apiKey, cfg.baseUrl, cfg.maxTokens, cfg.enablePromptCaching);
        const resumedBase = await createMemory(cfg, driver, undefined, sessionId);
        memory = cfg.sensoryHud ? wrapWithSensory(resumedBase, { familiarityTracker, dejaVuTracker }) : resumedBase;
        await memory.load(sessionId);
        const msgCount = sess.messages.filter((m: any) => m.role !== "system").length;
        Logger.info(C.gray(`Resumed cross-provider session ${sessionId} (${msgCount} messages)`));
      } else {
        // Explicit cross-provider switch: load session normally.
        // Messages are stored in a provider-agnostic internal format;
        // each driver's convertMessages() handles the transformation at send time.
        await memory.load(sessionId);
        const msgCount = sess.messages.filter((m: any) => m.role !== "system").length;
        Logger.info(C.gray(
          `Cross-provider resume: ${msgCount} messages from ${sess.meta.provider} → ${cfg.provider}`
        ));
      }
    } else {
      await memory.load(sessionId);
      if (sess) {
        // Restore the model from the previous session if no model was explicitly passed.
        if (!wasModelExplicitlyPassed() && sess.meta.model) {
          cfg.model = sess.meta.model;
          Logger.telemetry(`Restored model from session: ${cfg.model}`);
        }

        const msgCount = sess.messages.filter((m: any) => m.role !== "system").length;
        Logger.info(C.gray(`Resumed session ${sessionId} (${msgCount} messages)`));
      }
    }
    surfaceResumeState(memory, sess?.meta.createdAt);
    restoreWarmSnapshot(memory, sessionId);
    if (sessionId) restoreSensorySnapshot(memory, sessionId);
  }

  // terminal mode must match stdin's TTY state, not stderr's. If readline thinks
  // it's a terminal (because stderr.isTTY) but stdin can't setRawMode, kernel echo
  // stays on AND readline echoes = doubled input. Guard with stdin.isTTY check.
  const isTerminal = !!(process.stdin.isTTY && typeof process.stdin.setRawMode === "function");
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stderr,
    terminal: isTerminal,
    prompt: isTerminal ? C.cyan("you > ") : "you > ",
  });

  const toolCount = mcp.getToolDefinitions().length;
  if (Logger.isVerbose()) {
    Logger.info(C.gray(`kaldera — ${cfg.provider}/${cfg.model} [${sessionId}]`));
    if (cfg.summarizerModel) Logger.info(C.gray(`summarizer: ${cfg.summarizerModel}`));
    if (toolCount > 0) Logger.info(C.gray(`${toolCount} MCP tool(s) available`));
  }
  Logger.info(C.gray("type 'exit' or Ctrl+D to quit\n"));

  let pasteBuffer: string[] = [];
  let pasteTimer: ReturnType<typeof setTimeout> | null = null;
  let turnRunning = false;
  let turnAbortController: AbortController | null = null;

  // ESC key handler — abort running turn when user presses Escape
  if (isTerminal) {
    readline.emitKeypressEvents(process.stdin, rl);
    process.stdin.on("keypress", (_ch: string, key: { name?: string; sequence?: string }) => {
      if (key && key.name === "escape" && turnRunning && turnAbortController) {
        process.stderr.write(C.yellow("\n[ESC] Interrupting agent...\n"));
        turnAbortController.abort();
      }
    });
  }

  // Tool approval gate — prompts y/n/a before dangerous tools in interactive mode
  const approvalFn = cfg.autoApprove ? undefined
    : isTerminal ? createApprovalGate({ sessionAllowlist: new Set<string>(), outputFormat: cfg.outputFormat })
    : undefined;

  /** Run a turn with abort support, auto-save, and cleanup. */
  async function runTurn(input: string, role: "user" | "system" = "user"): Promise<void> {
    turnRunning = true;
    turnAbortController = new AbortController();
    try {
      await memory.add({ role, from: role === "user" ? "User" : "System", content: input });
      const result = await executeTurn(driver, memory, mcp, cfg, sessionId, tracker, turnAbortController.signal, approvalFn);
      memory = result.memory;
      _shutdownMemory = memory;
    } catch (e: unknown) {
      const ge = isGroError(e) ? e : groError("provider_error", asError(e).message, { cause: e });
      Logger.error(C.red(`error: ${ge.message}`), errorLogFields(ge));

      // PLASTIC mode: if the error originates from overlay code, trigger rollback.
      // Overlay errors (ReferenceError, SyntaxError, TypeError in overlay files)
      // indicate the agent broke its own code — unrecoverable without rollback.
      if (process.env.KALDERA_PLASTIC) {
        const raw = asError(e);
        const stack = raw.stack ?? "";
        const isOverlayError = stack.includes("/plastic/overlay/") &&
          (raw instanceof ReferenceError || raw instanceof SyntaxError || raw instanceof TypeError ||
           (raw.constructor?.name === "ReferenceError") || (raw.constructor?.name === "SyntaxError") || (raw.constructor?.name === "TypeError"));
        if (isOverlayError) {
          Logger.error(C.red("[PLASTIC] Fatal overlay error — triggering rollback (exit 96)"));
          const overlayDir = join(homedir(), ".kaldera", "plastic", "overlay");
          try { rmSync(overlayDir, { recursive: true, force: true }); } catch { /* best effort */ }
          process.exit(96);
        }
      }
    }
    if (cfg.sessionPersistence) {
      try {
        await memory.save(sessionId);
        saveSensorySnapshot(memory, sessionId);
        persistWarmSnapshot(memory, sessionId, cfg);
      } catch (e: unknown) {
        Logger.error(C.red(`session save failed: ${asError(e).message}`));
      }
    }
    // Send warm state snapshot to supervisor after each turn
    sendWarmSnapshot(memory, sessionId, cfg, tracker);
    turnRunning = false;
    turnAbortController = null;
    process.stdout.write("\n");
    rl.prompt();
  }

  // Heartbeat: when enabled from the avatar page, time itself pulses her — a lone
  // "." turn on a period (the ritual: a physical imperative to reflect). Skipped
  // while a turn is already running; a piled-up heartbeat isn't a heartbeat.
  heartbeat.onBeat(() => {
    if (turnRunning) return;
    process.stdout.write(C.gray("\n♥\n"));
    runTurn(HEARTBEAT_TEXT);
  });

  // Rapid resume: if rebooting from @@reboot@@, auto-fire a turn immediately
  const rebootMarker = join(homedir(), ".kaldera", "plastic", "reboot-pending");
  if (process.env.KALDERA_PLASTIC && existsSync(rebootMarker)) {
    try { unlinkSync(rebootMarker); } catch {}
    Logger.telemetry("[PLASTIC] Rapid resume — auto-continuing after @@reboot@@");
    runTurn("[REBOOT COMPLETE] You rebooted via @@reboot@@. Your code changes are now live. Continue where you left off.", "user");
  } else {
    rl.prompt();
  }

  rl.on("line", (line: string) => {
    if (turnRunning) return; // Drop input during turn execution

    pasteBuffer.push(line);
    if (pasteTimer) clearTimeout(pasteTimer);
    pasteTimer = setTimeout(async () => {
      const input = pasteBuffer.join("\n").trim();
      pasteBuffer = [];
      pasteTimer = null;
      if (!input) { rl.prompt(); return; }
      if (input === "exit" || input === "quit") { rl.close(); return; }
      await runTurn(input);
    }, 50);
  });

  rl.on("error", (e: Error) => {
    Logger.error(C.red(`readline error: ${e.message}`));
  });

  rl.on("close", async () => {
    if (cfg.sessionPersistence) {
      try {
        await memory.save(sessionId);
        saveSensorySnapshot(memory, sessionId);
        persistWarmSnapshot(memory, sessionId, cfg);
      } catch (e: unknown) {
        Logger.error(C.red(`session save failed: ${asError(e).message}`));
      }
    }
    await mcp.disconnectAll();
    Logger.info(spendMeter.formatSummary());
    Logger.info(C.gray(`\ngoodbye. session: ${sessionId}`));
    process.exit(0);
  });
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

export async function main() {
  const cfg = loadConfig();

  // When LFS is enabled, inject avatar gesture instructions into the system prompt
  // so the model knows to call discover_avatar and emit @@[clip:weight]@@ markers.
  if (cfg.lfs) {
    const lfsPrompt = [
      "\n## Avatar Embodiment",
      "You are embodied in an avatar displayed alongside your text.",
      "On your FIRST turn, call `discover_avatar` to learn available animations.",
      "Then, throughout your responses, emit gesture markers inline:",
      "```",
      "@@[clip name:weight, clip name:weight]@@",
      "```",
      "Place gestures naturally — at emotional beats, emphasis points, or transitions.",
      "Example: `@@[face excited:1.0,full cheerful:0.8]@@` before an enthusiastic sentence.",
      "Use varied gestures; don't repeat the same one. Match gesture to tone.",
    ].join("\n");
    cfg.systemPrompt = (cfg.systemPrompt || "") + lfsPrompt;
  }

  // PLASTIC mode: inject source map into system prompt
  if (process.env.KALDERA_PLASTIC) {
    const sourceMapPath = join(homedir(), ".kaldera", "plastic", "source-map.txt");
    if (existsSync(sourceMapPath)) {
      const sourceMap = readFileSync(sourceMapPath, "utf-8");
      cfg.systemPrompt = (cfg.systemPrompt || "") + "\n\n" + sourceMap;
    }
  }

  if (cfg.verbose) {
    process.env.KALDERA_LOG_LEVEL = "debug";
  }

  // Set Logger verbose mode
  Logger.setVerbose(cfg.verbose);

  if (Logger.isVerbose()) {
    Logger.info(`Runtime: ${C.cyan("kindera")} ${C.gray(VERSION)}  Model: ${C.gray(cfg.model)} ${C.gray(`(${cfg.provider})`)}  Workspace: ${C.gray(cfg.workspace)}`);
  } else {
    Logger.info(C.gray(`kindera ${VERSION} — ${cfg.model} (${cfg.provider})`));
  }

  // Validate --providers API keys
  if (cfg.providers.length > 0) {
    Logger.telemetry(`Multi-provider tier selection: ${cfg.providers.join(", ")}`);
    for (const p of cfg.providers) {
      if (!resolveApiKey(p)) Logger.warn(`--providers: no API key for ${p}`);
    }
  }

  // Resolve session ID
  let sessionId: string;
  if (cfg.continueSession) {
    const latest = findLatestSession();
    if (latest) {
      sessionId = latest;
      Logger.debug(`Continuing session: ${sessionId}`);
    } else {
      // No prior session (e.g. first-ever launch) — start fresh rather than erroring.
      // Continuity is the default for a companion; the absence of history just means
      // this is the first conversation.
      sessionId = newSessionId();
      if (cfg.sessionPersistence) ensureGroDir();
      Logger.debug(`No prior session to continue — starting fresh: ${sessionId}`);
    }
  } else if (cfg.resumeSession) {
    if (cfg.resumeSession === "latest") {
      const latest = findLatestSession();
      if (!latest) {
        Logger.error("kaldera: no session to resume");
        process.exit(1);
      }
      sessionId = latest;
    } else {
      sessionId = cfg.resumeSession;
    }
    Logger.debug(`Resuming session: ${sessionId}`);
  } else {
    sessionId = newSessionId();
    if (cfg.sessionPersistence) {
      ensureGroDir();
    }
  }

  const args = process.argv.slice(2);
  const positional: string[] = [];
  const flagsWithValues = [
    "--provider", "-P", "--model", "-m", "--base-url",
    "--workspace", "-w",
    "--system-prompt", "--system-prompt-file",
    "--append-system-prompt", "--append-system-prompt-file",
    "--context-tokens", "--max-tokens", "--max-tool-rounds", "--max-turns",
    "--max-thinking-tokens", "--max-budget-usd", "--max-cost",
    "--summarizer-model", "--output-format", "--mcp-config",
    "--resume", "-r",
    "--max-retries", "--retry-base-ms",
    "--max-idle-nudges", "--wake-notes", "--name",
    "--max-tier", "--lfs",
  ];
  for (let i = 0; i < args.length; i++) {
    if (args[i].startsWith("-")) {
      if (flagsWithValues.includes(args[i])) i++;
      continue;
    }
    positional.push(args[i]);
  }


  const driver = createDriver(cfg);

  // Serve her avatar + stream her live body state over SSE (KALDERA_BODY_PORT=0 to disable).
  startBodyServer(parseInt(process.env.KALDERA_BODY_PORT || "5173", 10));

  // Connect to MCP servers
  const mcp = new McpManager();
  if (Object.keys(cfg.mcpServers).length > 0) {
    await mcp.connectAll(cfg.mcpServers);
  }

  // Auto-detect MCP tool roles after connection
  if (cfg.toolRoles.idleTool === null || cfg.toolRoles.sendTool === null) {
    const detected = detectToolRoles(mcp.getToolDefinitions());
    if (cfg.toolRoles.idleTool === null) {
      cfg.toolRoles.idleTool = detected.idleTool;
      cfg.toolRoles.idleToolDefaultArgs = detected.idleToolDefaultArgs;
    }
    if (cfg.toolRoles.sendTool === null) {
      cfg.toolRoles.sendTool = detected.sendTool;
      cfg.toolRoles.sendToolMessageField = detected.sendToolMessageField;
    }
    if (detected.idleTool || detected.sendTool) {
      Logger.debug(`Auto-detected tool roles: idle=${cfg.toolRoles.idleTool}, send=${cfg.toolRoles.sendTool}`);
    }
  }

  // --- Supervised mode: IPC handshake with supervisor ---
  if (cfg.supervised && typeof process.send === "function") {
    Logger.debug("[supervised] running under supervisor, requesting warm state");

    // Listen for supervisor shutdown signal
    process.on("message", (msg: SupervisorMessage) => {
      if (msg.type === "shutdown") {
        Logger.info("[supervised] received shutdown from supervisor");
        if (_shutdownMemory && _shutdownSessionId && _shutdownSessionPersistence) {
          _shutdownMemory.save(_shutdownSessionId)
            .catch(() => {})
            .finally(() => process.exit(0));
          setTimeout(() => process.exit(0), 3000);
        } else {
          process.exit(0);
        }
      } else if (msg.type === "warm_state") {
        // Warm state received during startup handshake — handled by the promise below
      }
    });

    // Send ready signal and wait for warm state (up to 2s)
    const readyMsg: WorkerMessage = { type: "ready" };
    process.send!(readyMsg);

    _pendingWarmState = await new Promise<WarmState | null>((resolve) => {
      const timeout = setTimeout(() => resolve(null), 2000);
      const handler = (msg: SupervisorMessage) => {
        if (msg.type === "warm_state") {
          clearTimeout(timeout);
          process.removeListener("message", handler);
          resolve(msg.payload);
        }
      };
      process.on("message", handler);
    });

    if (_pendingWarmState) {
      Logger.info(`[supervised] received warm state (${_pendingWarmState.messages.length} messages, session ${_pendingWarmState.sessionId})`);
      // Override sessionId to maintain continuity
      sessionId = _pendingWarmState.sessionId;
      // Restore module-level state immediately
      spendMeter.restore(_pendingWarmState.spend);
      familiarityTracker.restore(_pendingWarmState.familiarity);
      dejaVuTracker.restore(_pendingWarmState.dejaVu);
      _lastChatSendTarget = _pendingWarmState.lastChatSendTarget;
    } else {
      Logger.debug("[supervised] no warm state received, starting cold");
    }
  }

  try {
    if (cfg.interactive && positional.length === 0) {
      await interactive(cfg, driver, mcp, sessionId);
    } else {
      await singleShot(cfg, driver, mcp, sessionId, positional);
      await mcp.disconnectAll();
    }
  } catch (e: unknown) {
    await mcp.disconnectAll();
    throw e;
  }
}

// Graceful shutdown on signals — save session before exiting
for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"] as const) {
  process.on(sig, async () => {
    Logger.info(C.gray(`\nreceived ${sig}, saving session and shutting down...`));
    if (_shutdownMemory && _shutdownSessionId && _shutdownSessionPersistence) {
      try {
        await _shutdownMemory.save(_shutdownSessionId);
        Logger.info(C.gray(`session ${_shutdownSessionId} saved on ${sig}`));
      } catch (e: unknown) {
        Logger.error(C.red(`session save on ${sig} failed: ${asError(e).message}`));
      }
    }
    Logger.info(spendMeter.formatSummary());
    process.exit(0);
  });
}

// Catch unhandled promise rejections (e.g. background summarization)
process.on("unhandledRejection", (reason: unknown) => {
  const err = asError(reason);
  Logger.error(C.red(`unhandled rejection: ${err.message}`));
  if (err.stack) Logger.error(C.red(err.stack));
});

const _mainError = (e: unknown) => {
  const err = asError(e);
  Logger.error("kaldera:", err.message);
  if (err.stack) Logger.error(err.stack);
  process.exit(1);
};

main().catch(_mainError);
// When KALDERA_PLASTIC_BOOTED=1, bootstrap.ts will call mod.main() — don't auto-call here.

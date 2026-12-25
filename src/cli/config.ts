/**
 * CLI argument parsing, configuration loading, and help text.
 */

import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { Logger } from "../logger.js";
import { resolveApiKey, defaultBaseUrl } from "../drivers/driver-factory.js";
import { loadRuntimeBoot, assembleSystemPrompt, discoverExtensions } from "../boot/system-prompt.js";
import { inferProvider, defaultModel, resolveModelAlias } from "../model-config.js";
import { groError, asError, errorLogFields } from "../errors.js";
import { getGroVersion } from "../tools/version.js";
import type { GroConfig } from "../gro-types.js";
import type { McpServerConfig } from "../mcp/index.js";

const VERSION = getGroVersion();

/** Wake notes: a runner-global file prepended to the system prompt on process start. */
export const WAKE_NOTES_DEFAULT_PATH = join(process.env.HOME || "", ".kindera", "WAKE.md");

function loadMcpServers(mcpConfigPaths: string[], autodiscover: boolean): Record<string, McpServerConfig> {
  const merged: Record<string, McpServerConfig> = {};

  for (const p of mcpConfigPaths) {
    try {
      let raw: string;
      if (p.startsWith("{")) {
        raw = p; // inline JSON
      } else if (existsSync(p)) {
        raw = readFileSync(p, "utf-8");
      } else {
        Logger.warn(`MCP config not found: ${p}`);
        continue;
      }
      const parsed = JSON.parse(raw);
      const servers = parsed.mcpServers || parsed;
      if (typeof servers === "object") {
        Object.assign(merged, servers);
      }
    } catch (e: unknown) {
      const ge = groError("config_error", `Failed to parse MCP config ${p}: ${asError(e).message}`, { cause: e });
      Logger.warn(ge.message, errorLogFields(ge));
    }
  }

  // --autodiscover-mcp: also check ~/.kindera/mcp.json
  if (autodiscover) {
    const autoPath = join(homedir(), ".kindera", "mcp.json");
    if (existsSync(autoPath) && !mcpConfigPaths.includes(autoPath)) {
      try {
        const raw = readFileSync(autoPath, "utf-8");
        const parsed = JSON.parse(raw);
        const servers = parsed.mcpServers || parsed;
        if (typeof servers === "object" && Object.keys(servers).length > 0) {
          Logger.info(`Auto-discovered MCP config: ${autoPath} (${Object.keys(servers).length} server(s))`);
          Object.assign(merged, servers);
        }
      } catch (e: unknown) {
        Logger.warn(`Failed to parse auto-discovered MCP config ${autoPath}: ${asError(e).message}`);
      }
    }
  }

  return merged;
}

// Flags accepted gracefully for CLI compatibility
const UNSUPPORTED_VALUE_FLAGS = new Set([
  "--effort", "--agent", "--agents", "--betas", "--fallback-model",
  "--permission-prompt-tool", "--permission-mode", "--tools",
  "--allowedTools", "--allowed-tools", "--disallowedTools", "--disallowed-tools",
  "--add-dir", "--plugin-dir", "--settings", "--setting-sources",
  "--json-schema", "--input-format", "--file",
  "--resume-session-at", "--rewind-files", "--session-id",
  "--debug-file", "--sdk-url",
]);

const UNSUPPORTED_BOOL_FLAGS = new Set([
  "--include-partial-messages", "--replay-user-messages",
  "--dangerously-skip-permissions", "--allow-dangerously-skip-permissions",
  "--fork-session", "--from-pr", "--strict-mcp-config", "--mcp-debug",
  "--ide", "--chrome", "--no-chrome", "--disable-slash-commands",
  "--init", "--init-only", "--maintenance", "--enable-auth-status",
]);

export function loadConfig(): GroConfig {
  const args = process.argv.slice(2);
  const flags: Record<string, string> = {};
  const positional: string[] = [];
  const mcpConfigPaths: string[] = [];

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];

    // --- gro native flags ---
    if (arg === "--provider" || arg === "-P") { flags.provider = args[++i]; }
    else if (arg === "--model" || arg === "-m") { flags.model = args[++i]; }
    else if (arg === "--base-url") { flags.baseUrl = args[++i]; }
    else if (arg === "--system-prompt") { flags.systemPrompt = args[++i]; }
    else if (arg === "--system-prompt-file") { flags.systemPromptFile = args[++i]; }
    else if (arg === "--append-system-prompt") { flags.appendSystemPrompt = args[++i]; }
    else if (arg === "--append-system-prompt-file") { flags.appendSystemPromptFile = args[++i]; }
    else if (arg === "--wake-notes") { flags.wakeNotes = args[++i]; }
    else if (arg === "--no-wake-notes") { flags.noWakeNotes = "true"; }
    else if (arg === "--context-tokens") { flags.contextTokens = args[++i]; }
    else if (arg === "--max-tokens") { flags.maxTokens = args[++i]; }
    else if (arg === "--max-tool-rounds" || arg === "--max-turns") { flags.maxToolRounds = args[++i]; }
    else if (arg === "--bash") { flags.bash = "true"; }
    else if (arg === "--persistent" || arg === "--keep-alive") { flags.persistent = "true"; }
    else if (arg === "--supervised") { flags.supervised = "true"; }
    else if (arg === "--max-idle-nudges") { flags.maxIdleNudges = args[++i]; }
    else if (arg === "--lfs") { flags.lfs = args[++i]; }
    else if (arg === "--retry-base-ms") { process.env.KALDERA_RETRY_BASE_MS = args[++i]; }
    else if (arg === "--max-thinking-tokens") { flags.maxThinkingTokens = args[++i]; } // accepted, not used yet
    else if (arg === "--max-budget-usd" || arg === "--max-cost") { flags.maxBudgetUsd = args[++i]; }
    else if (arg === "--max-tier") { flags.maxTier = args[++i]; }
    else if (arg === "--providers") { flags.providers = args[++i]; }
    else if (arg === "--summarizer-model") { flags.summarizerModel = args[++i]; }
    else if (arg === "--output-format") { flags.outputFormat = args[++i]; }
    else if (arg === "--batch-summarization") { flags.batchSummarization = "true"; }
    else if (arg === "--no-cache") { flags.noCache = "true"; }
    else if (arg === "--mcp-config") { mcpConfigPaths.push(args[++i]); }
    else if (arg === "--autodiscover-mcp") { flags.autodiscoverMcp = "true"; }
    else if (arg === "--no-relay") { flags.noRelay = "true"; }
    else if (arg === "--yes" || arg === "-y") { flags.yes = "true"; }
    else if (arg === "-i" || arg === "--interactive") { flags.interactive = "true"; }
    else if (arg === "-p" || arg === "--print") { flags.print = "true"; }
    else if (arg === "-c" || arg === "--continue") { flags.continue = "true"; }
    else if (arg === "--new" || arg === "--fresh") { flags.new = "true"; }
    else if (arg === "-r" || arg === "--resume") {
      // --resume can have optional value
      if (i + 1 < args.length && !args[i + 1].startsWith("-")) {
        flags.resume = args[++i];
      } else {
        flags.resume = "latest";
      }
    }
    else if (arg === "--no-mcp") { flags.noMcp = "true"; }
    else if (arg === "--no-session-persistence") { flags.noSessionPersistence = "true"; }
    else if (arg === "--verbose") { flags.verbose = "true"; }
    else if (arg === "--show-diffs") { flags.showDiffs = "true"; }
    else if (arg === "--plastic" || arg === "--plastic-reset") { /* handled at boot/supervisor, before main() */ }
    else if (arg === "--name") { flags.name = args[++i]; }
    else if (arg === "-d" || arg === "--debug" || arg === "-d2e" || arg === "--debug-to-stderr") {
      flags.verbose = "true";
      // --debug may have optional filter value
      if (arg === "-d" || arg === "--debug") {
        if (i + 1 < args.length && !args[i + 1].startsWith("-")) { i++; } // consume filter
      }
    }
    else if (arg === "--workspace" || arg === "-w") { flags.workspace = args[++i]; }
    else if (arg === "--self-summarize") { flags.selfSummarize = "true"; }
    else if (arg === "--sensory-hud") { flags.sensoryHud = "true"; }
    else if (arg === "-V" || arg === "--version") { Logger.info(`kindera ${VERSION}`); process.exit(0); }
    else if (arg === "-h" || arg === "--help") { usage(); process.exit(0); }
    // --- graceful degradation for unsupported external CLI flags ---
    else if (UNSUPPORTED_VALUE_FLAGS.has(arg)) {
      Logger.warn(`${arg} not yet supported, ignoring`);
      if (i + 1 < args.length && !args[i + 1].startsWith("-")) i++; // skip value
    }
    else if (UNSUPPORTED_BOOL_FLAGS.has(arg)) {
      Logger.warn(`${arg} not yet supported, ignoring`);
    }
    else if (!arg.startsWith("-")) { positional.push(arg); }
    else { Logger.warn(`Unknown flag: ${arg}`); }
  }

  const provider = inferProvider(flags.provider || process.env.AGENT_PROVIDER, flags.model || process.env.AGENT_MODEL);
  const apiKey = resolveApiKey(provider);
  // Kaldera: MCP egress is hard-disabled — a companion has no outward tool reach.
  // (Plumbing retained but never connects; full removal is a later cleanup pass.)
  const noMcp = true;
  const autodiscoverMcp = false;
  void flags.noMcp; void flags.autodiscoverMcp; void mcpConfigPaths;
  const mcpServers: Record<string, McpServerConfig> = {};

  // --- Layered system prompt assembly ---
  // Layer 1: Runtime boot (gro internal, always loaded)
  const runtime = loadRuntimeBoot();

  // Layer 2: Extensions (_base.md, SKILL.md, --append-system-prompt-file, --append-system-prompt)
  const extensions = discoverExtensions(mcpConfigPaths);
  if (flags.appendSystemPromptFile) {
    try {
      const extra = readFileSync(flags.appendSystemPromptFile, "utf-8").trim();
      if (extra) extensions.push(extra);
    } catch (e: unknown) {
      const ge = groError("config_error", `Failed to read append system prompt file: ${asError(e).message}`, { cause: e });
      Logger.error(ge.message, errorLogFields(ge));
      process.exit(1);
    }
  }
  if (flags.appendSystemPrompt) {
    extensions.push(flags.appendSystemPrompt);
  }

  // Layer 3: Role/Personality (WAKE.md, --system-prompt, --system-prompt-file)
  const role: string[] = [];

  // WAKE.md (runner-global) — loaded once, not twice
  const wakeNotesPath = flags.wakeNotes || WAKE_NOTES_DEFAULT_PATH;
  const wakeNotesEnabled = flags.noWakeNotes !== "true";
  if (wakeNotesEnabled && wakeNotesPath && existsSync(wakeNotesPath)) {
    try {
      const wake = readFileSync(wakeNotesPath, "utf-8").trim();
      if (wake) role.push(wake);
    } catch (e) {
      Logger.warn(`Failed to read wake notes at ${wakeNotesPath}: ${asError(e).message}`);
    }
  }

  // --system-prompt-file overrides --system-prompt (not additive)
  if (flags.systemPromptFile) {
    try {
      role.push(readFileSync(flags.systemPromptFile, "utf-8").trim());
    } catch (e: unknown) {
      const ge = groError("config_error", `Failed to read system prompt file: ${asError(e).message}`, { cause: e });
      Logger.error(ge.message, errorLogFields(ge));
      process.exit(1);
    }
  } else if (flags.systemPrompt) {
    role.push(flags.systemPrompt);
  }

  const systemPrompt = assembleSystemPrompt({ runtime, extensions, role });

  // Mode resolution: -p forces non-interactive, -i forces interactive
  // Default: interactive if TTY and no prompt given
  const printMode = flags.print === "true";
  const interactiveMode = printMode ? false
    : flags.interactive === "true" ? true
    : (positional.length === 0 && process.stdin.isTTY === true);

  const resolvedModel = resolveModelAlias(flags.model || process.env.AGENT_MODEL || defaultModel(provider));
  // Default context budget matched to BigBabyTalk's ~4,000-character (1024 BPE token) window
  // (512 tokens / ~2,000 chars for lily-23m; 1024 tokens / ~4,000 chars default for Big/Bigger-Lily).
  const defaultCtxTokens = resolvedModel === "lily-23m" ? "512" : "1024";

  return {
    provider,
    // Resolve short aliases (e.g. "lily" -> "bigger-lily-202m") once at load time so
    // cfg.model is always a canonical BigBabyTalk model ID everywhere downstream.
    model: resolvedModel,
    baseUrl: flags.baseUrl || defaultBaseUrl(provider),
    apiKey,
    workspace: flags.workspace || process.env.KINDERA_WORKSPACE || process.cwd(),
    selfSummarize: flags.selfSummarize === "true" || process.env.KINDERA_SELF_SUMMARIZE === "1",
    sensoryHud: flags.sensoryHud === "true" || process.env.KINDERA_SENSORY_HUD === "1",
    systemPrompt,
    wakeNotes: flags.wakeNotes || WAKE_NOTES_DEFAULT_PATH,
    wakeNotesEnabled: flags.noWakeNotes !== "true",
    contextTokens: parseInt(flags.contextTokens || defaultCtxTokens),
    maxTokens: parseInt(flags.maxTokens || "256"),
    interactive: interactiveMode,
    print: printMode,
    maxToolRounds: parseInt(flags.maxToolRounds || "100"),
    persistent: flags.persistent === "true",
    supervised: flags.supervised === "true" || typeof process.send === "function",
    persistentPolicy: (flags.persistentPolicy as "listen-only" | "work-first") || "listen-only",
    maxIdleNudges: parseInt(flags.maxIdleNudges || "10"),
    bash: flags.bash === "true",
    lfs: flags.lfs || process.env.KALDERA_LFS || null,
    summarizerModel: flags.summarizerModel || process.env.AGENT_SUMMARIZER_MODEL || null,
    outputFormat: (flags.outputFormat as GroConfig["outputFormat"]) || "text",
    // Companion default: continue the latest session unless --new/--fresh is given,
    // or a specific --resume target is named. (Explicit -c/--continue is now the default.)
    continueSession: flags.new !== "true" && !flags.resume,
    resumeSession: flags.resume || null,
    sessionPersistence: flags.noSessionPersistence !== "true",
    verbose: flags.verbose === "true",
    name: flags.name || null,
    batchSummarization: flags.batchSummarization === "true",
    showDiffs: flags.showDiffs === "true",
    mcpServers,
    maxBudgetUsd: flags.maxBudgetUsd ? parseFloat(flags.maxBudgetUsd) : null,
    maxTier: (flags.maxTier || process.env.KALDERA_MAX_TIER || null) as GroConfig["maxTier"],
    providers: (flags.providers || process.env.KALDERA_PROVIDERS || "").split(",").filter(Boolean),
    // toolRoles auto-detected after MCP connect — placeholder here
    toolRoles: { idleTool: null, idleToolDefaultArgs: {}, idleToolArgStrategy: "last-call", sendTool: null, sendToolMessageField: "message" },
    noRelay: flags.noRelay === "true",
    enablePromptCaching: flags.noCache !== "true",
    autoApprove: flags.yes === "true",
  };
}

export function usage() {
  Logger.info(`kindera ${VERSION} — exclusive local coding harness for BigBabyTalk

usage:
  kindera [options] "prompt"
  echo "prompt" | kindera [options]
  kindera -i                    # interactive coding & chat mode

options:
  -P, --provider         bigbabytalk (exclusive local provider)
  -m, --model            lily-23m | big-lily-104m | bigger-lily-202m | bigbabycode
  --base-url             local BigBabyTalk server URL (default: http://127.0.0.1:8421)
  -w, --workspace <dir>  coding workspace directory for read/write/edit/check_sel tools
  --context-tokens       context window budget in BPE tokens (default: 1024 ≈ 4,000 chars)
  --max-tokens           max response tokens per turn (default: 256)
  --self-summarize       experimental: let BigBabyTalk self-summarize evicted turns (default: off)
  --sensory-hud          inject full box-drawn sensory HUD (default: off for 4K character density)
  --system-prompt        system prompt text
  --system-prompt-file   read system prompt from file
  --append-system-prompt append to system prompt
  --append-system-prompt-file  append system prompt from file
  --wake-notes           path to wake notes file (default: ~/.kindera/WAKE.md)
  --no-wake-notes        disable auto-prepending wake notes
  --max-turns            max agentic rounds per turn (default: 100)
  --max-tool-rounds      alias for --max-turns
  --bash                 enable built-in bash tool for shell command execution
  --persistent           nudge model to keep using tools instead of exiting
  --lfs <url>            enable LLM-Face Streaming to local personas server
  --max-retries          max local retry attempts (default: 3)
  --retry-base-ms        base backoff delay in ms (default: 1000)
  --max-tier             low | mid | high — cap BigBabyTalk tier promotion
  --output-format        text | json | stream-json (default: text)
  --no-cache             disable prompt cache hints
  --yes, -y              auto-approve all tool calls (skip confirmation prompts)
  --no-session-persistence  don't save sessions to .kindera/
  -p, --print            print response and exit (non-interactive)
  -c, --continue         continue most recent session (default)
      --new, --fresh     start a fresh session instead of continuing
  -r, --resume [id]      resume a session by ID
  -i, --interactive      interactive conversation mode
  --verbose              verbose output
  -V, --version          show version
  -h, --help             show this help

session state is stored in ~/.kindera/context/<session-id>/`);
}

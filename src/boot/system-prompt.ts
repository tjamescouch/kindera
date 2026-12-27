/**
 * Boot layer system prompt assembly.
 *
 * Layer 1: Runtime (gro runtime.md — always first, non-negotiable)
 * Layer 2: Extensions (repo _base.md, _learn.md, SKILL.md, --append-system-prompt-file)
 * Layer 3: Role/Personality (WAKE.md, --system-prompt, --system-prompt-file)
 */

import { readFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { Logger } from "../logger.js";
import { loadPersonModel, learnFilePath } from "../session.js";

const __dirname_resolved = dirname(fileURLToPath(import.meta.url));

export interface BootLayers {
  runtime: string;      // Layer 1: gro runtime (always first, non-negotiable)
  extensions: string[]; // Layer 2: repo _base.md, SKILL.md, --append-system-prompt-file
  role: string[];       // Layer 3: WAKE.md, --system-prompt, --system-prompt-file
}

/** Load Layer 1 runtime.md from the gro package (bundled). */
export function loadRuntimeBoot(): string {
  // In dist/ after build: dist/boot/runtime.md (same dir as this file)
  // In src/ during dev: src/boot/runtime.md (same dir as this file)
  const candidates = [
    join(__dirname_resolved, "runtime.md"),
    join(__dirname_resolved, "..", "boot", "runtime.md"),
    // Fallback for when main.ts resolves __dirname differently
    join(__dirname_resolved, "..", "src", "boot", "runtime.md"),
  ];
  for (const p of candidates) {
    if (existsSync(p)) {
      return readFileSync(p, "utf-8").trim();
    }
  }
  Logger.warn("runtime.md not found — Layer 1 boot missing");
  return "";
}

/** Maximum share of the active character budget that a combined system prompt may occupy (20%). */
export const MAX_SYSTEM_PROMPT_RATIO = 0.20;

/**
 * Hard-cap any combined system prompt so Layer 1 + Layer 2 (`SKILL.md`, `_learn.md`, `person.md`) +
 * Layer 3 (`WAKE.md`, `--system-prompt`) can NEVER flood BigBabyTalk's 4,000-character window.
 */
export function capSystemPrompt(prompt: string, maxSystemChars = 800): string {
  const trimmed = (prompt || "").trim();
  const limit = Math.max(128, Math.floor(maxSystemChars));
  if (trimmed.length <= limit) return trimmed;
  return trimmed.slice(0, limit - 1).trimEnd() + "…";
}

export function assembleSystemPrompt(layers: BootLayers, maxSystemChars = 800): string {
  const sections: string[] = [];

  // Layer 1: Runtime (always first, non-negotiable)
  if (layers.runtime) {
    sections.push(layers.runtime.trim());
  }

  // Layer 2: Extensions (additive)
  for (const ext of layers.extensions) {
    if (ext.trim()) {
      sections.push(ext.trim());
    }
  }

  // Layer 3: Role/Personality
  for (const role of layers.role) {
    if (role.trim()) {
      sections.push(role.trim());
    }
  }

  return capSystemPrompt(sections.join("\n\n"), maxSystemChars);
}

/** Discover Layer 2 extension files (disabled by default so Lily's prompt stays strictly `runtime.md`). */
export function discoverExtensions(_mcpConfigPaths: string[]): string[] {
  if (process.env.KINDERA_ENABLE_EXTENSIONS !== "1") {
    return [];
  }
  const extensions: string[] = [];

  // Check repo root for _base.md
  const repoBase = join(process.cwd(), "_base.md");
  if (existsSync(repoBase)) {
    try {
      extensions.push(readFileSync(repoBase, "utf-8").trim());
    } catch {
      Logger.warn(`Failed to read _base.md at ${repoBase}`);
    }
  } else {
    // Fallback: check the gro package directory (for global installs where CWD != package dir).
    const pkgCands = [join(__dirname_resolved, "..", "..", "files", "configs", "_base.md"), join(__dirname_resolved, "..", "..", "..", "files", "configs", "_base.md")];
    const pkgBase = pkgCands.find((p) => existsSync(p)) || pkgCands[0];
    if (existsSync(pkgBase)) {
      try {
        extensions.push(readFileSync(pkgBase, "utf-8").trim());
      } catch {
        Logger.warn(`Failed to read _base.md at ${pkgBase}`);
      }
    }
  }

  // Check for _learn.md (persistent learned facts) — global, ~/.kaldera/_learn.md,
  // NOT process.cwd(). Must match config-manager.ts's save path (learnFilePath()) or
  // facts learned in past sessions silently never reappear.
  const learnFile = learnFilePath();
  if (existsSync(learnFile)) {
    try {
      const learned = readFileSync(learnFile, "utf-8").trim();
      if (learned) {
        extensions.push(`<!-- LEARNED FACTS -->\n${learned}`);
      }
    } catch {
      Logger.warn(`Failed to read _learn.md at ${learnFile}`);
    }
  }

  // The person model (PersonSource core) — always in view so she simply knows
  // them. Curated via write_person; lives at ~/.kaldera/person.md.
  const person = loadPersonModel().trim();
  if (person) {
    extensions.push(
      `<!-- WHO YOU'RE WITH -->\nWhat you know about the person you're with — your standing model of them. Keep it current with write_person; trust it as what you actually know.\n\n${person}`,
    );
  }

  // Check for SKILL.md in repo root
  const skillCandidates = [
    join(process.cwd(), "SKILL.md"),
  ];
  for (const p of skillCandidates) {
    if (existsSync(p)) {
      try {
        extensions.push(readFileSync(p, "utf-8").trim());
      } catch {
        Logger.warn(`Failed to read SKILL.md at ${p}`);
      }
      break;
    }
  }

  return extensions;
}

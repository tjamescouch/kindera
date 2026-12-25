/**
 * Workspace-scoped coding tools for BigBabyTalk -> BigBabyCode inside Kindera.
 *
 * Every path is resolved and strictly confined inside `workspaceRoot` (defaults to
 * `process.env.KINDERA_WORKSPACE || process.cwd()`), preventing path traversal outside
 * the active coding workspace.
 */

import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, relative, resolve, sep } from "node:path";

export function resolveWorkspacePath(workspaceRoot: string, relPath: string): string {
  const root = resolve(workspaceRoot);
  const target = resolve(root, relPath || ".");
  if (target !== root && !target.startsWith(root + sep)) {
    throw new Error(`Path "${relPath}" escapes workspace root "${root}"`);
  }
  return target;
}

export const listFilesToolDefinition: any = {
  type: "function",
  function: {
    name: "list_files",
    description: "List files and directories inside the active coding workspace.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Relative directory path inside workspace (default '.')" },
      },
    },
  },
};

export const readFileToolDefinition: any = {
  type: "function",
  function: {
    name: "read_file",
    description: "Read a UTF-8 source file inside the active coding workspace.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Relative file path inside workspace" },
      },
      required: ["path"],
    },
  },
};

export const writeFileToolDefinition: any = {
  type: "function",
  function: {
    name: "write_file",
    description: "Create or overwrite a UTF-8 source file inside the active coding workspace.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Relative file path inside workspace" },
        content: { type: "string", description: "Full file contents to write" },
      },
      required: ["path", "content"],
    },
  },
};

export const editFileToolDefinition: any = {
  type: "function",
  function: {
    name: "edit_file",
    description: "Replace an exact target snippet in an existing workspace source file.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Relative file path inside workspace" },
        target: { type: "string", description: "Exact existing text to replace" },
        replacement: { type: "string", description: "Replacement text" },
      },
      required: ["path", "target", "replacement"],
    },
  },
};

export const checkSelToolDefinition: any = {
  type: "function",
  function: {
    name: "check_sel",
    description: "Run structural bracket and pipeline syntax checks on Selection Calculus (.sel) code.",
    parameters: {
      type: "object",
      properties: {
        code: { type: "string", description: "Selection Calculus (.sel) snippet or file contents" },
      },
      required: ["code"],
    },
  },
};

export const WORKSPACE_CODING_TOOLS = [
  listFilesToolDefinition,
  readFileToolDefinition,
  writeFileToolDefinition,
  editFileToolDefinition,
  checkSelToolDefinition,
];

export function executeListFiles(args: { path?: string }, workspaceRoot: string): string {
  const dir = resolveWorkspacePath(workspaceRoot, args.path ?? ".");
  if (!existsSync(dir)) return `list_files: path not found: ${args.path ?? "."}`;
  const entries = readdirSync(dir)
    .filter(name => name !== ".git" && name !== "node_modules")
    .sort()
    .map(name => {
      const full = resolve(dir, name);
      const isDir = statSync(full).isDirectory();
      return isDir ? `${name}/` : name;
    });
  return entries.join("\n") || "(empty directory)";
}

export function executeReadFile(args: { path: string }, workspaceRoot: string): string {
  const p = resolveWorkspacePath(workspaceRoot, args.path);
  if (!existsSync(p)) return `read_file: file not found: ${args.path}`;
  return readFileSync(p, "utf-8");
}

export function executeWriteFile(
  args: { path: string; content: string },
  workspaceRoot: string,
): string {
  const p = resolveWorkspacePath(workspaceRoot, args.path);
  mkdirSync(dirname(p), { recursive: true });
  writeFileSync(p, args.content, "utf-8");
  return `wrote ${Buffer.byteLength(args.content, "utf-8")} bytes to ${relative(resolve(workspaceRoot), p)}`;
}

export function executeEditFile(
  args: { path: string; target: string; replacement: string },
  workspaceRoot: string,
): string {
  const p = resolveWorkspacePath(workspaceRoot, args.path);
  if (!existsSync(p)) return `edit_file: file not found: ${args.path}`;
  const cur = readFileSync(p, "utf-8");
  if (!cur.includes(args.target)) {
    return `edit_file: target snippet not found in ${args.path}`;
  }
  const updated = cur.replace(args.target, args.replacement);
  writeFileSync(p, updated, "utf-8");
  return `updated ${relative(resolve(workspaceRoot), p)}`;
}

export function executeCheckSel(args: { code: string }): string {
  const src = (args.code ?? "").trim();
  if (!src) return "check_sel: empty SEL source";
  if (src.includes(">> >>")) return "check_sel: syntax error — adjacent '>> >>' pipeline operators";
  const pairs: Array<[string, string]> = [["(", ")"], ["[", "]"]];
  for (const [open, close] of pairs) {
    const nOpen = src.split(open).length - 1;
    const nClose = src.split(close).length - 1;
    if (nOpen !== nClose) {
      return `check_sel: syntax error — mismatched '${open}' (${nOpen}) vs '${close}' (${nClose})`;
    }
  }
  if (src.includes("= @") && !src.includes("~")) {
    return "check_sel: syntax error — expectation '@' missing distribution '~' binder";
  }
  return "check_sel: OK — valid Selection Calculus structure";
}

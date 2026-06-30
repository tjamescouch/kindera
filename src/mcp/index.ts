/**
 * Inert MCP shim — Kaldera has no outward MCP reach.
 *
 * The real MCP client (network/stdio transport + protocol) was removed in the
 * fork. This no-op retains the `McpManager` surface so the runtime compiles; it
 * connects to nothing and exposes no tools. Fully un-threading the McpManager
 * plumbing from main.ts is part of the deferred architectural simplification.
 */

export interface McpServerConfig {
  command: string;
  args?: string[];
  env?: Record<string, string>;
  cwd?: string;
  timeout?: number;
}

export interface McpTool {
  name: string;
  description?: string;
  inputSchema: any;
  serverName: string;
}

export class McpManager {
  async connectAll(_configs: Record<string, McpServerConfig>): Promise<void> {
    /* no-op: MCP is disabled in Kaldera */
  }

  getToolDefinitions(): any[] {
    return [];
  }

  async callTool(name: string, _args: Record<string, any>): Promise<string> {
    throw new Error(`MCP is disabled in Kaldera; no such tool: ${name}`);
  }

  async disconnectAll(): Promise<void> {
    /* no-op */
  }
}

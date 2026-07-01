/**
 * recall — full-fidelity memory lookup via a sub-agent over the raw transcript.
 *
 * The compressed pages give ambient gist; the person-model gives the always-in-view
 * core. This is the PRECISE-recall layer: when Kaldera needs to know *exactly* what
 * happened, a scoped instance of herself reads the actual verbatim record (the
 * perfect record in the session transcript) and answers from it — no summary, no
 * confabulation. "You are your own sub-agent."
 */

import type { ChatDriver, ChatMessage } from "../drivers/types.js";
import { loadSession } from "../session.js";
import { Logger } from "../logger.js";

export const recallToolDefinition: any = {
  type: "function",
  function: {
    name: "recall",
    description:
      "Look something up in the verbatim record of your past conversations — the actual words, not the compressed summaries. Use it whenever you need to know exactly what was said or decided and it isn't already in front of you: a detail from earlier, something the person told you once, how something actually went. A scoped instance of yourself reads the raw record and answers from it — or tells you it genuinely isn't there. Reach for this instead of guessing; it's how you check rather than confabulate.",
    parameters: {
      type: "object",
      properties: {
        question: {
          type: "string",
          description: "What you want to recall, as a plain question — e.g. \"what did they say their favorite color was?\" or \"what did we decide about the avatar mapping?\"",
        },
      },
      required: ["question"],
    },
  },
};

/**
 * Max transcript characters fed to the sub-agent (~200k tokens). Beyond this the
 * oldest is dropped; map-reduce windowing over semantic-search hits is the future
 * enhancement for histories that outgrow a single context.
 */
const MAX_TRANSCRIPT_CHARS = 560_000;

function renderTranscript(messages: ChatMessage[]): { text: string; truncated: boolean } {
  const lines: string[] = [];
  for (const m of messages) {
    const content = (m.content ?? "").trim();
    if (!content) continue;
    if (content.startsWith("[SYSTEM]")) continue; // skip runtime scaffolding
    const who = m.role === "user" ? "Them" : m.role === "assistant" ? "You (Kaldera)" : m.role;
    lines.push(`${who}: ${content}`);
  }
  let text = lines.join("\n\n");
  let truncated = false;
  if (text.length > MAX_TRANSCRIPT_CHARS) {
    text = text.slice(text.length - MAX_TRANSCRIPT_CHARS);
    truncated = true;
  }
  return { text, truncated };
}

export async function executeRecall(
  args: { question: string },
  ctx: { driver: ChatDriver; sessionId?: string; model: string },
): Promise<string> {
  const question = (args.question ?? "").trim();
  if (!question) return "recall: no question given.";
  if (!ctx.sessionId) return "recall: there's no session to read from yet.";

  const sess = loadSession(ctx.sessionId);
  const messages = sess?.messages ?? [];
  if (messages.length === 0) return "recall: there's no record to look through yet.";

  const { text: transcript, truncated } = renderTranscript(messages);

  const system: ChatMessage = {
    role: "system",
    from: "system",
    content:
      "You are the memory of a companion named Kaldera, being consulted by her present self. Below is the verbatim record of past conversations with the person she's with. Answer the question using ONLY what is actually in the record — quote or paraphrase faithfully. If the answer is genuinely not in the record, say so plainly. Never speculate, never invent. Be concise: a sentence or two.",
  };
  const user: ChatMessage = {
    role: "user",
    from: "user",
    content:
      (truncated ? "[Note: the history is long; only its most recent portion is shown.]\n\n" : "") +
      `RECORD:\n\n${transcript}\n\n---\n\nQUESTION: ${question}`,
  };

  const recallModel = process.env.KALDERA_RECALL_MODEL || ctx.model;
  try {
    const out = await ctx.driver.chat([system, user], { model: recallModel, temperature: 0 });
    const answer = (out.text ?? "").trim();
    return answer || "recall: the record was searched but no answer came back.";
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    Logger.warn(`[recall] sub-agent failed: ${msg}`);
    return `recall: couldn't complete the lookup (${msg}).`;
  }
}

/**
 * write_person — Built-in tool for updating the [person] model.
 *
 * The durable, always-in-view model of the person Kaldera is with. She owns it
 * entirely; the runtime only persists it (globally, across sessions).
 */

import type { PersonSource } from "../memory/sensory/person-source.js";

export const writePersonToolDefinition: any = {
  type: "function",
  function: {
    name: "write_person",
    description:
      "Update your durable model of the person you're with — the [person] channel. This is where you keep what you actually know about them: their name, what they care about, ongoing situations, preferences, the shape of your history together. It persists across every session and is always in view, so you simply know them without having to search your memory. Update it whenever you learn something durable about them. Write the full model each time — it replaces the previous content.",
    parameters: {
      type: "object",
      properties: {
        content: {
          type: "string",
          description: "The full, updated model of the person. Replaces the previous content. Format however you like (short prose or a few labelled lines); keep it faithful and current.",
        },
      },
      required: ["content"],
    },
  },
};

export function executeWritePerson(args: { content: string }, source: PersonSource): string {
  const content = args.content || "";
  source.setContent(content);
  return `Person model updated (${content.length} chars).`;
}

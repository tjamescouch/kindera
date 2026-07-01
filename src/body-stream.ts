/**
 * bodyStream — in-process pub/sub for Kaldera's live body state.
 *
 * BodySource publishes her pose here on every change; the embedded body server
 * (body-http.ts) subscribes and pushes it to connected avatars over SSE. No disk,
 * no polling — her state flows straight out in real time.
 */

type Listener = (state: unknown) => void;
type SpeechListener = (text: string) => void;

const listeners = new Set<Listener>();
const speechListeners = new Set<SpeechListener>();
let last: unknown = null;

export const bodyStream = {
  /** Publish a new body state to all subscribers. */
  publish(state: unknown): void {
    last = state;
    for (const l of listeners) {
      try { l(state); } catch { /* a bad listener shouldn't break the body */ }
    }
  },

  /** Subscribe to body updates; immediately receive the latest. Returns an unsubscribe fn. */
  subscribe(l: Listener): () => void {
    listeners.add(l);
    if (last !== null) { try { l(last); } catch { /* ignore */ } }
    return () => { listeners.delete(l); };
  },

  latest(): unknown {
    return last;
  },

  /**
   * Publish a line of speech for the avatar to voice. Transient — NOT retained,
   * so a browser reconnecting mid-conversation never re-speaks old lines.
   */
  publishSpeech(text: string): void {
    for (const l of speechListeners) {
      try { l(text); } catch { /* a bad listener shouldn't break the body */ }
    }
  },

  /** Subscribe to speech events. Returns an unsubscribe fn. */
  subscribeSpeech(l: SpeechListener): () => void {
    speechListeners.add(l);
    return () => { speechListeners.delete(l); };
  },
};

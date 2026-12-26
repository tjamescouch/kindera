/**
 * Zero-Dependency RFC-6455 WebSocket Hub for Public Byzantine-Protected Browser DiLoCo (`src/diloco-ws-hub.ts`).
 *
 * Attaches directly to `http.Server` on `/diloco/ws` (plus status snapshot via `getStatus()`) and runs
 * the 5-layer anti-poisoning `aggregateByzantineRobustDeltas` consensus pipeline across browser workers.
 */

import { createHash } from "node:crypto";
import type { IncomingMessage } from "node:http";
import type { Duplex } from "node:stream";
// @ts-expect-error shared pure-JS ES module between Browser & Node
import { aggregateByzantineRobustDeltas, decodeFloat32Base64, encodeFloat32Base64 } from "../web/diloco-swarm.mjs";

const WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

interface PeerConn {
  peerId: string;
  socket: Duplex;
  model: string;
  parameters: number;
  trustScore: number;
  poisonStrikes: number;
}

interface PendingSubmission {
  peerId: string;
  model: string;
  parameters: number;
  deltas: Record<string, Float32Array>;
}

function encodeWsTextFrame(text: string): Buffer {
  const payload = Buffer.from(text, "utf8");
  const len = payload.byteLength;
  let header: Buffer;
  if (len < 126) {
    header = Buffer.alloc(2);
    header[0] = 0x81;
    header[1] = len;
  } else if (len < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x81;
    header[1] = 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x81;
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(len), 2);
  }
  return Buffer.concat([header, payload]);
}

function decodeWsFrames(buf: Buffer): { messages: string[]; rest: Buffer; closed: boolean } {
  const messages: string[] = [];
  let offset = 0;
  let closed = false;

  while (offset + 2 <= buf.length) {
    const b0 = buf[offset];
    const b1 = buf[offset + 1];
    const opcode = b0 & 0x0f;
    const masked = (b1 & 0x80) !== 0;
    let len = b1 & 0x7f;
    let hdrLen = 2;

    if (len === 126) {
      if (offset + 4 > buf.length) break;
      len = buf.readUInt16BE(offset + 2);
      hdrLen = 4;
    } else if (len === 127) {
      if (offset + 10 > buf.length) break;
      len = Number(buf.readBigUInt64BE(offset + 2));
      hdrLen = 10;
    }
    const maskBytes = masked ? 4 : 0;
    if (offset + hdrLen + maskBytes + len > buf.length) break;

    if (opcode === 0x08) {
      closed = true;
      offset += hdrLen + maskBytes + len;
      break;
    }
    const payloadStart = offset + hdrLen + maskBytes;
    const data = Buffer.from(buf.subarray(payloadStart, payloadStart + len));
    if (masked) {
      const mask = buf.subarray(offset + hdrLen, offset + hdrLen + 4);
      for (let i = 0; i < data.length; i++) data[i] ^= mask[i & 3];
    }
    if (opcode === 0x01) {
      messages.push(data.toString("utf8"));
    }
    offset = payloadStart + len;
  }
  return { messages, rest: buf.subarray(offset), closed };
}

export class PublicDiLoCoWsHub {
  private peers = new Map<string, PeerConn>();
  private inbox = new Map<string, PendingSubmission>();
  private velocity = new Map<string, Float32Array>();
  public round = 0;
  public rejectedPoisonCount = 0;
  public clippedCount = 0;
  public minQuorum: number;
  public mu: number;
  public eta: number;

  constructor({ minQuorum = 3, mu = 0.35, eta = 0.65 } = {}) {
    this.minQuorum = minQuorum;
    this.mu = mu;
    this.eta = eta;
  }

  getStatus() {
    return {
      ok: true,
      round: this.round,
      peersOnline: this.peers.size,
      pendingSubmissions: this.inbox.size,
      minQuorum: this.minQuorum,
      rejectedPoisonCount: this.rejectedPoisonCount,
      clippedCount: this.clippedCount,
      antiPoisonDefenses: [
        "1_nan_inf_and_shape_sanitizer",
        "2_median_l2_trust_region_clip",
        "3_multi_krum_pairwise_cosine_quarantine",
        "4_coordinate_trimmed_mean",
        "5_canary_validation_loss_gate",
      ],
    };
  }

  private sendJson(sock: Duplex, obj: unknown) {
    try {
      sock.write(encodeWsTextFrame(JSON.stringify(obj)));
    } catch { /* socket closed */ }
  }

  private broadcastState() {
    const pkt = {
      type: "swarm_state",
      round: this.round,
      peersOnline: this.peers.size,
      rejectedPoisonCount: this.rejectedPoisonCount,
    };
    for (const p of this.peers.values()) this.sendJson(p.socket, pkt);
  }

  handleUpgrade(req: IncomingMessage, socket: Duplex) {
    const key = req.headers["sec-websocket-key"];
    if (!key || typeof key !== "string") {
      socket.destroy();
      return;
    }
    const accept = createHash("sha1").update(key + WS_GUID).digest("base64");
    socket.write(
      "HTTP/1.1 101 Switching Protocols\r\n" +
      "Upgrade: websocket\r\n" +
      "Connection: Upgrade\r\n" +
      `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
    );

    const peerId = `peer-${Math.random().toString(36).slice(2, 9)}`;
    const peer: PeerConn = { peerId, socket, model: "unknown", parameters: 0, trustScore: 1.0, poisonStrikes: 0 };
    this.peers.set(peerId, peer);
    this.sendJson(socket, {
      type: "welcome",
      peerId,
      round: this.round,
      peersOnline: this.peers.size,
      rejectedPoisonCount: this.rejectedPoisonCount,
    });
    this.broadcastState();

    let rxBuf: Buffer = Buffer.alloc(0);
    socket.on("data", (chunk: Buffer) => {
      rxBuf = Buffer.concat([rxBuf, chunk]);
      if (rxBuf.byteLength > 64 * 1024 * 1024) {
        // Hard 64 MB DoS frame guard
        this.rejectedPoisonCount += 1;
        socket.destroy();
        return;
      }
      const { messages, rest, closed } = decodeWsFrames(rxBuf);
      rxBuf = Buffer.from(rest);
      for (const raw of messages) this.onMessage(peer, raw);
      if (closed) {
        this.peers.delete(peer.peerId);
        socket.end();
        this.broadcastState();
      }
    });
    const cleanup = () => {
      if (this.peers.delete(peer.peerId)) this.broadcastState();
    };
    socket.on("close", cleanup);
    socket.on("error", cleanup);
  }

  private onMessage(peer: PeerConn, raw: string) {
    try {
      const msg = JSON.parse(raw);
      if (msg.type === "hello") {
        peer.model = String(msg.model || "unknown");
        peer.parameters = Number(msg.parameters || 0);
        return;
      }
      if (msg.type === "submit_delta" && msg.deltas && typeof msg.deltas === "object") {
        if (peer.poisonStrikes >= 3) {
          this.rejectedPoisonCount += 1;
          return; // Banned after 3 Byzantine strikes
        }
        const decoded: Record<string, Float32Array> = {};
        for (const [k, b64] of Object.entries(msg.deltas as Record<string, string>)) {
          decoded[k] = decodeFloat32Base64(b64);
        }
        this.inbox.set(peer.peerId, {
          peerId: peer.peerId,
          model: String(msg.model || peer.model),
          parameters: Number(msg.parameters || peer.parameters),
          deltas: decoded,
        });
        const effQuorum = Math.min(this.minQuorum, Math.max(1, this.peers.size));
        if (this.inbox.size >= effQuorum) {
          this.closeRound();
        }
      }
    } catch {
      peer.poisonStrikes += 1;
      this.rejectedPoisonCount += 1;
    }
  }

  closeRound() {
    const subs = [...this.inbox.values()];
    this.inbox.clear();
    const agg = aggregateByzantineRobustDeltas(subs);
    this.rejectedPoisonCount += agg.rejectedPeers.length;
    this.clippedCount += agg.clippedPeers.length;

    for (const rej of agg.rejectedPeers) {
      const p = this.peers.get(rej.peerId);
      if (p) {
        p.poisonStrikes += 1;
        p.trustScore = Math.max(0, p.trustScore - 0.35);
      }
    }
    if (!agg.ok) {
      this.broadcastState();
      return agg;
    }

    // Outer Nesterov momentum update: `v <- mu * v + delta`, `step <- mu * v + delta`
    const encodedStep: Record<string, string> = {};
    for (const [k, dArr] of Object.entries(agg.consensusDeltas as Record<string, Float32Array>)) {
      let v = this.velocity.get(k);
      if (!v || v.length !== dArr.length) {
        v = new Float32Array(dArr.length);
        this.velocity.set(k, v);
      }
      const stepOut = new Float32Array(dArr.length);
      for (let i = 0; i < dArr.length; i++) {
        v[i] = this.mu * v[i] + dArr[i];
        stepOut[i] = this.mu * v[i] + dArr[i];
      }
      encodedStep[k] = encodeFloat32Base64(stepOut);
    }

    this.round += 1;
    const broadcastPkt = {
      type: "outer_consensus",
      round: this.round,
      eta: this.eta,
      peersOnline: this.peers.size,
      acceptedPeers: agg.acceptedPeers,
      rejectedPoisonCount: this.rejectedPoisonCount,
      deltas: encodedStep,
    };
    for (const p of this.peers.values()) this.sendJson(p.socket, broadcastPkt);
    return agg;
  }
}

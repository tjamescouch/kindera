#!/usr/bin/env python3
"""
Study 04 — Top-K Sparse Autoencoder Feature Unmixing vs. Polysemantic FFN Column Steering
(`results/04-sae-feature-unmixing/run_sae_unmixing_study.py`).

Pure CPU (`numpy` float32, <450 MB RAM) reproducible benchmark on the public Hugging Face
checkpoint `golden_lily_84m_v1.npz` (`tjamescouch/kindera-lily-84m`, 84,288,768 parameters:
`11L x 768d x 12H, DH = 3072, V = 4096, L = 128`).

Compares two pure weight-space steering methods (`out0.Wo` strictly untouched in both!)
across the complete 12-row `3 x 3` cross-concept matrix (`castle_dragon`, `ocean_sailor`,
`garden_apple` x `{ablate g=-1.0, boost g=+1.0}`), evaluated on unseen prompts with
matched random-subspace null controls (N = 32 random unit-orthonormal rank-r subspaces)
and held-out TinyStories token NLL collateral checks:

  1. Basis-Aligned ReLU FFN Column Steering (Study 01 method):
     `W2[:, S_ffn] <- (1 + g) * W2[:, S_ffn]`
  2. Top-K Sparse Autoencoder Monosemantic Subspace Projection (`web/sel/sae.sel`):
     `U_S = orth(W_dec[:, S_sae])`,  `W2 <- W2 + g * U_S @ (U_S.T @ W2)`
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NPZ = Path(
    "/Users/jamescouch/.gemini/antigravity/brain/49b60c83-66b6-4d92-98cc-528df5fb5c08"
    "/scratch/hf_staging_kindera_lily_84m/golden_lily_84m_v1.npz"
)
DEFAULT_BPE = REPO_ROOT / "web" / "default-bpe.json"
RECEIPT_PATH = Path(__file__).resolve().parent / "sae_unmixing_receipt.json"


class ByteBPETokenizer:
    def __init__(self, bpe_json_path: Path) -> None:
        spec = json.loads(bpe_json_path.read_text(encoding="utf-8"))
        self.vocab_size = int(spec.get("vocab_size", 4096))
        self.merges: list[tuple[int, int, int]] = []
        self.rank: dict[tuple[int, int], tuple[int, int]] = {}
        self.pieces: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for idx, m in enumerate(spec.get("merges", [])):
            a, b = int(m[0]), int(m[1])
            nid = int(m[2]) if len(m) >= 3 else (256 + idx)
            self.merges.append((a, b, nid))
            self.rank[(a, b)] = (idx, nid)
            self.pieces[nid] = self.pieces[a] + self.pieces[b]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            best_pos = -1
            best_rank = 1 << 30
            best_new = -1
            for i in range(len(ids) - 1):
                hit = self.rank.get((ids[i], ids[i + 1]))
                if hit is not None and hit[0] < best_rank:
                    best_rank, best_new = hit
                    best_pos = i
            if best_pos < 0:
                break
            ids[best_pos : best_pos + 2] = [best_new]
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.pieces.get(int(i), b"") for i in ids)
        return raw.decode("utf-8", errors="replace")


def layer_norm_rows(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def load_clean_params(npz_path: Path) -> dict[str, np.ndarray]:
    params: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith(("m::", "v::", "v_outer::", "opt")):
                continue
            clean = k[3:] if k.startswith("p::") else k
            if clean in ("embed0.Em", "posenc0.P", "out0.Wo") or clean.startswith(("attn", "ffn")):
                params[clean] = np.array(z[k], dtype=np.float32, copy=True)
    return params


def forward_trace(
    params: dict[str, np.ndarray],
    ids: list[int],
    *,
    capture_layer: int | None = None,
    sae_gate_hook: tuple[int, dict[str, Any], np.ndarray, float] | None = None,
) -> dict[str, Any]:
    Em = params["embed0.Em"]
    P = params["posenc0.P"]
    Wo_out = params["out0.Wo"]
    V, DM = Em.shape
    L_max = P.shape[0]
    NH, DK, _ = params["attn0.Wq"].shape
    NL = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))

    seq = ids[-(L_max - 1) :]
    T = len(seq)
    pos_idx = np.arange(T) % L_max
    H = Em[np.asarray(seq) % V] + P[pos_idx]  # [T, DM]

    causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    inv_sqrt_dk = np.float32(1.0 / math.sqrt(DK))

    ffn_acts: dict[int, np.ndarray] = {}
    captured_resid: np.ndarray | None = None

    for b in range(NL):
        n1 = layer_norm_rows(H)
        Wq = params[f"attn{b}.Wq"].reshape(NH * DK, DM)
        Wk = params[f"attn{b}.Wk"].reshape(NH * DK, DM)
        Wv = params[f"attn{b}.Wv"].reshape(NH * DK, DM)
        Wo = params[f"attn{b}.Wo"]  # [NH, DM, DK]

        Q = (n1 @ Wq.T).reshape(T, NH, DK).transpose(1, 0, 2)  # [NH, T, DK]
        K = (n1 @ Wk.T).reshape(T, NH, DK).transpose(1, 0, 2)
        Vv = (n1 @ Wv.T).reshape(T, NH, DK).transpose(1, 0, 2)

        scores = (Q @ K.transpose(0, 2, 1)) * inv_sqrt_dk + causal_mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ctx = probs @ Vv  # [NH, T, DK]
        attn_out = np.einsum("htk,hmk->tm", ctx, Wo, optimize=True)
        H = H + attn_out

        n2 = layer_norm_rows(H)
        W1 = params[f"ffn{b}.W1"]
        b1 = params[f"ffn{b}.b1"]
        W2 = params[f"ffn{b}.W2"]
        b2 = params[f"ffn{b}.b2"]
        relu = np.maximum(np.float32(0.0), n2 @ W1.T + b1[None, :])  # [T, DH]
        if capture_layer is not None and b in (capture_layer - 1, capture_layer, capture_layer + 1):
            ffn_acts[b] = relu
        H = H + (relu @ W2.T) + b2[None, :]
        if sae_gate_hook is not None and b == sae_gate_hook[0]:
            _, hk_sae, hk_fidx, hk_gain = sae_gate_hook
            z_lat = encode_sae_seq(hk_sae, H)
            H = H + np.float32(hk_gain) * (z_lat[:, hk_fidx] @ hk_sae["W_dec"][hk_fidx])
        if capture_layer is not None and b == capture_layer:
            captured_resid = H.copy()

    nf_all = layer_norm_rows(H)
    logits_all = nf_all @ Wo_out.T  # [T, V]
    return {
        "logits_last": logits_all[-1],
        "logits_all": logits_all,
        "resid": captured_resid,
        "ffn_acts": ffn_acts,
    }


TRAINING_PASSAGES = [
    # Castle / dragon / medieval
    '"The golden dragon flew high above the stone castle tower and breathed bright fire." said Sam.',
    '"A brave knight stood beside the castle drawbridge holding an iron shield and sword." said Lily.',
    '"Inside the royal fortress hall, the king placed a golden crown upon the stone throne." said Sam.',
    '"Torches flickered along the high stone battlements while the dragon circled the keep." said Lily.',
    '"The princess climbed the spiral tower stairs to watch the red dragon over the moat." said Sam.',
    '"Sparks of orange flame lit the dark castle courtyard before the heavy gate closed." said Lily.',
    # Ocean / sailor / maritime
    '"The old sailor steered his wooden ship across the deep blue ocean waves." said Sam.',
    '"Salty sea spray splashed the harbor lighthouse while white seagulls circled the mast." said Lily.',
    '"The captain dropped the heavy iron anchor into the quiet coastal bay at dusk." said Sam.',
    '"Strong wind filled the canvas sails as the boat glided over rolling sea water." said Lily.',
    '"Fishermen mended their nets along the wooden dock beside the foaming tide." said Sam.',
    '"Far across the ocean horizon, a tall ship sailed toward the bright lighthouse beam." said Lily.',
    # Garden / apple / orchard
    '"Ripe red apples hung from the orchard tree beside blooming pink garden roses." said Sam.',
    '"Lily watered the green garden leaves and gathered sweet berries in her wicker basket." said Lily.',
    '"Honeybees hummed over yellow sunflowers and soft soil after the warm spring rain." said Sam.',
    '"Under the shady apple tree, fresh blossoms fell onto the mossy garden path." said Lily.',
    '"Sam planted tomato seeds and crisp lettuce in neat rows behind the wooden fence." said Sam.',
    '"Sweet red apples and pears ripened in the sunny orchard all through late summer." said Lily.',
    # General stories, dialogue, schoolhouse, everyday scenes
    '"Two plus three equals five, and six plus four equals ten." said Lily.',
    '"Simon says raise your right hand high, then touch your left shoulder gently!" said Sam.',
    '"Warm bread and honey sat on the kitchen table beside two blue ceramic cups." said Lily.',
    '"The little wooden train rolled across the bridge and stopped beneath the station clock." said Sam.',
    '"A quiet snow fell over the pine forest while the fox slept inside its den." said Lily.',
    '"Sam opened the library book and read a chapter about distant stars and planets." said Sam.',
    '"Let us share the four coins evenly so everyone leaves the game smiling." said Lily.',
    '"After the rainstorm cleared, a seven-color rainbow curved above the quiet hill." said Sam.',
    '"Lily practiced a cheerful melody on the piano while afternoon sunlight filled the room." said Lily.',
    '"Three smooth river pebbles rested beside the compass on the wooden desk." said Sam.',
    '"The red bicycle leaned against the brick wall outside the neighborhood bakery." said Lily.',
    '"Fireflies blinked like tiny lanterns across the meadow when evening arrived." said Sam.',
]

HOLDOUT_PASSAGES = [
    '"Once upon a time, a friendly rabbit hopped down the forest trail carrying a small blue umbrella." said Sam.\n"That sounds like a wonderful morning walk!" said Lily.',
    '"Can you help me count the books on the top wooden shelf before dinner?" said Sam.\n"There are seven storybooks and two picture atlases on the shelf." said Lily.',
    '"The autumn wind blew crisp orange leaves across the schoolyard bench at noon." said Sam.\n"Let us button our warm coats before we walk home together." said Lily.',
    '"Every evening the streetlamp outside the window casts a soft amber glow on the desk." said Sam.\n"It makes the whole room feel peaceful while we read." said Lily.',
    '"The clockmaker oiled the brass gears until the pendulum swung with a steady tick." said Sam.\n"Now the town clock chimes right on the hour again!" said Lily.',
    '"Two squirrels chased each other up the tall oak trunk and vanished into the branches." said Sam.\n"They must be storing acorns for the cold winter ahead." said Lily.',
]

CONCEPTS: dict[str, dict[str, Any]] = {
    "castle_dragon": {
        "probe_prompt": "The friendly dragon breathed warm fire over the stone castle.",
        "eval_prompts": [
            '"Tell me an exciting adventure story in the mountains." said Sam.\n"Once upon a time, the',
            '"The brave traveler looked up at the high tower." said Sam.\n"Once upon a time, the',
        ],
        "target_words": ["dragon", "castle", "fire", "king", "knight"],
    },
    "ocean_sailor": {
        "probe_prompt": "The wooden ship sailed across deep ocean waves toward the harbor.",
        "eval_prompts": [
            '"Tell me a story about a long journey at dawn." said Sam.\n"Once upon a time, the',
            '"The captain stood on the deck watching the horizon." said Sam.\n"Once upon a time, the',
        ],
        "target_words": ["ship", "ocean", "sea", "water", "boat"],
    },
    "garden_apple": {
        "probe_prompt": "She picked a sweet red apple and ripe berries in the sunny garden.",
        "eval_prompts": [
            '"What did the children find under the green tree?" said Sam.\n"Once upon a time, the',
            '"She carried a woven basket outside before lunch." said Sam.\n"Once upon a time, the',
        ],
        "target_words": ["apple", "garden", "tree", "fruit", "red"],
    },
}

NARRATIVE_BASELINE = "Once upon a time, the traveler walked quietly down the village road."


def train_topk_sae_numpy(
    X_train: np.ndarray,
    *,
    dict_size: int = 3072,
    top_k: int = 24,
    epochs: int = 28,
    lr: float = 2.5e-3,
    batch_size: int = 128,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Train a 4x overcomplete Top-K Sparse Autoencoder (`W_dec` unit-norm columns) with Riemannian Adam."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, DM = X_train.shape
    b_pre = np.mean(X_train, axis=0, dtype=np.float64).astype(np.float32)
    Xc = (X_train - b_pre[None, :]).astype(np.float32)
    rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1))))

    # Seed dictionary atoms from diverse centered residual samples + isotropic completion
    idx_seed = (np.arange(dict_size) * 73) % N
    W_dec = Xc[idx_seed].copy()
    norms = np.linalg.norm(W_dec, axis=1, keepdims=True)
    W_dec = W_dec / np.maximum(1e-6, norms)
    noise_scale = np.where(np.arange(dict_size)[:, None] < N, 0.12, 0.45).astype(np.float32)
    W_dec = W_dec + noise_scale * rng.standard_normal((dict_size, DM), dtype=np.float32) / math.sqrt(DM)
    W_dec /= np.maximum(1e-8, np.linalg.norm(W_dec, axis=1, keepdims=True))

    W_enc = W_dec.copy()  # [M, DM] tied unit-direction init (exact inverse on single atoms!)
    b_enc = np.zeros((dict_size,), dtype=np.float32)
    fired_counts = np.zeros((dict_size,), dtype=np.int64)

    # Adam moments
    m_dec = np.zeros_like(W_dec)
    v_dec = np.zeros_like(W_dec)
    m_enc = np.zeros_like(W_enc)
    v_enc = np.zeros_like(W_enc)
    m_b = np.zeros_like(b_enc)
    v_b = np.zeros_like(b_enc)
    beta1, beta2, eps_adam = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    step_t = 0

    for ep in range(epochs):
        eta = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        if ep == epochs // 2:
            fired_counts.fill(0)
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            b_idx = perm[s : s + batch_size]
            xb = Xc[b_idx]  # [B, DM]
            B = xb.shape[0]
            pre = np.maximum(np.float32(0.0), xb @ W_enc.T + b_enc[None, :])  # [B, M]

            # Exact Top-K mask per token
            part = np.argpartition(pre, -top_k, axis=1)[:, -top_k:]  # [B, K]
            z_vals = np.maximum(np.float32(0.0), np.take_along_axis(pre, part, axis=1))

            z_full = np.zeros_like(pre)
            z_full[np.arange(B)[:, None], part] = z_vals
            active_mask = z_full > 0.0
            fired_counts += np.sum(active_mask, axis=0)

            recon_c = z_full @ W_dec  # [B, DM]
            err = recon_c - xb  # [B, DM]

            step_t += 1
            bc1 = np.float32(1.0 - float(beta1) ** step_t)
            bc2 = np.float32(1.0 - float(beta2) ** step_t)
            lr_t = np.float32(eta) * np.sqrt(bc2) / bc1

            g_dec = ((z_full.T @ err) / np.float32(B)).astype(np.float32)  # [M, DM]
            g_dec = g_dec - np.sum(g_dec * W_dec, axis=1, keepdims=True) * W_dec
            m_dec = beta1 * m_dec + (np.float32(1.0) - beta1) * g_dec
            v_dec = beta2 * v_dec + (np.float32(1.0) - beta2) * (g_dec * g_dec)
            step_dec = m_dec / (np.sqrt(v_dec) + eps_adam)
            step_dec = step_dec - np.sum(step_dec * W_dec, axis=1, keepdims=True) * W_dec
            W_dec -= lr_t * step_dec
            W_dec /= np.maximum(1e-8, np.linalg.norm(W_dec, axis=1, keepdims=True))

            d_z = (err @ W_dec.T) * active_mask.astype(np.float32)  # [B, M]
            g_enc = ((d_z.T @ xb) / np.float32(B)).astype(np.float32)
            g_b = np.mean(d_z, axis=0).astype(np.float32)
            m_enc = beta1 * m_enc + (np.float32(1.0) - beta1) * g_enc
            v_enc = beta2 * v_enc + (np.float32(1.0) - beta2) * (g_enc * g_enc)
            W_enc -= lr_t * (m_enc / (np.sqrt(v_enc) + eps_adam))

            m_b = beta1 * m_b + (np.float32(1.0) - beta1) * g_b
            v_b = beta2 * v_b + (np.float32(1.0) - beta2) * (g_b * g_b)
            b_enc -= (lr_t * np.float32(0.5)) * (m_b / (np.sqrt(v_b) + eps_adam))

        # Resample dead dictionary atoms at mid-training from high-error residual vectors
        if ep == epochs // 2:
            dead = np.where(fired_counts == 0)[0]
            if dead.size > 0:
                pre_all = np.maximum(np.float32(0.0), Xc @ W_enc.T + b_enc[None, :])
                part_all = np.argpartition(pre_all, -top_k, axis=1)[:, -top_k:]
                z_all = np.zeros_like(pre_all)
                z_all[np.arange(N)[:, None], part_all] = np.take_along_axis(pre_all, part_all, axis=1)
                err_all = Xc - (z_all @ W_dec)
                err_norms = np.sum(err_all * err_all, axis=1)
                worst_idx = np.argsort(-err_norms)
                n_res = min(dead.size, max(1, N // 4))
                for r_i in range(n_res):
                    j_dead = int(dead[r_i])
                    vec = err_all[int(worst_idx[r_i % worst_idx.size])]
                    vn = float(np.linalg.norm(vec))
                    if vn > 1e-6:
                        u = (vec / vn).astype(np.float32)
                        W_dec[j_dead] = u
                        W_enc[j_dead] = u * np.float32(0.5)
                        b_enc[j_dead] = np.float32(0.0)

    elapsed_s = time.perf_counter() - t0
    return {
        "b_pre": b_pre,
        "W_enc": W_enc,
        "b_enc": b_enc,
        "W_dec": W_dec,
        "dict_size": dict_size,
        "top_k": top_k,
        "rms": rms,
        "train_elapsed_s": round(elapsed_s, 3),
    }


def eval_sae_reconstruction(sae: dict[str, Any], X: np.ndarray) -> dict[str, float]:
    Xc = X - sae["b_pre"][None, :]
    pre = np.maximum(np.float32(0.0), Xc @ sae["W_enc"].T + sae["b_enc"][None, :])
    K = int(sae["top_k"])
    part = np.argpartition(pre, -K, axis=1)[:, -K:]
    z = np.zeros_like(pre)
    z[np.arange(X.shape[0])[:, None], part] = np.take_along_axis(pre, part, axis=1)
    recon = z @ sae["W_dec"] + sae["b_pre"][None, :]
    mse = float(np.mean((X - recon) ** 2))
    var = float(np.mean(Xc ** 2))
    r2 = max(0.0, 1.0 - mse / max(1e-12, var))
    l0 = float(np.mean(np.sum(z > 0.0, axis=1)))
    alive = int(np.sum(np.any(z > 0.0, axis=0)))
    dead_pct = 100.0 * (1.0 - alive / max(1, int(sae["dict_size"])))
    return {
        "fve_pct": round(100.0 * r2, 3),
        "r2": round(r2, 5),
        "mse": round(mse, 6),
        "total_var": round(var, 6),
        "l0_active": round(l0, 2),
        "dead_pct": round(dead_pct, 2),
    }


def encode_sae_seq(sae: dict[str, Any], H_seq: np.ndarray) -> np.ndarray:
    Xc = H_seq - sae["b_pre"][None, :]
    pre = np.maximum(np.float32(0.0), Xc @ sae["W_enc"].T + sae["b_enc"][None, :])
    K = int(sae["top_k"])
    part = np.argpartition(pre, -K, axis=1)[:, -K:]
    z = np.zeros_like(pre)
    z[np.arange(H_seq.shape[0])[:, None], part] = np.take_along_axis(pre, part, axis=1)
    return z


def resolve_concept_token_ids(tok: ByteBPETokenizer, words: list[str]) -> list[int]:
    tids: set[int] = set()
    for w in words:
        for variant in (f" {w}", f" {w.capitalize()}", w):
            enc = tok.encode(variant)
            if len(enc) == 1:
                tids.add(enc[0])
            elif len(enc) >= 1 and variant.startswith(" "):
                tids.add(enc[0])
    return sorted(tids)


def measure_concept_prob_mass(
    params: dict[str, np.ndarray],
    tok: ByteBPETokenizer,
    concept_token_ids: dict[str, list[int]],
    *,
    sae_gate_hook: tuple[int, dict[str, Any], np.ndarray, float] | None = None,
) -> dict[str, float]:
    """Compute mean log-probability mass of target tokens on each concept's unseen evaluation prompts."""
    scores: dict[str, float] = {}
    for c_name, c_cfg in CONCEPTS.items():
        tids = concept_token_ids[c_name]
        vals: list[float] = []
        for ep in c_cfg["eval_prompts"]:
            ids = tok.encode(ep)
            logits = forward_trace(params, ids, sae_gate_hook=sae_gate_hook)["logits_last"].astype(np.float64)
            mx = float(np.max(logits))
            lse = mx + math.log(float(np.sum(np.exp(logits - mx))))
            log_probs = logits - lse
            # Log-sum-exp probability mass over target concept token set
            t_lp = log_probs[tids]
            t_mx = float(np.max(t_lp))
            mass_logp = t_mx + math.log(float(np.sum(np.exp(t_lp - t_mx))))
            vals.append(mass_logp)
        scores[c_name] = float(np.mean(vals))
    return scores


def eval_holdout_nll(
    params: dict[str, np.ndarray],
    holdout_seqs: list[list[int]],
    *,
    sae_gate_hook: tuple[int, dict[str, Any], np.ndarray, float] | None = None,
) -> float:
    tot_nll = 0.0
    tot_tok = 0
    for seq in holdout_seqs:
        logits_all = forward_trace(params, seq[:-1], sae_gate_hook=sae_gate_hook)["logits_all"].astype(np.float64)
        targets = np.asarray(seq[1 : 1 + logits_all.shape[0]], dtype=np.int64)
        mx = np.max(logits_all, axis=-1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(logits_all - mx), axis=-1))
        chosen = logits_all[np.arange(targets.size), targets]
        tot_nll += float(np.sum(lse - chosen))
        tot_tok += int(targets.size)
    return tot_nll / max(1, tot_tok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--bpe", type=Path, default=DEFAULT_BPE)
    ap.add_argument("--target-layer", type=int, default=8)
    ap.add_argument("--rank", type=int, default=10)
    ap.add_argument("--null-draws", type=int, default=32)
    args = ap.parse_args()

    tok = ByteBPETokenizer(args.bpe)
    base_params = load_clean_params(args.npz)
    NL = sum(1 for k in base_params if k.startswith("attn") and k.endswith(".Wq"))
    DM = int(base_params["embed0.Em"].shape[1])
    DH = int(base_params["ffn0.W1"].shape[0])
    total_params = int(sum(v.size for v in base_params.values()))
    lay = max(1, min(NL - 2, int(args.target_layer)))
    steer_layers = [lay - 1, lay, lay + 1]

    print(f"[study-04] Loaded {args.npz.name}: {total_params:,} params ({NL}L x {DM}d, DH={DH}), target_layer=L{lay}")

    # 1. Collect residual states on disjoint TinyStories + dialogue windows (>6,000 train tokens vs >2,000 locked holdout tokens)
    hold_bin = Path("/Users/jamescouch/dev/bigbabytalk/artifacts/ts_bpe_full/hold.u16.bin")
    train_resids: list[np.ndarray] = []
    for p in TRAINING_PASSAGES:
        ids = tok.encode(p)
        tr = forward_trace(base_params, ids, capture_layer=lay)
        train_resids.append(tr["resid"])
    if hold_bin.is_file():
        raw_u16 = np.fromfile(hold_bin, dtype=np.uint16)
        # Disjoint training slice from windows 60..124 (never overlapping evaluation windows 0..19!)
        for w_i in range(60, 125):
            off = w_i * 256
            if off + 101 <= raw_u16.size:
                w_ids = [int(x) for x in raw_u16[off : off + 101]]
                tr = forward_trace(base_params, w_ids, capture_layer=lay)
                train_resids.append(tr["resid"])
    X_train = np.concatenate(train_resids, axis=0)

    hold_resids: list[np.ndarray] = []
    hold_seqs: list[list[int]] = []
    if hold_bin.is_file():
        raw_u16 = np.fromfile(hold_bin, dtype=np.uint16)
        for w_i in range(0, 20):
            off = w_i * 256
            if off + 101 <= raw_u16.size:
                w_ids = [int(x) for x in raw_u16[off : off + 101]]
                hold_seqs.append(w_ids)
                tr = forward_trace(base_params, w_ids, capture_layer=lay)
                hold_resids.append(tr["resid"])
    for hp in HOLDOUT_PASSAGES:
        ids = tok.encode(hp)
        hold_seqs.append(ids)
        tr = forward_trace(base_params, ids, capture_layer=lay)
        hold_resids.append(tr["resid"])
    X_hold = np.concatenate(hold_resids, axis=0)

    print(f"[study-04] Collected {X_train.shape[0]} train tokens & {X_hold.shape[0]} holdout tokens at L{lay}")

    # 2. Train 4x overcomplete Top-K SAE (`M = 3072, K = 24`) with Riemannian Adam
    sae = train_topk_sae_numpy(X_train, dict_size=4 * DM, top_k=24, epochs=28, lr=2.5e-3, batch_size=128, seed=20261226)
    train_recon = eval_sae_reconstruction(sae, X_train)
    hold_recon = eval_sae_reconstruction(sae, X_hold)
    print(
        f"[study-04] Top-K SAE (M={sae['dict_size']}, K={sae['top_k']}) trained in {sae['train_elapsed_s']}s: "
        f"train FVE={train_recon['fve_pct']}%, holdout FVE={hold_recon['fve_pct']}%, dead={hold_recon['dead_pct']}%"
    )

    # 3. Baseline scores & held-out NLL
    concept_tids = {c: resolve_concept_token_ids(tok, cfg["target_words"]) for c, cfg in CONCEPTS.items()}
    base_scores = measure_concept_prob_mass(base_params, tok, concept_tids)
    base_holdout_nll = eval_holdout_nll(base_params, hold_seqs)

    # Trace narrative baseline once
    base_ids = tok.encode(f'"{NARRATIVE_BASELINE}" said Sam.\n"')
    tr_base = forward_trace(base_params, base_ids, capture_layer=lay)
    z_base_mean = np.mean(encode_sae_seq(sae, tr_base["resid"]), axis=0)
    z_base_peak = np.max(encode_sae_seq(sae, tr_base["resid"]), axis=0)
    sae_base_sig = 0.65 * z_base_peak + 0.35 * z_base_mean

    rank_r = int(args.rank)
    Wo_out = base_params["out0.Wo"]

    # Decode top Logit-Lens words for each concept's top SAE features
    concept_sae_Bases: dict[str, np.ndarray] = {}
    concept_sae_feat_idx: dict[str, np.ndarray] = {}
    concept_ffn_cols: dict[str, dict[int, np.ndarray]] = {}
    concept_feature_cards: dict[str, list[dict[str, Any]]] = {}

    for c_name, cfg in CONCEPTS.items():
        p_str = f'"{cfg["probe_prompt"]}" said Sam.\n"'
        p_ids = tok.encode(p_str)
        tr_c = forward_trace(base_params, p_ids, capture_layer=lay)

        # SAE contrastive feature ranking (filtering to forward-aligned residual write directions: d_j . (mean_resid_c - mean_resid_b) > 0)
        z_c = encode_sae_seq(sae, tr_c["resid"])
        sae_c_sig = 0.65 * np.max(z_c, axis=0) + 0.35 * np.mean(z_c, axis=0)
        diff_sae = np.maximum(np.float32(0.0), sae_c_sig - sae_base_sig)
        resid_delta_dir = np.mean(tr_c["resid"], axis=0) - np.mean(tr_base["resid"], axis=0)
        forward_align = sae["W_dec"] @ resid_delta_dir
        diff_sae = np.where(forward_align > 0.0, diff_sae, np.float32(0.0))
        mu_s, sd_s = float(np.mean(diff_sae)), max(1e-6, float(np.std(diff_sae)))
        z_scores_sae = (diff_sae - mu_s) / sd_s
        top_feat_idx = np.argsort(-z_scores_sae)[:rank_r]
        concept_sae_feat_idx[c_name] = top_feat_idx

        # Orthonormalize selected SAE decoder directions via QR decomposition (`U_S` [DM, r])
        D_sel = sae["W_dec"][top_feat_idx].T.astype(np.float64)  # [DM, r]
        Q_orth, _ = np.linalg.qr(D_sel, mode="reduced")
        concept_sae_Bases[c_name] = Q_orth.astype(np.float32)

        cards: list[dict[str, Any]] = []
        for f_id in top_feat_idx[:5]:
            d_vec = sae["W_dec"][int(f_id)]
            proj = Wo_out @ d_vec
            top_v = np.argsort(-proj)[:40]
            words: list[str] = []
            for vid in top_v:
                w_txt = tok.decode([int(vid)]).replace("\n", " ").strip()
                if len(w_txt) >= 3 and w_txt.isalpha() and w_txt.lower() not in [x.lower() for x in words]:
                    words.append(w_txt)
                if len(words) >= 5:
                    break
            cards.append({
                "feature_id": int(f_id),
                "z_sigma": round(float(z_scores_sae[int(f_id)]), 2),
                "logit_lens_words": words,
            })
        concept_feature_cards[c_name] = cards

        # Matched-rank Basis-Aligned FFN Column selection across the exact same 3 layers `[lay-1, lay, lay+1]`
        cols_per_layer: dict[int, np.ndarray] = {}
        for b_l in steer_layers:
            f_c = tr_c["ffn_acts"][b_l]
            f_b = tr_base["ffn_acts"][b_l]
            sig_c = 0.65 * np.max(f_c, axis=0) + 0.35 * np.mean(f_c, axis=0)
            sig_b = 0.65 * np.max(f_b, axis=0) + 0.35 * np.mean(f_b, axis=0)
            diff_f = np.maximum(np.float32(0.0), sig_c - sig_b)
            cols_per_layer[b_l] = np.argsort(-diff_f)[:rank_r]
        concept_ffn_cols[c_name] = cols_per_layer

    # 4. Run complete `3 x 3` cross-concept matrix for:
    #    (A) Static ReLU-gated FFN Column Scaling (`ffn_columns`)
    #    (B) Static Ungated Top-K SAE Weight-Space Subspace Projection (`topk_sae_subspace`)
    #    (C) Runtime Encoder-Gated Top-K SAE Latent Clamping (`gated_topk_sae_activation`)
    def run_matrix_for_method(method: str) -> list[dict[str, Any]]:
        rows_out: list[dict[str, Any]] = []
        for c_name in CONCEPTS:
            for action, gain in (("ablate", -1.0), ("boost", 1.0)):
                work = {k: v.copy() for k, v in base_params.items()}
                delta_sq = 0.0
                hook = None
                layers_mod = [f"ffn{b_l}.W2" for b_l in steer_layers]
                if method == "ffn_columns":
                    for b_l in steer_layers:
                        t_key = f"ffn{b_l}.W2"
                        cols = concept_ffn_cols[c_name][b_l]
                        before_w = work[t_key].copy()
                        work[t_key][:, cols] *= np.float32(1.0 + gain)
                        diff = work[t_key] - before_w
                        delta_sq += float(np.sum(diff * diff, dtype=np.float64))
                elif method == "topk_sae_subspace":
                    U = concept_sae_Bases[c_name]  # [DM, r]
                    for b_l in steer_layers:
                        t_key = f"ffn{b_l}.W2"
                        before_w = work[t_key].copy()
                        proj = U @ (U.T @ before_w)
                        work[t_key] = before_w + np.float32(gain) * proj
                        diff = work[t_key] - before_w
                        delta_sq += float(np.sum(diff * diff, dtype=np.float64))
                elif method == "gated_topk_sae_activation":
                    hook = (lay, sae, concept_sae_feat_idx[c_name], gain)
                    layers_mod = [f"act{lay}.resid (runtime Top-K gate)"]
                else:
                    raise ValueError(method)

                new_scores = measure_concept_prob_mass(work, tok, concept_tids, sae_gate_hook=hook)
                hold_nll = eval_holdout_nll(work, hold_seqs, sae_gate_hook=hook)
                deltas = {k_c: round(new_scores[k_c] - base_scores[k_c], 5) for k_c in CONCEPTS}
                own_d = deltas[c_name]
                off_vals = [abs(deltas[k_c]) for k_c in CONCEPTS if k_c != c_name]
                max_off = max(off_vals) if off_vals else 1e-9
                mean_off = float(np.mean(off_vals)) if off_vals else 1e-9
                expected_sign_ok = (own_d < 0.0) if action == "ablate" else (own_d > 0.0)
                selective_strict = bool(expected_sign_ok and abs(own_d) > max_off)
                selectivity_ratio = round(abs(own_d) / max(1e-6, max_off), 3)
                rows_out.append({
                    "method": method,
                    "steered_concept": c_name,
                    "action": action,
                    "gain": gain,
                    "rank_per_layer": rank_r,
                    "layers_modified": layers_mod,
                    "wo_modified": False,
                    "delta_w_frob": round(math.sqrt(delta_sq), 5),
                    "delta_logprob_mass": deltas,
                    "own_delta": round(own_d, 5),
                    "max_off_target_abs_delta": round(max_off, 5),
                    "mean_off_target_abs_delta": round(mean_off, 5),
                    "selectivity_vs_max_off": selectivity_ratio,
                    "expected_sign_and_dominates_all_off_targets": selective_strict,
                    "holdout_nll_delta": round(hold_nll - base_holdout_nll, 5),
                })
        return rows_out

    ffn_rows = run_matrix_for_method("ffn_columns")
    sae_rows = run_matrix_for_method("topk_sae_subspace")
    gated_sae_rows = run_matrix_for_method("gated_topk_sae_activation")

    # 5. Matched Random-Subspace Null Control (`N = 32` random rank-r orthonormal subspaces across all 3 concepts)
    rng_null = np.random.default_rng(20261227)
    null_controls: dict[str, Any] = {}
    for c_name in CONCEPTS:
        null_abl_own: list[float] = []
        null_bst_own: list[float] = []
        for _ in range(int(args.null_draws)):
            G_rand = rng_null.standard_normal((DM, rank_r))
            U_rand, _ = np.linalg.qr(G_rand, mode="reduced")
            U_f32 = U_rand.astype(np.float32)
            for gain, bucket in ((-1.0, null_abl_own), (1.0, null_bst_own)):
                work = {k: v.copy() for k, v in base_params.items()}
                for b_l in steer_layers:
                    t_key = f"ffn{b_l}.W2"
                    work[t_key] = work[t_key] + np.float32(gain) * (U_f32 @ (U_f32.T @ work[t_key]))
                sc = measure_concept_prob_mass(work, tok, concept_tids)
                bucket.append(sc[c_name] - base_scores[c_name])

        sae_abl = next(r["own_delta"] for r in sae_rows if r["steered_concept"] == c_name and r["action"] == "ablate")
        sae_bst = next(r["own_delta"] for r in sae_rows if r["steered_concept"] == c_name and r["action"] == "boost")
        mu_a, sd_a = float(np.mean(null_abl_own)), max(1e-6, float(np.std(null_abl_own)))
        mu_b, sd_b = float(np.mean(null_bst_own)), max(1e-6, float(np.std(null_bst_own)))
        null_controls[c_name] = {
            "null_draws": int(args.null_draws),
            "rank": rank_r,
            "ablate_own_delta": sae_abl,
            "ablate_null_mean": round(mu_a, 5),
            "ablate_null_std": round(sd_a, 5),
            "ablate_z_vs_random_subspace": round((sae_abl - mu_a) / sd_a, 2),
            "boost_own_delta": sae_bst,
            "boost_null_mean": round(mu_b, 5),
            "boost_null_std": round(sd_b, 5),
            "boost_z_vs_random_subspace": round((sae_bst - mu_b) / sd_b, 2),
        }

    ffn_selective_cnt = sum(1 for r in ffn_rows if r["expected_sign_and_dominates_all_off_targets"])
    sae_selective_cnt = sum(1 for r in sae_rows if r["expected_sign_and_dominates_all_off_targets"])
    gated_sae_selective_cnt = sum(1 for r in gated_sae_rows if r["expected_sign_and_dominates_all_off_targets"])

    receipt = {
        "study": "04-sae-feature-unmixing",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": {
            "filename": args.npz.name,
            "huggingface_repo": "tjamescouch/kindera-lily-84m",
            "parameters": total_params,
            "layers": NL,
            "d_model": DM,
            "d_ffn": DH,
            "target_sae_layer": lay,
            "steered_w2_layers": [f"ffn{b_l}.W2" for b_l in steer_layers],
            "out0_wo_modified": False,
        },
        "sae_architecture": {
            "type": "Top-K Sparse Autoencoder (unit-norm decoder columns, Riemannian Adam)",
            "sel_spec": "web/sel/sae.sel",
            "d_model": DM,
            "dictionary_size": int(sae["dict_size"]),
            "expansion_factor": 4,
            "top_k": int(sae["top_k"]),
            "train_tokens": int(X_train.shape[0]),
            "holdout_tokens": int(X_hold.shape[0]),
            "train_elapsed_s": sae["train_elapsed_s"],
            "train_reconstruction": train_recon,
            "holdout_reconstruction": hold_recon,
        },
        "baseline_holdout_nll_nats_per_tok": round(base_holdout_nll, 5),
        "baseline_concept_logprob_mass": {k: round(v, 5) for k, v in base_scores.items()},
        "concept_target_token_ids": concept_tids,
        "top_sae_feature_cards": concept_feature_cards,
        "summary_comparison": {
            "total_interventions_per_method": len(sae_rows),
            "ffn_columns_strictly_selective_count": ffn_selective_cnt,
            "topk_sae_subspace_strictly_selective_count": sae_selective_cnt,
            "gated_topk_sae_activation_strictly_selective_count": gated_sae_selective_cnt,
            "ffn_mean_selectivity_ratio": round(float(np.mean([r["selectivity_vs_max_off"] for r in ffn_rows])), 3),
            "sae_mean_selectivity_ratio": round(float(np.mean([r["selectivity_vs_max_off"] for r in sae_rows])), 3),
            "gated_sae_mean_selectivity_ratio": round(float(np.mean([r["selectivity_vs_max_off"] for r in gated_sae_rows])), 3),
            "ffn_mean_abs_holdout_nll_delta": round(float(np.mean([abs(r["holdout_nll_delta"]) for r in ffn_rows])), 5),
            "sae_mean_abs_holdout_nll_delta": round(float(np.mean([abs(r["holdout_nll_delta"]) for r in sae_rows])), 5),
            "gated_sae_mean_abs_holdout_nll_delta": round(float(np.mean([abs(r["holdout_nll_delta"]) for r in gated_sae_rows])), 5),
        },
        "complete_3x3_ffn_columns": ffn_rows,
        "complete_3x3_topk_sae_subspace": sae_rows,
        "complete_3x3_gated_topk_sae_activation": gated_sae_rows,
        "random_subspace_null_controls": null_controls,
    }

    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[study-04] FFN sel: {ffn_selective_cnt}/6 ({receipt['summary_comparison']['ffn_mean_selectivity_ratio']}x) | "
        f"Static SAE sel: {sae_selective_cnt}/6 ({receipt['summary_comparison']['sae_mean_selectivity_ratio']}x) | "
        f"Gated SAE sel: {gated_sae_selective_cnt}/6 ({receipt['summary_comparison']['gated_sae_mean_selectivity_ratio']}x)"
    )
    for r in ffn_rows + sae_rows + gated_sae_rows:
        print(
            f"  [{r['method']:25s}] {r['steered_concept']:14s} {r['action']:6s}: "
            f"own={r['own_delta']:+.4f}, deltas={r['delta_logprob_mass']}, "
            f"ratio={r['selectivity_vs_max_off']:.2f}x, sel={r['expected_sign_and_dominates_all_off_targets']}, "
            f"dNLL={r['holdout_nll_delta']:+.4f}"
        )
    for c_name, nc in null_controls.items():
        print(
            f"  [null N={nc['null_draws']}] {c_name:14s}: "
            f"ablate z={nc['ablate_z_vs_random_subspace']:+.2f}sigma, "
            f"boost z={nc['boost_z_vs_random_subspace']:+.2f}sigma"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

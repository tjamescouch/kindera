#!/usr/bin/env python3
"""Reproducible Checkpoint, Scaling Genealogy & Counterfactual Attention Audit.

Reproduces every quantitative table, null control, counterfactual test, and
diagnostic figure (Plates 15–18) reported in `results/README.md` from raw
Selection Calculus (`bpe.sel`) `.npz` checkpoints and `bpe.json`.

Dependencies: Python >= 3.10, `numpy` (plus `matplotlib` only if `--render-plots` is set).

Example:
    python3 results/audit_checkpoint.py \
        --step0-npz /path/to/biggest_lily_943m_init.npz \
        --trained-npz /path/to/round_000040/shared_weights.npz \
        --sleep-npz /path/to/kindera_sleep_consolidated_tensors.npz \
        --bpe-json /path/to/bpe.json \
        --out-json results/audit_receipt_943m_round40.json \
        --render-plots results/images
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any
import zipfile

import numpy as np


# ---------------------------------------------------------------------------
# Standalone Byte-Level BPE Loader & Pure-NumPy `bpe.sel` Forward/Ablation Ops
# ---------------------------------------------------------------------------


class StandaloneByteBPE:
    """Zero-dependency 4,096-vocab byte-level BPE encoder/decoder matching `bpe.json`."""

    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = merges
        self.rank = {pair: idx for idx, pair in enumerate(merges)}
        self.token_bytes: list[bytes] = [bytes([b]) for b in range(256)]
        for a, b in merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])

    @classmethod
    def from_json(cls, path: Path) -> "StandaloneByteBPE":
        raw = json.loads(path.read_text(encoding="utf-8"))
        merges = [(int(pair[0]), int(pair[1])) for pair in raw["merges"]]
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8", errors="replace"))
        while len(ids) >= 2:
            best_rank = 10**12
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rk = self.rank.get(pair)
                if rk is not None and rk < best_rank:
                    best_rank = rk
                    best_pair = pair
            if best_pair is None:
                break
            new_id = 256 + best_rank
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def decode_token(self, tok_id: int) -> str:
        if 0 <= tok_id < len(self.token_bytes):
            return self.token_bytes[tok_id].decode("utf-8", errors="replace")
        return f"<id:{tok_id}>"


def layernorm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Parameter-free zero-mean unit-variance LayerNorm matching `models/bpe.sel`."""
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def load_sel_npz(path: Path) -> dict[str, np.ndarray]:
    """Load ZIP/ZIP64 `.npz` parameter archive, stripping `p::` prefixes."""
    out: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            key = name[:-4]
            if key.startswith("p::"):
                key = key[3:]
            with zf.open(name) as fh:
                out[key] = np.load(fh, allow_pickle=False).astype(np.float32)
    return out


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    af = af - af.mean()
    bf = bf - bf.mean()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def top_singular_value(mat: np.ndarray, iters: int = 25, seed: int = 0) -> float:
    m64 = mat.astype(np.float64)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(m64.shape[1],))
    v /= np.linalg.norm(v) + 1e-18
    for _ in range(iters):
        u = m64 @ v
        nu = np.linalg.norm(u)
        if nu < 1e-18:
            return 0.0
        u /= nu
        v = m64.T @ u
        v /= np.linalg.norm(v) + 1e-18
    return float(np.linalg.norm(m64 @ v))


def sequence_nll(logits: np.ndarray, targets: np.ndarray, start_pos: int = 1, end_pos: int | None = None) -> float:
    end_p = targets.shape[1] if end_pos is None else end_pos
    z = logits[:, start_pos - 1 : end_p - 1, :]
    y = targets[:, start_pos:end_p]
    mx = np.max(z, axis=-1, keepdims=True)
    lse = mx[..., 0] + np.log(np.sum(np.exp(z - mx), axis=-1))
    picked = np.take_along_axis(z, y[..., None], axis=-1)[..., 0]
    return float(np.mean(lse - picked))


def kl_divergence_logits(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    zp = logits_p - np.max(logits_p, axis=-1, keepdims=True)
    zq = logits_q - np.max(logits_q, axis=-1, keepdims=True)
    log_p = zp - np.log(np.sum(np.exp(zp), axis=-1, keepdims=True))
    log_q = zq - np.log(np.sum(np.exp(zq), axis=-1, keepdims=True))
    p = np.exp(log_p)
    return float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))


HELD_OUT_PROSE_PASSAGES: tuple[str, ...] = (
    '"Where did you leave the brass lantern before sunset?" asked Sam.\n'
    '"I placed it beside the quiet harbor boathouse so we could find our way back home," said Lily.\n'
    '"Good thinking, let us walk north along the stone path together," said Sam.\n'
    '"I brought two warm apples and a folded map in my pocket," said Lily.\n',
    "Once upon a time, a curious little girl walked down to the clear brook to count smooth pebbles on the mossy bank. "
    "She found three white stones, four gray stones, and a tiny shiny shell near the wooden bridge. "
    "When the cool evening breeze blew across the meadow, she carried her basket home to show her grandmother.\n",
    '"In this Stag Hunt game, hunting stag together earns twenty points each, while chasing a hare earns five points," said the Referee.\n'
    '"The ridge looks clear tonight, so I promise to hunt stag with you," said Sam.\n'
    '"I trust your signal and choose stag so we win together," said Lily.\n',
    "A triangle has three straight sides and three corners, whereas a square has four equal sides and four right angles. "
    "If you place two matching right triangles together along their longest diagonal edge, they form a neat rectangle on the table.\n",
    '"Give one clear word that means the opposite of ancient," said James.\n'
    '"Modern is the opposite of ancient," said Lily.\n'
    '"Now give a synonym for courageous," said James.\n'
    '"Brave means the same thing as courageous," said Lily.\n',
    "The old lighthouse stood on the rocky point above the harbor. Every evening at dusk, the keeper climbed the spiral iron stairs, "
    "polished the curved glass lens, and lit the bright oil lamp so passing fishing boats could steer safely past the reef.\n",
    '"Exhibit B in the courtroom ledger shows muddy footprints leading toward the orchard shed at seven o\'clock," argued Sam.\n'
    '"Exhibit A proves my client was signing the harbor logbook two miles south at that exact minute," replied Lily.\n',
    "Clara and Mateo packed a wooden compass, a coil of rope, and dry kindling before hiking up the pine trail. "
    "Halfway up the ridge they paused by a cold spring to listen to the wind rustling through the branches.\n",
)


def forward_bpe_detailed(
    params: dict[str, np.ndarray],
    x_tokens: np.ndarray,
    *,
    zero_embed: bool = False,
    zero_pos: bool = False,
    ablate_heads: dict[int, list[int]] | None = None,
    knockout_channels: tuple[int, ...] | None = None,
) -> tuple[list[np.ndarray], np.ndarray, list[float], list[float]]:
    """Exact `float64` `models/bpe.sel` forward pass with counterfactual & ablation hooks."""
    bsz, seq_l = x_tokens.shape
    em = params["embed0.Em"].astype(np.float64)
    pos = params["posenc0.P"][:seq_l].astype(np.float64)
    v_sz, dm = em.shape
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    nh, dk, _ = params["attn0.Wq"].shape
    half = dm // 2
    quarter = dm // 4

    if zero_embed:
        h = np.broadcast_to(pos[None, :, :], (bsz, seq_l, dm)).copy()
    elif zero_pos:
        h = em[x_tokens].copy()
    else:
        h = em[x_tokens] + pos[None, :, :]
    if knockout_channels:
        h[:, :, list(knockout_channels)] = 0.0

    div_half = [float(np.linalg.norm(h[:, :, :half] - h[:, :, half:]) / (np.linalg.norm(h) + 1e-18))]
    div_quarter = [float(np.linalg.norm(h[:, :, :quarter] - h[:, :, quarter:half]) / (np.linalg.norm(h[:, :, :half]) + 1e-18))]

    attns: list[np.ndarray] = []
    inv_sqrt_dk = 1.0 / math.sqrt(float(dk))
    future_mask = np.triu(np.ones((seq_l, seq_l), dtype=bool), 1)[None, None, :, :]

    for b in range(nl):
        wq = params[f"attn{b}.Wq"].astype(np.float64)
        wk = params[f"attn{b}.Wk"].astype(np.float64)
        wv = params[f"attn{b}.Wv"].astype(np.float64)
        wo = params[f"attn{b}.Wo"].astype(np.float64)

        n1 = layernorm_np(h).reshape(bsz * seq_l, dm)
        q = (n1 @ wq.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        k = (n1 @ wk.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        v = (n1 @ wv.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2) - 1e9 * future_mask) * inv_sqrt_dk
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        attns.append(probs)

        att_h = probs @ v
        if ablate_heads and b in ablate_heads:
            for hh in ablate_heads[b]:
                att_h[:, hh, :, :] = 0.0
        att_2d = att_h.transpose(0, 2, 1, 3).reshape(bsz * seq_l, nh * dk)
        wo_2d = wo.transpose(1, 0, 2).reshape(dm, nh * dk)
        h = h + (att_2d @ wo_2d.T).reshape(bsz, seq_l, dm)
        if knockout_channels:
            h[:, :, list(knockout_channels)] = 0.0

        w1 = params[f"ffn{b}.W1"].astype(np.float64)
        b1 = params[f"ffn{b}.b1"].astype(np.float64)
        w2 = params[f"ffn{b}.W2"].astype(np.float64)
        b2 = params[f"ffn{b}.b2"].astype(np.float64)
        n2 = layernorm_np(h).reshape(bsz * seq_l, dm)
        h = h + (np.maximum(n2 @ w1.T + b1, 0.0) @ w2.T).reshape(bsz, seq_l, dm) + b2
        if knockout_channels:
            h[:, :, list(knockout_channels)] = 0.0

        div_half.append(float(np.linalg.norm(h[:, :, :half] - h[:, :, half:]) / (np.linalg.norm(h) + 1e-18)))
        div_quarter.append(float(np.linalg.norm(h[:, :, :quarter] - h[:, :, quarter:half]) / (np.linalg.norm(h[:, :, :half]) + 1e-18)))

    logits = (layernorm_np(h).reshape(bsz * seq_l, dm) @ params["out0.Wo"].astype(np.float64).T).reshape(bsz, seq_l, v_sz)
    return attns, logits, div_half, div_quarter


def run_audit(
    *,
    step0_npz: Path,
    trained_npz: Path,
    bpe_json: Path,
    sleep_npz: Path | None = None,
    seq_len: int = 64,
) -> dict[str, Any]:
    tok = StandaloneByteBPE.from_json(bpe_json)
    p0 = load_sel_npz(step0_npz)
    pt = load_sel_npz(trained_npz)
    ps = load_sel_npz(sleep_npz) if (sleep_npz and sleep_npz.is_file()) else {}

    v_sz, dm = pt["embed0.Em"].shape
    ctx_l = pt["posenc0.P"].shape[0]
    nl = sum(1 for k in pt if k.startswith("attn") and k.endswith(".Wq"))
    nh, dk, _ = pt["attn0.Wq"].shape
    dh = pt["ffn0.W1"].shape[0]
    half_dm = dm // 2
    half_nh = nh // 2
    quarter_dm = dm // 4

    report: dict[str, Any] = {
        "geometry": {"NL": nl, "DM": dm, "NH": nh, "DK": dk, "DH": dh, "L": ctx_l, "V": v_sz},
    }

    # 1. 24-Layer Norm Genealogy & Step-0 Twin Movement Table (Section 3, Plate 15 left)
    layer_table: list[dict[str, Any]] = []
    zero_init_layers: list[int] = []
    for b in range(nl):
        wo0 = p0[f"attn{b}.Wo"].astype(np.float64)
        wot = pt[f"attn{b}.Wo"].astype(np.float64)
        w20 = p0[f"ffn{b}.W2"].astype(np.float64)
        w2t = pt[f"ffn{b}.W2"].astype(np.float64)
        wq0 = p0[f"attn{b}.Wq"].astype(np.float64)
        wqt = pt[f"attn{b}.Wq"].astype(np.float64)

        f_wo0 = float(np.linalg.norm(wo0))
        f_wot = float(np.linalg.norm(wot))
        if f_wo0 < 1e-9:
            zero_init_layers.append(b)
        d_wq = wqt - wq0
        da = d_wq[:half_nh].ravel()
        db = d_wq[half_nh:].ravel()
        cos_tw = float(np.dot(da, db) / (np.linalg.norm(da) * np.linalg.norm(db) + 1e-18))
        asym = float(np.linalg.norm(da - db) / (math.sqrt(np.dot(da, da) + np.dot(db, db)) + 1e-18))

        layer_table.append({
            "layer": b,
            "wo_norm_step0": round(f_wo0, 4),
            "wo_norm_trained": round(f_wot, 4),
            "dwo_norm": round(float(np.linalg.norm(wot - wo0)), 4),
            "w2_norm_step0": round(float(np.linalg.norm(w20)), 4),
            "w2_norm_trained": round(float(np.linalg.norm(w2t)), 4),
            "dw2_norm": round(float(np.linalg.norm(w2t - w20)), 4),
            "dwq_rel_pct": round(100.0 * float(np.linalg.norm(d_wq) / (np.linalg.norm(wq0) + 1e-18)), 3),
            "twin_dwq_cosine": round(cos_tw, 4),
            "twin_asym_ratio": round(asym, 4),
        })
    report["layer_table"] = layer_table

    # 2. Plate 03 (`posenc0.P`) & Plates 04/12 (`embed0.Em` vs `out0.Wo` byte-band inversion)
    pos_t = pt["posenc0.P"].astype(np.float64)
    jumps = np.linalg.norm(pos_t[1:] - pos_t[:-1], axis=1)
    top_rows = [int(i + 1) for i in np.argsort(-jumps)[:6]]
    report["plate03_posenc"] = {
        "median_adjacent_row_jump_l2": round(float(np.median(jumps)), 4),
        "top_adjacent_row_discontinuities": [
            {"row": r, "jump_l2": round(float(jumps[r - 1]), 4)} for r in top_rows
        ],
        "tail_lag64_autocorr": round(pearson_corr(pos_t[ctx_l // 2 : -64], pos_t[ctx_l // 2 + 64 :]), 4) if ctx_l >= 256 else None,
        "corr_quarter0_vs_quarter1": round(pearson_corr(pos_t[:, :quarter_dm], pos_t[:, quarter_dm:half_dm]), 4),
        "corr_half0_vs_half1": round(pearson_corr(pos_t[:, :half_dm], pos_t[:, half_dm:]), 4),
    }

    def _vocab_band_norms(mat: np.ndarray) -> dict[str, float]:
        m64 = mat.astype(np.float64)
        rn = np.linalg.norm(m64, axis=1)
        dead_bytes = [i for i in range(256) if i < 32 or i >= 127]
        ascii_bytes = list(range(32, 127))
        return {
            "unused_ctrl_nonascii_bytes_mean_l2": round(float(rn[dead_bytes].mean()), 4),
            "printable_ascii_bytes_mean_l2": round(float(rn[ascii_bytes].mean()), 4),
            "early_bpe_merges_256_767_mean_l2": round(float(rn[256:768].mean()), 4),
            "late_bpe_merges_768_plus_mean_l2": round(float(rn[768:].mean()), 4),
        }

    report["plate04_embed0"] = _vocab_band_norms(pt["embed0.Em"])
    report["plate12_out0_wo"] = _vocab_band_norms(pt["out0.Wo"])

    # 3. Marchenko-Pastur Stable Rank vs Isotropic Gaussian Null (Plates 06, 10, 11)
    rng_mp = np.random.default_rng(7)
    g_sq = rng_mp.normal(size=(dm, dm))
    g_ff = rng_mp.normal(size=(dm, dh))
    mp_audit: dict[str, Any] = {
        "gaussian_null_sq_stable_rank": round(float(np.linalg.norm(g_sq) ** 2 / (top_singular_value(g_sq) ** 2)), 2),
        "gaussian_null_ffn_stable_rank": round(float(np.linalg.norm(g_ff) ** 2 / (top_singular_value(g_ff) ** 2)), 2),
    }
    del g_sq, g_ff
    for b in zero_init_layers:
        wo_2d = pt[f"attn{b}.Wo"].transpose(1, 0, 2).reshape(dm, dm)
        w2_2d = pt[f"ffn{b}.W2"]
        s1_wo = top_singular_value(wo_2d)
        s1_w2 = top_singular_value(w2_2d)
        mp_audit[f"L{b}"] = {
            "attn_Wo_stable_rank": round(float(np.linalg.norm(wo_2d) ** 2 / (s1_wo**2 + 1e-18)), 2),
            "ffn_W2_stable_rank": round(float(np.linalg.norm(w2_2d) ** 2 / (s1_w2**2 + 1e-18)), 2),
        }
    report["zero_init_stable_rank"] = mp_audit

    # 4. Online Plasticity ΔW SVD & Top Updated Vocabulary Tokens (Plate 13)
    if "out0.Wo" in ps:
        dw_out = ps["out0.Wo"].astype(np.float64) - pt["out0.Wo"].astype(np.float64)
        _, svals, _ = np.linalg.svd(dw_out, full_matrices=False)
        f2 = float(np.sum(svals**2))
        row_norms = np.linalg.norm(dw_out, axis=1)
        top_ids = [int(i) for i in np.argsort(-row_norms)[:8]]
        report["online_plasticity_out0_wo"] = {
            "frob_norm": round(math.sqrt(f2), 4),
            "sigma1": round(float(svals[0]), 4),
            "stable_rank": round(float(f2 / (svals[0] ** 2 + 1e-18)), 4),
            "top5_energy_pct": round(100.0 * float(np.sum(svals[:5] ** 2) / (f2 + 1e-18)), 2),
            "top_updated_tokens": [
                {"token_id": tid, "piece": repr(tok.decode_token(tid)), "row_l2": round(float(row_norms[tid]), 5)}
                for tid in top_ids
            ],
        }

    # 5. Real-BPE Forward Passes: Step-0 Twin Parity, Rung-2 vs Rung-4 Twin Divergence, Plates 08/09
    enc_batches = []
    for txt in HELD_OUT_PROSE_PASSAGES:
        ids = tok.encode(txt)
        while len(ids) < seq_len:
            ids = ids + tok.encode(" " + txt)
        enc_batches.append(ids[:seq_len])
    x_bpe = np.stack([np.asarray(row, dtype=np.int64) for row in enc_batches], axis=0)

    _, _, div_half_0, _ = forward_bpe_detailed(p0, x_bpe)
    attns_t, logits_t, div_half_t, div_quarter_t = forward_bpe_detailed(pt, x_bpe)
    mid_l = nl // 2
    wq_mid_0 = p0[f"attn{mid_l}.Wq"].astype(np.float64)
    wq_mid_t = pt[f"attn{mid_l}.Wq"].astype(np.float64)

    report["twin_divergence"] = {
        "step0_max_div_half_pct": round(100.0 * max(div_half_0), 6),
        "trained_fresh_half_div_L0_Lmid_Lend_pct": [round(100.0 * div_half_t[i], 3) for i in (0, mid_l, nl)],
        "trained_mature_quarter_div_L0_Lmid_Lend_pct": [round(100.0 * div_quarter_t[i], 3) for i in (0, mid_l, nl)],
        "fresh_half_all_depths": [round(x, 5) for x in div_half_t],
        "mature_quarter_all_depths": [round(x, 5) for x in div_quarter_t],
        f"L{mid_l}_H0_vs_H{half_nh}_decomposition": {
            "step0_diff_frob": round(float(np.linalg.norm(wq_mid_0[0] - wq_mid_0[half_nh])), 5),
            "trained_diff_frob": round(float(np.linalg.norm(wq_mid_t[0] - wq_mid_t[half_nh])), 5),
            "learned_differential_frob": round(
                float(np.linalg.norm((wq_mid_t[0] - wq_mid_0[0]) - (wq_mid_t[half_nh] - wq_mid_0[half_nh]))), 5
            ),
        },
    }

    # 6. Causal Residual Channel-Pair Knockout vs 24 Random Twin Pairs (Plate 16 right)
    if half_dm >= 585:
        _, lg_152, _, _ = forward_bpe_detailed(pt, x_bpe, knockout_channels=(152, 152 + half_dm))
        kl_152 = kl_divergence_logits(logits_t, lg_152)
        rng_ch = np.random.default_rng(2026)
        rand_cols = [int(c) for c in rng_ch.choice([c for c in range(half_dm) if c not in (152, 584)], size=24, replace=False)]
        null_kls = []
        for rc in rand_cols:
            _, lg_r, _, _ = forward_bpe_detailed(pt, x_bpe, knockout_channels=(rc, rc + half_dm))
            null_kls.append(kl_divergence_logits(logits_t, lg_r))
        mu_kl = float(np.mean(null_kls))
        sd_kl = float(np.std(null_kls))
        report["channel_knockout_ablation"] = {
            "pair_152_kl_nats": round(kl_152, 6),
            "random_24_pairs_mean_kl_nats": round(mu_kl, 6),
            "random_24_pairs_std_kl_nats": round(sd_kl, 6),
            "pair_152_z_score": round((kl_152 - mu_kl) / (sd_kl + 1e-18), 4),
        }

    # 7. Real-BPE L0 Counterfactual Attention Proof & Causal Head Ablations (Plate 17)
    rng_dist = np.random.default_rng(12345)
    x_distinct = np.stack(
        [rng_dist.choice(np.arange(300, min(3800, v_sz)), size=seq_len, replace=False) for _ in range(x_bpe.shape[0])],
        axis=0,
    ).astype(np.int64)
    attns_pos, _, _, _ = forward_bpe_detailed(pt, x_distinct, zero_embed=True)
    attns_cnt, _, _, _ = forward_bpe_detailed(pt, x_distinct, zero_pos=True)

    clean_nll = sequence_nll(logits_t, x_bpe)
    p0_live = attns_t[0].mean(axis=0)
    p0_pos = attns_pos[0].mean(axis=0)
    p0_cnt = attns_cnt[0].mean(axis=0)
    wq0 = pt["attn0.Wq"].astype(np.float64)
    wk0 = pt["attn0.Wk"].astype(np.float64)

    l0_heads = []
    for h in range(half_nh):
        lag1_pos = float(np.mean(np.diag(p0_pos[h], k=-1)))
        lag0_cnt = float(np.mean(np.diag(p0_cnt[h])[1:]))
        tr_qk = float(np.sum(wq0[h] * wk0[h]) / math.sqrt(float(dk)))
        _, lg_h, _, _ = forward_bpe_detailed(pt, x_bpe, ablate_heads={0: [h, h + half_nh]})
        dnll = sequence_nll(lg_h, x_bpe) - clean_nll
        role = "pos_prev_token_shift" if lag1_pos > 0.80 else ("content_self_affinity" if lag0_cnt > 0.80 else "broad_context_wedge")
        l0_heads.append({
            "head_pair": f"H{h}/H{h + half_nh}",
            "col_mod_8": h % 8,
            "role": role,
            "lag1_live_bpe": round(float(np.mean(np.diag(p0_live[h], k=-1))), 4),
            "lag0_live_bpe": round(float(np.mean(np.diag(p0_live[h])[1:])), 4),
            "lag1_pos_only_Em0": round(lag1_pos, 4),
            "lag0_content_only_P0": round(lag0_cnt, 4),
            "trace_WqT_Wk_scaled": round(tr_qk, 4),
            "ablate_pair_delta_nll_nats": round(dnll, 5),
        })

    group_abl: dict[str, Any] = {"clean_bpe_nll_nats_per_tok": round(clean_nll, 5)}
    for role_key in ("pos_prev_token_shift", "content_self_affinity", "broad_context_wedge"):
        hs = [idx for idx, item in enumerate(l0_heads) if item["role"] == role_key]
        if hs:
            all_hs = hs + [h + half_nh for h in hs]
            _, lg_g, _, _ = forward_bpe_detailed(pt, x_bpe, ablate_heads={0: all_hs})
            group_abl[role_key] = {
                "pairs": len(hs),
                "group_ablation_delta_nll_nats": round(sequence_nll(lg_g, x_bpe) - clean_nll, 5),
            }
    report["plate17_L0_counterfactual_proof"] = {"heads": l0_heads, "group_ablations": group_abl}

    # 8. All-Layer Induction Survey ([A B ... A] -> B repeated random sequences, Plate 18 right)
    half_seq = seq_len // 2
    rng_ind = np.random.default_rng(999)
    first_h = np.stack([rng_ind.choice(np.arange(300, min(3000, v_sz)), size=half_seq, replace=False) for _ in range(12)], axis=0)
    x_rep = np.concatenate([first_h, first_h], axis=1).astype(np.int64)
    attns_rep, lg_rep, _, _ = forward_bpe_detailed(pt, x_rep)
    nll_first = sequence_nll(lg_rep, x_rep, 1, half_seq)
    nll_second = sequence_nll(lg_rep, x_rep, half_seq + 1, seq_len)

    max_ind_by_layer = []
    max_prev_by_layer = []
    candidates = []
    offset = half_seq - 1
    for b in range(nl):
        pr = attns_rep[b].mean(axis=0)
        best_i, best_p = 0.0, 0.0
        for h in range(half_nh):
            im = float(np.mean([pr[h, i, i - offset] for i in range(half_seq, seq_len)]))
            pm = float(np.mean(np.diag(pr[h], k=-1)))
            best_i = max(best_i, im)
            best_p = max(best_p, pm)
            candidates.append((im, b, h))
        max_ind_by_layer.append(round(best_i, 4))
        max_prev_by_layer.append(round(best_p, 4))

    candidates.sort(reverse=True)
    top6_map: dict[int, list[int]] = {}
    for _, lb, hh in candidates[:6]:
        top6_map.setdefault(lb, []).extend([hh, hh + half_nh])
    _, lg_no_ind, _, _ = forward_bpe_detailed(pt, x_rep, ablate_heads=top6_map)
    nll_no_ind = sequence_nll(lg_no_ind, x_rep, half_seq + 1, seq_len)

    report["induction_survey"] = {
        "first_half_random_nll_nats": round(nll_first, 4),
        "second_half_repeat_nll_nats": round(nll_second, 4),
        "copy_advantage_nats": round(nll_first - nll_second, 4),
        "ablate_top6_induction_pairs_delta_nll_nats": round(nll_no_ind - nll_second, 4),
        "per_layer_max_prev_token_mass": max_prev_by_layer,
        "per_layer_max_induction_mass": max_ind_by_layer,
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible quantitative checkpoint & counterfactual attention audit.")
    ap.add_argument("--step0-npz", required=True, type=Path, help="Step-0 upscaled .npz checkpoint")
    ap.add_argument("--trained-npz", required=True, type=Path, help="Trained post-upscale .npz checkpoint")
    ap.add_argument("--bpe-json", required=True, type=Path, help="4,096-vocab byte-level bpe.json")
    ap.add_argument("--sleep-npz", default=None, type=Path, help="Optional online plasticity / sleep overlay .npz")
    ap.add_argument("--out-json", default=Path("results/audit_receipt.json"), type=Path, help="Output JSON receipt path")
    args = ap.parse_args()

    receipt = run_audit(
        step0_npz=args.step0_npz,
        trained_npz=args.trained_npz,
        bpe_json=args.bpe_json,
        sleep_npz=args.sleep_npz,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote audit receipt -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

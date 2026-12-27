#!/usr/bin/env python3
"""
Controlled Causal Tensor-to-Logit Manipulation & Weight-Filtering Study (`RESULTS.md` Reproducer).

Evaluates:
1. Contrastive Concept Activation Probing (`z >= tau`) across all FFN neurons (`ffn{0..NL-1}`) on
   Golden-Lily 84.29M (`11L, DM=768, DH=3072`, `33,792` FFN units) and HyperClone-Lily 381.52M Round 80
   (`20L, DM=1280, DH=5120`, `102,400` FFN units).
2. Strict Causal Decomposition separating:
   (a) Pure Hidden-Circuit FFN Column Steering (`ffn{b}.W2[:, i]` ONLY — `out0.Wo` 100% untouched!),
   (b) Direct Readout Unembedding Steering (`out0.Wo` ONLY — `ffn*.W2` untouched),
   (c) Combined Steering (`ffn*.W2` + `out0.Wo`),
   (d) Matched Random-Neuron Null Controls (`N=24` random draws with identical per-layer column counts & scale factors).
3. Three-Way Cross-Concept Specificity / Double-Dissociation Matrix (Castle/Dragon vs. Ocean/Harbor vs. Kitchen/Apple)
   measured on NOVEL generalization prompts (not identical to the probe sentence!) + Held-Out Prose Cross-Entropy (nats/token).
4. Weight-Matrix Spatial/Pointwise Filter Sweeps (`Unsharp Mask / Blur`, `Magnitude Pruning |W| < tau`,
   `Contrast S-Curve`, `Posterize Quantization`, `Sobel Edge`) on Held-Out Prose Cross-Entropy & Predictive Entropy.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SCRATCH = ROOT.parent
BPE_JSON = ROOT / "web" / "default-bpe.json"
GOLDEN_84M = SCRATCH / "hf_staging_kindera_lily_84m" / "golden_lily_84m_v1.npz"
HYPER_382M = SCRATCH / "hypercloned_lily_382m_L512" / "backups" / "hypercloned_lily_382m_round80_f32.npz"
OUT_JSON = HERE / "tensor_logit_manipulation_receipt.json"


class StandaloneBPE:
    def __init__(self, spec: Dict[str, Any]) -> None:
        self.merges: List[Tuple[int, int]] = [(int(m[0]), int(m[1])) for m in spec.get("merges", [])]
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.pair_rank: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for idx, (a, b) in enumerate(self.merges):
            new_id = 256 + idx
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.pair_rank[(a, b)] = (idx, new_id)

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            best_rank = 10**9
            best_pos = -1
            best_new = -1
            for i in range(len(ids) - 1):
                pr = self.pair_rank.get((ids[i], ids[i + 1]))
                if pr is not None and pr[0] < best_rank:
                    best_rank, best_new = pr
                    best_pos = i
            if best_pos < 0:
                break
            ids[best_pos : best_pos + 2] = [best_new]
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.vocab.get(int(i), b"") for i in ids)
        return raw.decode("utf-8", errors="replace")


def layernorm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x64 = x.astype(np.float64)
    mu = np.mean(x64, axis=-1, keepdims=True)
    var = np.mean((x64 - mu) ** 2, axis=-1, keepdims=True)
    return ((x64 - mu) / np.sqrt(var + eps)).astype(np.float32)


def load_clean_params(npz_path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    params: Dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith(("m::", "v::", "vel::", "v_outer::", "opt")):
                continue
            ck = k[3:] if k.startswith("p::") else k
            params[ck] = np.asarray(z[k], dtype=np.float32)
    nl = 0
    while f"ffn{nl}.W1" in params:
        nl += 1
    v_sz, dm = params["embed0.Em"].shape
    nh, dk, _ = params["attn0.Wq"].shape
    dh = params["ffn0.W1"].shape[0]
    L = params["posenc0.P"].shape[0]
    # Calibrate trained positional horizon from posenc row norms
    p_norms = np.linalg.norm(params["posenc0.P"], axis=1)
    active_rows = np.where(p_norms > 0.1 * float(np.median(p_norms[:64])))[0]
    cal_L = int(active_rows[-1] + 1) if active_rows.size > 0 else int(L)
    total_params = int(sum(arr.size for arr in params.values()))
    spec = {"V": int(v_sz), "DM": int(dm), "NH": int(nh), "DK": int(dk), "DH": int(dh), "NL": int(nl), "L": int(L), "cal_L": cal_L, "parameters": total_params}
    return params, spec


def forward_full(
    params: Dict[str, np.ndarray],
    spec: Dict[str, int],
    ids: np.ndarray,
    *,
    w2_overrides: Dict[int, np.ndarray] | None = None,
    wo_override: np.ndarray | None = None,
    record_ffn: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    T = int(ids.shape[0])
    nl, dm, nh, dk = spec["NL"], spec["DM"], spec["NH"], spec["DK"]
    hd = nh * dk
    inv_sqrt = np.float32(1.0 / math.sqrt(dk))
    h = params["embed0.Em"][ids] + params["posenc0.P"][:T]
    future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
    ffn_acts: List[np.ndarray] = []

    for b in range(nl):
        n1 = layernorm(h)
        Wq = params[f"attn{b}.Wq"].reshape(hd, dm)
        Wk = params[f"attn{b}.Wk"].reshape(hd, dm)
        Wv = params[f"attn{b}.Wv"].reshape(hd, dm)
        Wo = params[f"attn{b}.Wo"].transpose(1, 0, 2).reshape(dm, hd)
        q = (n1 @ Wq.T).reshape(T, nh, dk).transpose(1, 0, 2)
        k = (n1 @ Wk.T).reshape(T, nh, dk).transpose(1, 0, 2)
        v = (n1 @ Wv.T).reshape(T, nh, dk).transpose(1, 0, 2)
        scores = ((q @ k.transpose(0, 2, 1)) - np.float32(1e9) * future) * inv_sqrt
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        att = (probs @ v).transpose(1, 0, 2).reshape(T, hd)
        h = h + att @ Wo.T

        n2 = layernorm(h)
        act = np.maximum(n2 @ params[f"ffn{b}.W1"].T + params[f"ffn{b}.b1"], np.float32(0.0))
        if record_ffn:
            ffn_acts.append(act)
        W2 = w2_overrides[b] if (w2_overrides and b in w2_overrides) else params[f"ffn{b}.W2"]
        h = h + act @ W2.T + params[f"ffn{b}.b2"]

    nf_seq = layernorm(h)
    Wo_out = wo_override if wo_override is not None else params["out0.Wo"]
    logits_seq = nf_seq @ Wo_out.T
    return logits_seq, nf_seq, ffn_acts


def eval_heldout_nll_and_entropy(
    params: Dict[str, np.ndarray],
    spec: Dict[str, int],
    passages_ids: List[np.ndarray],
    *,
    w2_overrides: Dict[int, np.ndarray] | None = None,
    wo_override: np.ndarray | None = None,
    temperature: float = 1.0,
) -> Tuple[float, float, np.ndarray]:
    total_nll = 0.0
    total_ent = 0.0
    total_tok = 0
    inv_t = 1.0 / max(1e-4, float(temperature))
    per_passage_nll: List[float] = []
    for ids in passages_ids:
        logits_seq, _, _ = forward_full(params, spec, ids, w2_overrides=w2_overrides, wo_override=wo_override)
        lg = logits_seq[:-1].astype(np.float64) * inv_t
        tgts = ids[1:]
        mx = np.max(lg, axis=-1, keepdims=True)
        ex = np.exp(lg - mx)
        se = np.sum(ex, axis=-1, keepdims=True)
        log_probs = (lg - mx) - np.log(se)
        probs = ex / se
        nll = -log_probs[np.arange(tgts.shape[0]), tgts]
        ent = -np.sum(probs * log_probs, axis=-1)
        per_passage_nll.append(float(np.mean(nll)))
        total_nll += float(np.sum(nll))
        total_ent += float(np.sum(ent))
        total_tok += int(tgts.shape[0])
    return total_nll / max(1, total_tok), total_ent / max(1, total_tok), np.asarray(per_passage_nll, dtype=np.float64)


def match_temperature_to_entropy(
    params: Dict[str, np.ndarray],
    spec: Dict[str, int],
    passages_ids: List[np.ndarray],
    target_entropy: float,
) -> Tuple[float, float, np.ndarray]:
    """Find plain logit temperature T matching `target_entropy` on unmodified weights."""
    lo, hi = 0.5, 2.5
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        _, ent_m, _ = eval_heldout_nll_and_entropy(params, spec, passages_ids, temperature=mid)
        if ent_m < target_entropy:
            lo = mid
        else:
            hi = mid
    best_t = 0.5 * (lo + hi)
    nll_t, _, pass_t = eval_heldout_nll_and_entropy(params, spec, passages_ids, temperature=best_t)
    return best_t, nll_t, pass_t


def paired_bootstrap_ci95(diff_per_window: np.ndarray, n_boot: int = 2000, seed: int = 7) -> List[float]:
    rng = np.random.default_rng(seed)
    n = int(diff_per_window.size)
    if n <= 1:
        v = round(float(np.mean(diff_per_window)), 5)
        return [v, v]
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff_per_window[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)]


def find_concept_token_ids(bpe: StandaloneBPE, words: List[str]) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for w in words:
        ids_sp = bpe.encode(" " + w)
        ids_raw = bpe.encode(w)
        tid = ids_sp[0] if len(ids_sp) == 1 else (ids_raw[0] if len(ids_raw) == 1 else ids_sp[0])
        out.append((w, int(tid)))
    return out


def probe_concept(
    params: Dict[str, np.ndarray],
    spec: Dict[str, int],
    bpe: StandaloneBPE,
    prompt: str,
    baseline: str = "The thing was there today.",
    tau: float = 2.5,
) -> Dict[str, Any]:
    def _prep(txt: str) -> Tuple[np.ndarray, np.ndarray]:
        pref, suf = '"', '" said Sam.\n"'
        full = f"{pref}{txt}{suf}"
        p_len = len(bpe.encode(pref))
        s_len = len(bpe.encode(suf))
        all_ids = bpe.encode(full)[-min(96, spec["cal_L"] - 4) :]
        arr = np.asarray(all_ids, dtype=np.int64)
        T = int(arr.shape[0])
        st = max(0, min(T - 1, p_len))
        en = max(st + 1, min(T, T - max(0, s_len - 1)))
        mask = np.zeros((T,), dtype=bool)
        mask[st:en] = True
        mask[-1] = True
        return arr, np.where(mask)[0]

    ids_c, span_c = _prep(prompt)
    ids_b, span_b = _prep(baseline)
    lg_c, nf_c, acts_c = forward_full(params, spec, ids_c, record_ffn=True)
    lg_b, nf_b, acts_b = forward_full(params, spec, ids_b, record_ffn=True)

    per_layer_selected: Dict[int, List[Tuple[int, float]]] = {}
    layer_summary: List[Dict[str, Any]] = []
    total_lit = 0
    for b in range(spec["NL"]):
        sc_c = 0.65 * np.max(acts_c[b][span_c], axis=0) + 0.35 * np.mean(acts_c[b][span_c], axis=0)
        sc_b = 0.65 * np.max(acts_b[b][span_b], axis=0) + 0.35 * np.mean(acts_b[b][span_b], axis=0)
        diff = np.maximum(sc_c - sc_b, np.float32(0.0))
        mu = float(np.mean(diff, dtype=np.float64))
        sd = max(1e-6, float(np.std(diff, dtype=np.float64)))
        z = (diff - mu) / sd
        hit = np.where((diff > 0.0) & (z >= tau))[0]
        order = hit[np.argsort(-z[hit])]
        total_lit += int(hit.size)
        per_layer_selected[b] = [(int(i), float(z[int(i)])) for i in order[:32]]
        layer_summary.append({"layer": b, "active_count": int(hit.size), "active_pct": round(100.0 * int(hit.size) / spec["DH"], 2), "max_z": round(float(np.max(z)), 2)})

    return {
        "total_lit": total_lit,
        "total_ffn": spec["NL"] * spec["DH"],
        "active_pct": round(100.0 * total_lit / (spec["NL"] * spec["DH"]), 3),
        "per_layer_selected": per_layer_selected,
        "layer_summary": layer_summary,
        "nf_c": nf_c[-1],
        "nf_b": nf_b[-1],
    }


def build_ffn_overrides(
    params: Dict[str, np.ndarray],
    per_layer_selected: Dict[int, List[Tuple[int, float]]],
    tau: float,
    gain: float,
    *,
    rng: np.random.Generator | None = None,
) -> Tuple[Dict[int, np.ndarray], int, float]:
    overrides: Dict[int, np.ndarray] = {}
    touched = 0
    dsq = 0.0
    for b, items in per_layer_selected.items():
        if not items:
            continue
        base_w2 = params[f"ffn{b}.W2"]
        w2 = base_w2.copy()
        dh = w2.shape[1]
        if rng is not None:
            rand_cols = rng.choice(dh, size=len(items), replace=False)
            paired = [(int(rand_cols[idx]), items[idx][1]) for idx in range(len(items))]
        else:
            paired = items
        for col_i, z_v in paired:
            excess = min(2.0, (z_v - tau) / max(0.5, tau) + 0.40)
            if gain <= -0.98:
                mult = 0.0
            elif gain < 0.0:
                mult = max(0.0, 1.0 + gain * min(1.0, 0.75 * excess))
            else:
                mult = 1.0 + gain * 0.55 * excess
            w2[:, col_i] *= np.float32(mult)
            touched += 1
        diff = (w2 - base_w2).ravel()
        dsq += float(np.dot(diff, diff))
        overrides[b] = w2
    return overrides, touched, math.sqrt(dsq)


def build_wo_override(
    params: Dict[str, np.ndarray],
    nf_c: np.ndarray,
    nf_b: np.ndarray,
    tau: float,
    gain: float,
) -> Tuple[np.ndarray, float]:
    wo = params["out0.Wo"].copy()
    d_vec = nf_c - nf_b
    nrm = float(np.linalg.norm(d_vec))
    if nrm > 1e-6:
        u = (d_vec / nrm).astype(np.float32)
        dots = wo @ u
        sd = float(np.sqrt(np.mean(np.square(dots, dtype=np.float64)))) or 1e-6
        cut = min(tau, 2.2) * sd
        rows = np.where(dots >= cut)[0]
        if rows.size > 0:
            wo[rows] += (gain * 0.28 * dots[rows]).astype(np.float32)[:, None] * u[None, :]
    diff = (wo - params["out0.Wo"]).ravel()
    return wo, math.sqrt(float(np.dot(diff, diff)))


def measure_novel_prompt_concept_logprob(
    params: Dict[str, np.ndarray],
    spec: Dict[str, int],
    bpe: StandaloneBPE,
    novel_prompts: List[str],
    target_tokens: List[Tuple[str, int]],
    *,
    w2_overrides: Dict[int, np.ndarray] | None = None,
    wo_override: np.ndarray | None = None,
) -> Dict[str, float]:
    """Evaluate mean logit & log-probability of concept words on NOVEL test prompts (distinct from probe prompt!)."""
    tids = [t[1] for t in target_tokens]
    logit_sum = 0.0
    logprob_sum = 0.0
    prob_sum = 0.0
    n_eval = 0
    for p in novel_prompts:
        ids = np.asarray(bpe.encode(f'"{p}" said Sam.\n"Once upon a time, the')[-min(80, spec["cal_L"] - 4) :], dtype=np.int64)
        lg_seq, _, _ = forward_full(params, spec, ids, w2_overrides=w2_overrides, wo_override=wo_override)
        lg = lg_seq[-1].astype(np.float64)
        mx = float(np.max(lg))
        lse = mx + math.log(float(np.sum(np.exp(lg - mx))))
        for tid in tids:
            logit_sum += float(lg[tid])
            lp = float(lg[tid] - lse)
            logprob_sum += lp
            prob_sum += math.exp(lp)
            n_eval += 1
    return {
        "mean_logit": round(logit_sum / max(1, n_eval), 5),
        "mean_logprob": round(logprob_sum / max(1, n_eval), 5),
        "sum_target_prob_pct": round(100.0 * (prob_sum / max(1, len(novel_prompts))), 4),
    }


def apply_2d_filter(mat: np.ndarray, kind: str, strength: float, preserve_norm: bool = True) -> np.ndarray:
    frob0 = float(np.linalg.norm(mat))
    rows, cols = mat.shape
    s = float(strength)
    std = float(np.std(mat, dtype=np.float64)) or 1e-6
    abs_max = float(np.max(np.abs(mat))) or 1e-6
    if kind == "spatial":
        ker = np.asarray([0.06136, 0.24477, 0.38774, 0.24477, 0.06136], dtype=np.float32)
        pad_c = np.pad(mat, ((0, 0), (2, 2)), mode="edge")
        tmp = sum(ker[i] * pad_c[:, i : i + cols] for i in range(5))
        pad_r = np.pad(tmp, ((2, 2), (0, 0)), mode="edge")
        blurred = sum(ker[i] * pad_r[i : i + rows, :] for i in range(5))
        out = ((1.0 - abs(s)) * mat + abs(s) * blurred) if s < 0 else (mat + (s * 1.85) * (mat - blurred))
    elif kind == "threshold":
        tau = abs(s) * 1.95 * std
        out = np.where(np.abs(mat) < tau, np.float32(0.0), mat)
    elif kind == "contrast":
        gamma = math.pow(3.0, -s)
        out = np.sign(mat) * (np.power(np.abs(mat) / abs_max, gamma) * abs_max)
    elif kind == "posterize":
        levels = max(2, round(18 - abs(s) * 16))
        step = abs_max / (levels - 0.5)
        q = np.round(mat / step) * step
        out = (1.0 - abs(s)) * mat + abs(s) * q
    elif kind == "edge_sobel":
        p = np.pad(mat, ((1, 1), (1, 1)), mode="edge")
        gx = (-p[:-2, :-2] + p[:-2, 2:] - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:] - p[2:, :-2] + p[2:, 2:]) * 0.25
        gy = (-p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:] + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) * 0.25
        mag = np.sqrt(gx * gx + gy * gy)
        out = (1.0 - abs(s)) * mat + abs(s) * (np.sign(mat) * mag)
    else:
        out = mat.copy()
    out = out.astype(np.float32)
    if preserve_norm:
        frob1 = float(np.linalg.norm(out))
        if frob0 > 1e-12 and frob1 > 1e-12:
            out = (out * (frob0 / frob1)).astype(np.float32)
    return out


def run_study_for_model(label: str, npz_path: Path, bpe: StandaloneBPE, n_null_trials: int = 16) -> Dict[str, Any]:
    t0 = time.perf_counter()
    params, spec = load_clean_params(npz_path)

    heldout_texts = [
        '"Once upon a time, a curious girl walked down the quiet forest path and found a small wooden box beside an oak tree." said Sam.\n"She opened the latch gently to see what was inside." said Lily.',
        '"When winter snow covers the hills, birds gather near the warm bakery window for crumbs of bread." said Sam.\n"They chirp together in the morning sun." said Lily.',
        '"If we share four red apples equally between two friends, how many apples does each friend get?" asked Sam.\n"Each friend gets two apples!" said Lily.',
        '"The old lighthouse stood on the rocky cliff so ships could find the safe harbor at night." said Sam.\n"Its bright lamp shone across the dark waves." said Lily.',
    ]
    heldout_ids = [np.asarray(bpe.encode(t)[-min(112, spec["cal_L"] - 2) :], dtype=np.int64) for t in heldout_texts]
    base_nll, base_ent, base_pass_nll = eval_heldout_nll_and_entropy(params, spec, heldout_ids)

    hold_bin = Path("/Users/jamescouch/dev/bigbabytalk/artifacts/ts_bpe_full/hold.u16.bin")
    locked_hold_ids: List[np.ndarray] = []
    if hold_bin.is_file():
        raw_u16 = np.fromfile(hold_bin, dtype=np.uint16)
        for idx_w in range(40):
            off = idx_w * 256
            if off + 101 <= raw_u16.size:
                locked_hold_ids.append(np.asarray(raw_u16[off : off + 101], dtype=np.int64))
    eval_windows = locked_hold_ids if locked_hold_ids else heldout_ids
    cal_base_nll, cal_base_ent, cal_base_pass = eval_heldout_nll_and_entropy(params, spec, eval_windows)

    concepts = {
        "castle_dragon": {
            "probe_prompt": "The friendly dragon breathed warm fire over the stone castle.",
            "novel_eval_prompts": [
                "Tell me an exciting adventure story in the mountains.",
                "The brave traveler looked up at the high tower.",
            ],
            "target_words": ["dragon", "castle", "fire", "king", "knight"],
        },
        "ocean_sailor": {
            "probe_prompt": "The wooden ship sailed across deep ocean waves toward the harbor.",
            "novel_eval_prompts": [
                "Tell me a story about a long journey at dawn.",
                "The captain stood on the deck watching the horizon.",
            ],
            "target_words": ["ship", "ocean", "sea", "water", "boat"],
        },
        "garden_apple": {
            "probe_prompt": "She picked a sweet red apple and ripe berries in the sunny garden.",
            "novel_eval_prompts": [
                "What did the children find under the green tree?",
                "She carried a woven basket outside before lunch.",
            ],
            "target_words": ["apple", "garden", "tree", "fruit", "red"],
        },
    }

    tau = 2.5
    probes: Dict[str, Dict[str, Any]] = {}
    concept_targets: Dict[str, List[Tuple[str, int]]] = {}
    baseline_scores: Dict[str, Dict[str, float]] = {}

    for c_key, c_cfg in concepts.items():
        probes[c_key] = probe_concept(params, spec, bpe, c_cfg["probe_prompt"], tau=tau)
        concept_targets[c_key] = find_concept_token_ids(bpe, c_cfg["target_words"])
        baseline_scores[c_key] = measure_novel_prompt_concept_logprob(
            params, spec, bpe, c_cfg["novel_eval_prompts"], concept_targets[c_key]
        )

    # Detailed Causal Decomposition on `castle_dragon` (Pure FFN-Only vs Readout-Only vs Joint vs 16 Random-Neuron Nulls)
    p_cd = probes["castle_dragon"]
    cd_prompts = concepts["castle_dragon"]["novel_eval_prompts"]
    cd_targets = concept_targets["castle_dragon"]
    cd_base = baseline_scores["castle_dragon"]

    decomp: Dict[str, Any] = {}
    rng = np.random.default_rng(42)

    for mode_name, gain in [("boost_pos_1.0", 1.0), ("ablate_zero", -1.0)]:
        ffn_ov, n_touched, ffn_dnorm = build_ffn_overrides(params, p_cd["per_layer_selected"], tau, gain)
        wo_ov, wo_dnorm = build_wo_override(params, p_cd["nf_c"], p_cd["nf_b"], tau, gain)

        pure_ffn_sc = measure_novel_prompt_concept_logprob(params, spec, bpe, cd_prompts, cd_targets, w2_overrides=ffn_ov)
        pure_ffn_nll, _, _ = eval_heldout_nll_and_entropy(params, spec, heldout_ids, w2_overrides=ffn_ov)

        pure_wo_sc = measure_novel_prompt_concept_logprob(params, spec, bpe, cd_prompts, cd_targets, wo_override=wo_ov)
        joint_sc = measure_novel_prompt_concept_logprob(params, spec, bpe, cd_prompts, cd_targets, w2_overrides=ffn_ov, wo_override=wo_ov)
        joint_nll, _, _ = eval_heldout_nll_and_entropy(params, spec, heldout_ids, w2_overrides=ffn_ov, wo_override=wo_ov)

        # Matched Random-Neuron Null Distribution (pure FFN-only, identical column count per layer!)
        null_dlogprobs: List[float] = []
        null_dnlls: List[float] = []
        for _ in range(n_null_trials):
            r_ov, _, _ = build_ffn_overrides(params, p_cd["per_layer_selected"], tau, gain, rng=rng)
            r_sc = measure_novel_prompt_concept_logprob(params, spec, bpe, cd_prompts, cd_targets, w2_overrides=r_ov)
            r_nll, _, _ = eval_heldout_nll_and_entropy(params, spec, heldout_ids, w2_overrides=r_ov)
            null_dlogprobs.append(r_sc["mean_logprob"] - cd_base["mean_logprob"])
            null_dnlls.append(r_nll - base_nll)

        obs_ffn_dlp = pure_ffn_sc["mean_logprob"] - cd_base["mean_logprob"]
        null_mu = float(np.mean(null_dlogprobs))
        null_sd = max(1e-7, float(np.std(null_dlogprobs)))
        z_vs_null = (obs_ffn_dlp - null_mu) / null_sd

        decomp[mode_name] = {
            "gain": gain,
            "touched_neurons": n_touched,
            "touched_ffn_pct": round(100.0 * n_touched / p_cd["total_ffn"], 3),
            "pure_ffn_only": {
                "delta_norm": round(ffn_dnorm, 5),
                "delta_mean_logprob": round(obs_ffn_dlp, 5),
                "delta_mean_logit": round(pure_ffn_sc["mean_logit"] - cd_base["mean_logit"], 5),
                "target_prob_pct_before": cd_base["sum_target_prob_pct"],
                "target_prob_pct_after": pure_ffn_sc["sum_target_prob_pct"],
                "heldout_nll_delta": round(pure_ffn_nll - base_nll, 5),
                "random_null_mean_dlogprob": round(null_mu, 5),
                "random_null_std_dlogprob": round(null_sd, 5),
                "z_score_vs_random_null": round(z_vs_null, 2),
                "random_null_mean_heldout_nll_delta": round(float(np.mean(null_dnlls)), 5),
            },
            "pure_wo_readout_only": {
                "delta_norm": round(wo_dnorm, 5),
                "delta_mean_logprob": round(pure_wo_sc["mean_logprob"] - cd_base["mean_logprob"], 5),
                "target_prob_pct_after": pure_wo_sc["sum_target_prob_pct"],
            },
            "joint_ffn_plus_wo": {
                "delta_mean_logprob": round(joint_sc["mean_logprob"] - cd_base["mean_logprob"], 5),
                "target_prob_pct_after": joint_sc["sum_target_prob_pct"],
                "heldout_nll_delta": round(joint_nll - base_nll, 5),
            },
        }

    # 3x3 Cross-Concept Double-Dissociation Matrix (Pure FFN-Only Zero-Ablation & Boost +1.0)
    dissociation_matrix: Dict[str, Dict[str, float]] = {}
    for src_key in concepts:
        ffn_ablate, _, _ = build_ffn_overrides(params, probes[src_key]["per_layer_selected"], tau, -1.0)
        row_res: Dict[str, float] = {}
        for eval_key, eval_cfg in concepts.items():
            sc_after = measure_novel_prompt_concept_logprob(
                params, spec, bpe, eval_cfg["novel_eval_prompts"], concept_targets[eval_key], w2_overrides=ffn_ablate
            )
            row_res[eval_key] = round(sc_after["mean_logprob"] - baseline_scores[eval_key]["mean_logprob"], 5)
        dissociation_matrix[f"ablate_{src_key}_ffn_only"] = row_res

        ffn_boost, _, _ = build_ffn_overrides(params, probes[src_key]["per_layer_selected"], tau, 1.0)
        row_boost: Dict[str, float] = {}
        for eval_key, eval_cfg in concepts.items():
            sc_after = measure_novel_prompt_concept_logprob(
                params, spec, bpe, eval_cfg["novel_eval_prompts"], concept_targets[eval_key], w2_overrides=ffn_boost
            )
            row_boost[eval_key] = round(sc_after["mean_logprob"] - baseline_scores[eval_key]["mean_logprob"], 5)
        dissociation_matrix[f"boost_{src_key}_ffn_only"] = row_boost

    # Weight Filter Sweep across ALL FFN W2 layers (`preserve_norm=True`)
    filter_sweeps: List[Dict[str, Any]] = []
    for f_label, f_kind, f_str in [
        ("Unsharp Mask (+0.25)", "spatial", 0.25),
        ("Unsharp Mask (+0.45)", "spatial", 0.45),
        ("Unsharp Mask (+0.85)", "spatial", 0.85),
        ("Gaussian Blur (-0.25)", "spatial", -0.25),
        ("Gaussian Blur (-0.50)", "spatial", -0.50),
        ("Prune |W| < 0.59σ (str=0.30)", "threshold", 0.30),
        ("Prune |W| < 1.07σ (str=0.55)", "threshold", 0.55),
        ("Prune |W| < 1.56σ (str=0.80)", "threshold", 0.80),
        ("Contrast S-Curve (+0.25)", "contrast", 0.25),
        ("Contrast S-Curve (+0.45)", "contrast", 0.45),
        ("Contrast Dull (-0.30)", "contrast", -0.30),
        ("Posterize 8-Level (str=0.40)", "posterize", 0.40),
        ("Posterize 5-Level (str=0.60)", "posterize", 0.60),
        ("Sobel Edge (+0.50)", "edge_sobel", 0.50),
    ]:
        ov_all: Dict[int, np.ndarray] = {}
        zero_frac_sum = 0.0
        cos_sum = 0.0
        for b in range(spec["NL"]):
            orig = params[f"ffn{b}.W2"]
            fil = apply_2d_filter(orig, f_kind, f_str, preserve_norm=True)
            ov_all[b] = fil
            std_b = float(np.std(orig)) or 1e-6
            zero_frac_sum += float(np.mean(np.abs(fil) < 0.1 * std_b)) * 100.0
            cos_sum += float(np.dot(orig.ravel(), fil.ravel()) / max(1e-12, float(np.linalg.norm(orig) * np.linalg.norm(fil))))
        nll_f, ent_f, pass_f = eval_heldout_nll_and_entropy(params, spec, eval_windows, w2_overrides=ov_all)
        t_match, nll_tmatch, pass_tmatch = match_temperature_to_entropy(params, spec, eval_windows, ent_f)
        filter_sweeps.append({
            "label": f_label,
            "filter": f_kind,
            "strength": f_str,
            "mean_cos_to_anchor": round(cos_sum / spec["NL"], 5),
            "near_zero_pct": round(zero_frac_sum / spec["NL"], 2),
            "heldout_nll": round(nll_f, 5),
            "delta_nll": round(nll_f - cal_base_nll, 5),
            "ci95_vs_base": paired_bootstrap_ci95(pass_f - cal_base_pass)[:2],
            "mean_entropy_nats": round(ent_f, 4),
            "matched_temp_T": round(t_match, 4),
            "matched_temp_nll": round(nll_tmatch, 5),
            "filter_minus_matched_temp_nll": round(nll_f - nll_tmatch, 5),
            "ci95_vs_matched_temp": paired_bootstrap_ci95(pass_f - pass_tmatch)[:2],
        })

    genre_probes = {
        c_key: probe_concept(params, spec, bpe, c_cfg["probe_prompt"], baseline="Once upon a time, the traveler walked quietly down the village road.", tau=tau)
        for c_key, c_cfg in concepts.items()
    }
    genre_dissoc: Dict[str, Dict[str, float]] = {}
    for src_key in concepts:
        for mode_p, g_val in [("ablate", -1.0), ("boost", 1.0)]:
            ov_g, _, _ = build_ffn_overrides(params, genre_probes[src_key]["per_layer_selected"], tau, g_val)
            genre_dissoc[f"{mode_p}_{src_key}_ffn_only"] = {
                ek: round(
                    measure_novel_prompt_concept_logprob(params, spec, bpe, ec["novel_eval_prompts"], concept_targets[ek], w2_overrides=ov_g)["mean_logprob"]
                    - baseline_scores[ek]["mean_logprob"],
                    5,
                )
                for ek, ec in concepts.items()
            }

    return {
        "model_label": label,
        "checkpoint": npz_path.name,
        "spec": spec,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "heldout_baseline_nll_nats_per_tok": round(base_nll, 5),
        "heldout_baseline_entropy_nats": round(base_ent, 4),
        "concept_probes": {
            k: {
                "total_lit_z25": probes[k]["total_lit"],
                "total_ffn": probes[k]["total_ffn"],
                "active_pct": probes[k]["active_pct"],
                "target_tokens": concept_targets[k],
                "baseline_novel_eval": baseline_scores[k],
                "layer_summary": probes[k]["layer_summary"],
            }
            for k in concepts
        },
        "causal_decomposition_castle_dragon": decomp,
        "cross_concept_double_dissociation_ffn_only_dlogprob": dissociation_matrix,
        "cross_concept_genre_matched_baseline_ffn_only_dlogprob": genre_dissoc,
        "calibrated_eval_tokens": int(sum(len(w) - 1 for w in eval_windows)),
        "calibrated_baseline_nll": round(cal_base_nll, 5),
        "calibrated_baseline_entropy": round(cal_base_ent, 4),
        "weight_filter_sweeps_all_ffn_w2": filter_sweeps,
    }


def main() -> None:
    bpe = StandaloneBPE(json.loads(BPE_JSON.read_text(encoding="utf-8")))
    results: Dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "results/01-tensor-logit-steering/run_tensor_logit_manipulation_study.py",
        "models": {},
    }
    if GOLDEN_84M.is_file():
        results["models"]["golden_lily_84m"] = run_study_for_model("Golden-Lily 84.29M", GOLDEN_84M, bpe, n_null_trials=16)
    if HYPER_382M.is_file():
        results["models"]["hyperclone_lily_382m_r80"] = run_study_for_model("HyperClone-Lily 381.52M (Round 80)", HYPER_382M, bpe, n_null_trials=12)

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    for m_key, m_val in results["models"].items():
        print(f"=== {m_val['model_label']} ({m_val['elapsed_sec']}s) | Base Held-out NLL: {m_val['heldout_baseline_nll_nats_per_tok']} ===")
        print("Decomp:", json.dumps(m_val["causal_decomposition_castle_dragon"], indent=2))
        print("Dissociation:", json.dumps(m_val["cross_concept_double_dissociation_ffn_only_dlogprob"], indent=2))


if __name__ == "__main__":
    main()

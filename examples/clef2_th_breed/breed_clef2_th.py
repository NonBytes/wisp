#!/usr/bin/env python3
"""Staged GA + MERGEvolve ES Breeder for Thai-Enhanced Cloudflare/clef-2.

Parents:
  - Anchor:   Qwen/Qwen4-35B-A3B (7 changed shards only)
  - Parent A: Cloudflare/clef-2 (BF16 backbone + joint_head.safetensors)
  - Parent B: centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp (reconstructed lossless BF16:
              7 changed shards of iapp/OpenThai2.2-Qwen4-35b-a3b + Wisp v7 AlphaEdit on L36..39 shexp)

Pipeline:
  Stage 0:  1D Alpha Sweep & Sensitivity Map (~20s)          -> Push to HF
  Stage 1A: Block-wise GA (P=40, 8 gens, Canary early-exit)  -> Push to HF
  Stage 1B: MERGEvolve Low-Rank Antithetic ES (P=40, 10 gens)-> Push to HF
  Stage 2:  Cached Hidden-State joint_head ES (P=48, 100 gen)-> Push to HF
  Stage 3:  Sealed Final Exam + Dual-Mode Check + Full Shards-> Push to HF
"""
from __future__ import annotations

import copy
import gc
import importlib.util
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file, save_file

from benchmarks import (
    DUAL_MODE_TH_PROMPTS,
    SEALED_TEST_TEXT,
    TRAIN_TEXT,
    VAL_TEXT,
    build_visual_splits,
)

# Exact 7 shards that differ between iapp/OpenThai2.2-Qwen4-35b-a3b and Qwen/Qwen4-35B-A3B
CHANGED_SHARDS = [
    "model-00019-of-00033.safetensors",
    "model-00020-of-00033.safetensors",
    "model-00027-of-00033.safetensors",
    "model-00028-of-00033.safetensors",
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
]

GENE_NAMES = [
    "shexp_early",   # 0: L0..13 shared_expert
    "shexp_mid",     # 1: L14..27 shared_expert
    "shexp_late",    # 2: L28..39 shared_expert
    "attn_early",    # 3: L0..13 attn / linear_attn / norm / hyper_connection
    "attn_mid",      # 4: L14..27 attn / linear_attn / norm / hyper_connection
    "attn_late",     # 5: L28..39 attn / linear_attn / norm / hyper_connection
    "moe_early",     # 6: L0..13 MoE experts / gate
    "moe_mid",       # 7: L14..27 MoE experts / gate
    "moe_late",      # 8: L28..39 MoE experts / gate
    "lm_head",       # 9: lm_head.weight / embed_tokens
    "v7_shexp",      # 10: Wisp v7 Rank-1 AlphaEdit on L36..39 shared_expert.down_proj
]


# =============================================================================
# 1. Pure-Python Minimal GGUF F32/F16 Tensor Reader (for shexp_optB_v7_act.gguf)
# =============================================================================

def read_gguf_tensors_f32(path: str | Path) -> dict[str, np.ndarray]:
    """Reads all F32/F16 tensors from a GGUF file (such as shexp_optB_v7_act.gguf)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not GGUF: {magic!r}"
        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vtype: int) -> None:
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in sizes:
                f.read(sizes[vtype])
            elif vtype == 8:
                read_str()
            elif vtype == 9:
                etype = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                for _ in range(cnt):
                    skip_val(etype)
            else:
                raise ValueError(f"Unknown GGUF vtype {vtype}")

        align = 32
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)

        infos = []
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            infos.append((name, dims, ttype, off))

        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align
        out: dict[str, np.ndarray] = {}
        for name, dims, ttype, off in infos:
            f.seek(data_start + off)
            # GGUF dims are reversed relative to row-major numpy (ne0 is innermost)
            shape = tuple(reversed(dims))
            n_el = int(np.prod(shape))
            if ttype == 0:  # F32
                arr = np.frombuffer(f.read(n_el * 4), dtype=np.float32).reshape(shape).copy()
            elif ttype == 1:  # F16
                arr = np.frombuffer(f.read(n_el * 2), dtype=np.float16).astype(np.float32).reshape(shape).copy()
            else:
                continue
            out[name] = arr
        return out


def solve_shexp_alphaedit_np(
    K_zp: np.ndarray, K_zr: np.ndarray, K_hn: np.ndarray, K_pr: np.ndarray,
    gamma: float, lam: float,
) -> np.ndarray:
    """Exact mirror of openthai22_wisp_calibration.wisp solve_shexp_alphaedit."""
    D = K_zp.shape[1]
    w_zp, w_zr, w_hn, w_pr = 1.5, 2.0, 3.5, 20.0
    y_zp, y_zr, y_hn = 0.20 * gamma, 0.30 * gamma, -1.10 * gamma
    A = (
        w_zp * (K_zp.T @ K_zp)
        + w_zr * (K_zr.T @ K_zr)
        + w_hn * (K_hn.T @ K_hn)
        + w_pr * (K_pr.T @ K_pr)
        + lam * np.eye(D, dtype=np.float64)
    )
    b = (
        (w_zp * y_zp) * K_zp.sum(axis=0)
        + (w_zr * y_zr) * K_zr.sum(axis=0)
        + (w_hn * y_hn) * K_hn.sum(axis=0)
    )
    return np.linalg.solve(A, b).astype(np.float32)  # (D,)


# =============================================================================
# 2. Hugging Face Instant Stage Uploader
# =============================================================================

class HFStageSync:
    def __init__(self, repo_id: str, out_dir: Path, enabled: bool = True) -> None:
        self.repo_id = repo_id
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = enabled
        self.api = HfApi() if enabled else None
        if enabled:
            self.api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            print(f"[HF] Ready repo: https://huggingface.co/{repo_id}", flush=True)

    def push_file(self, local_path: str | Path, path_in_repo: str, msg: str) -> None:
        if not self.enabled:
            return
        t0 = time.time()
        self.api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=self.repo_id,
            repo_type="model",
            commit_message=msg,
        )
        print(f"[HF] Uploaded {path_in_repo} ({time.time()-t0:.1f}s)", flush=True)

    def push_json(self, obj: Any, filename: str, msg: str) -> Path:
        p = self.out_dir / filename
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
        self.push_file(p, filename, msg)
        return p


# =============================================================================
# 3. Clef-2 Model Loading, Encoding & Batched Fast Evaluation
# =============================================================================

def load_clef2_module(clef_dir: Path):
    spec = importlib.util.spec_from_file_location("joint_schema_model", clef_dir / "joint_schema_model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["joint_schema_model"] = mod
    spec.loader.exec_module(mod)
    return mod


def encode_dataset(jsm, processor, records: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Any]]:
    encoded = []
    for rec in records:
        payload = {"id": rec["id"], "state": rec["state"], "questions": rec["questions"]}
        if "image_path" in rec:
            img = Image.open(rec["image_path"]).convert("RGB")
            payload["images"] = [img]
            enc = jsm.encode_record(processor.tokenizer, payload, processor=processor)
        else:
            enc = jsm.encode_record(processor.tokenizer, payload)
        encoded.append((rec, enc))
    return encoded


def make_batches(jsm, encoded: list[tuple[dict, Any]], pad_id: int, device: torch.device, batch_size: int = 16):
    batches = []
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i : i + batch_size]
        recs_meta = [c[0] for c in chunk]
        enc_recs = [c[1] for c in chunk]
        batch = jsm.collate_records(enc_recs, pad_id, device)
        batches.append((recs_meta, batch))
    return batches


def score_logits_list(
    recs_meta: list[dict[str, Any]],
    logits_per_rec: list[list[torch.Tensor]],
    enc_records: list[Any],
) -> list[dict[str, Any]]:
    rows = []
    for meta, rec_logits, enc in zip(recs_meta, logits_per_rec, enc_records):
        for q_logits, eq in zip(rec_logits, enc.questions):
            q_logits_f = q_logits.float()
            probs = F.softmax(q_logits_f, dim=-1)
            gt_opt = meta["gt"][eq.question_id]
            gt_idx = eq.option_ids.index(gt_opt)
            pred_idx = int(torch.argmax(q_logits_f).item())
            p_gt = float(probs[gt_idx].item())
            nll = float(-math.log(max(p_gt, 1e-7)))
            # Signed logit margin (for noul: logit(true) - logit(false))
            logit_true_minus_false = None
            if len(eq.option_ids) == 2 and eq.option_ids == ("true", "false"):
                logit_true_minus_false = float((q_logits_f[0] - q_logits_f[1]).item())
            rows.append({
                "id": meta["id"],
                "group": meta["group"],
                "pair_id": meta.get("pair_id"),
                "qid": eq.question_id,
                "gt": gt_opt,
                "pred": eq.option_ids[pred_idx],
                "correct": int(pred_idx == gt_idx),
                "p_gt": p_gt,
                "nll": nll,
                "logit_tf": logit_true_minus_false,
            })
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_grp: dict[str, list[dict]] = {}
    for r in rows:
        by_grp.setdefault(r["group"], []).append(r)

    def stats(lst: list[dict]) -> dict[str, float]:
        if not lst:
            return {"n": 0, "acc": 0.0, "nll": 0.0, "p_gt": 0.0}
        return {
            "n": len(lst),
            "acc": sum(x["correct"] for x in lst) / len(lst),
            "nll": sum(x["nll"] for x in lst) / len(lst),
            "p_gt": sum(x["p_gt"] for x in lst) / len(lst),
        }

    weak = [r for r in rows if r["group"] in ("clock", "units", "be_fy_law")]
    g_en = by_grp.get("guard_en", [])
    g_th = by_grp.get("guard_th", [])
    v_en = by_grp.get("visual_en", [])
    v_th = by_grp.get("visual_th", [])

    # Paired visual valid_invoice logit bias: mean(logit_TH - logit_EN)
    pair_en = {r["pair_id"]: r["logit_tf"] for r in v_en if r["qid"] == "valid_invoice" and r["logit_tf"] is not None}
    pair_th = {r["pair_id"]: r["logit_tf"] for r in v_th if r["qid"] == "valid_invoice" and r["logit_tf"] is not None}
    diffs = [pair_th[pid] - pair_en[pid] for pid in pair_en if pid in pair_th]
    vis_dlogit = float(np.mean(diffs)) if diffs else 0.0

    return {
        "weak": stats(weak),
        "clock": stats(by_grp.get("clock", [])),
        "units": stats(by_grp.get("units", [])),
        "be_fy_law": stats(by_grp.get("be_fy_law", [])),
        "guard_en": stats(g_en),
        "guard_th": stats(g_th),
        "visual_en": stats(v_en),
        "visual_th": stats(v_th),
        "visual_all": stats(v_en + v_th),
        "vis_delta_logit_th_en": vis_dlogit,
        "all": stats(rows),
    }


def compute_fitness(
    summary: dict[str, Any],
    base_summary: dict[str, Any],
    include_visual: bool = False,
) -> float:
    nll_weak = summary["weak"]["nll"]
    pen_en = max(0.0, summary["guard_en"]["nll"] - base_summary["guard_en"]["nll"] - 0.015)
    pen_th = max(0.0, summary["guard_th"]["nll"] - base_summary["guard_th"]["nll"] - 0.015)
    fit = -nll_weak - 2.5 * pen_en - 2.5 * pen_th
    if include_visual and summary["visual_all"]["n"] > 0:
        pen_vis = max(0.0, summary["visual_all"]["nll"] - base_summary["visual_all"]["nll"] - 0.015)
        fit -= 1.5 * pen_vis
        fit -= 0.35 * abs(summary["vis_delta_logit_th_en"])
    return float(fit)


@torch.inference_mode()
def eval_batches_full(model, batches: list[tuple[list[dict], dict]]) -> dict[str, Any]:
    rows = []
    for recs_meta, batch in batches:
        logits_list = model(batch)
        rows.extend(score_logits_list(recs_meta, logits_list, batch["records"]))
    return summarize_rows(rows)


@torch.inference_mode()
def cache_backbone_hidden(model, batches: list[tuple[list[dict], dict]]) -> list[dict[str, Any]]:
    """Run backbone ONCE and cache last_hidden_state in GPU VRAM for ultra-fast Stage 2 head ES."""
    cached = []
    backbone = model.language_model.model
    out_dtype = model.language_model.get_output_embeddings().weight.dtype
    for recs_meta, batch in batches:
        media = batch.get("media") or {}
        encoder = backbone if media else backbone.language_model
        with torch.autocast("cuda", dtype=out_dtype, enabled=True):
            outputs = encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
                return_dict=True,
                **media,
            )
            hs = outputs.last_hidden_state.detach().to(dtype=out_dtype)
        cached.append({
            "recs_meta": recs_meta,
            "hidden_states": hs,
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "records": batch["records"],
        })
    return cached


@torch.inference_mode()
def eval_cached_head(head, output_weights: torch.Tensor, cached_batches: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    with torch.autocast("cuda", dtype=output_weights.dtype, enabled=True):
        for cb in cached_batches:
            logits_list = head(
                cb["hidden_states"],
                cb["input_ids"],
                cb["attention_mask"],
                cb["records"],
                output_weights,
            )
            rows.extend(score_logits_list(cb["recs_meta"], logits_list, cb["records"]))
    return summarize_rows(rows)


# =============================================================================
# 4. In-Place Backbone Delta Engine (7 Changed Shards + Wisp v7 shexp)
# =============================================================================

def classify_tensor_gene(name: str) -> int | None:
    if any(skip in name for skip in (".visual.", "ple_embedding", ".mtp.")):
        return None
    if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        return 9  # lm_head / embed
    # Parse layer number
    layer = None
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer = int(parts[i + 1])
            break
    if layer is None:
        return 5  # final norm -> attn_late
    bucket = 0 if layer <= 13 else (1 if layer <= 27 else 2)
    if "shared_expert" in name:
        return bucket          # 0, 1, 2
    if "experts" in name or name.endswith(".mlp.gate.weight"):
        return 6 + bucket      # 6, 7, 8
    return 3 + bucket          # 3, 4, 5 (attn / linear_attn / norm / hyper_connection)


class InPlaceDeltaEngine:
    """Holds base Clef-2 tensors + OpenThai2.2-Qwen4 task vectors + Wisp v7 shexp deltas."""

    def __init__(
        self,
        model,
        ot_dir: Path,
        qw_dir: Path,
        act_gguf_path: Path,
        device: torch.device,
    ) -> None:
        self.model = model
        self.device = device
        self.params: dict[str, torch.nn.Parameter] = dict(model.language_model.named_parameters())

        # Determine if we have enough free VRAM to keep deltas directly on GPU (~30 ms switch!)
        free_b, tot_b = torch.cuda.mem_get_info(device)
        print(f"[DeltaEngine] Free VRAM before loading deltas: {free_b/1e9:.1f} GB / {tot_b/1e9:.1f} GB", flush=True)
        # 22.7 GB raw shards minus visual/zeros ~= 14 GB; need base+delta ~= 28 GB + 16 GB activation headroom
        self.store_device = device if free_b > 46e9 else torch.device("cpu")
        print(f"[DeltaEngine] Delta storage device: {self.store_device}", flush=True)

        self.entries: list[dict[str, Any]] = []
        self.v7_entries: list[dict[str, Any]] = []
        tot_delta_bytes = 0
        gene_counts = [0] * len(GENE_NAMES)
        ot_lm_head_for_vban = None

        for shard in CHANGED_SHARDS:
            ot_sd = load_file(ot_dir / shard, device="cpu")
            qw_sd = load_file(qw_dir / shard, device="cpu")
            for k, w_ot in ot_sd.items():
                if k == "lm_head.weight":
                    ot_lm_head_for_vban = w_ot.float()
                if k not in qw_sd or k not in self.params:
                    continue
                g = classify_tensor_gene(k)
                if g is None:
                    continue
                w_qw = qw_sd[k]
                if w_ot.shape != w_qw.shape:
                    continue
                # Fast check if bit-identical
                if torch.equal(w_ot, w_qw):
                    continue
                delta = (w_ot.float() - w_qw.float()).to(torch.bfloat16)
                if float(delta.abs().max().item()) == 0.0:
                    continue
                p_ref = self.params[k]
                w_base = p_ref.data.detach().to(device=self.store_device, dtype=torch.bfloat16).clone()
                d_store = delta.to(device=self.store_device, dtype=torch.bfloat16)
                self.entries.append({
                    "name": k,
                    "gene": g,
                    "param": p_ref,
                    "base": w_base,
                    "delta": d_store,
                    "shard": shard,
                })
                tot_delta_bytes += d_store.numel() * 2
                gene_counts[g] += 1
            del ot_sd, qw_sd
            gc.collect()

        # Reconstruct exact Wisp v7 Rank-1 Null-Space AlphaEdit deltas for L36..39 shared_expert.down_proj
        if act_gguf_path.exists() and ot_lm_head_for_vban is not None:
            print("[DeltaEngine] Reconstructing lossless BF16 Wisp v7 L36..39 shexp AlphaEdit...", flush=True)
            acts = read_gguf_tensors_f32(act_gguf_path)
            w_norms = torch.linalg.norm(ot_lm_head_for_vban, dim=1)
            big_m = w_norms > 3.0
            v_ban = ot_lm_head_for_vban[big_m].mean(dim=0)
            u_ban = (v_ban / torch.linalg.norm(v_ban)).numpy()  # (2048,)
            del ot_lm_head_for_vban
            gc.collect()

            v7_cfg = [(36, 0.20, 40.0), (37, 0.22, 40.0), (38, 0.35, 80.0), (39, 0.65, 450.0)]
            for lyr, gamma, lam in v7_cfg:
                dw = solve_shexp_alphaedit_np(
                    acts[f"K{lyr}_zp"], acts[f"K{lyr}_zr"], acts[f"K{lyr}_hn"], acts[f"K{lyr}_pr"],
                    gamma, lam,
                )
                # Outer product u_ban (2048,1) @ dw (1, intermediate) -> matches down_proj (2048, intermediate)
                d_mat = torch.from_numpy(np.outer(u_ban, dw)).to(device=self.store_device, dtype=torch.bfloat16)
                pname = f"model.language_model.layers.{lyr}.mlp.shared_expert.down_proj.weight"
                if pname in self.params and self.params[pname].shape == d_mat.shape:
                    self.v7_entries.append({
                        "name": pname,
                        "param": self.params[pname],
                        "delta": d_mat,
                    })
                    gene_counts[10] += 1
                else:
                    print(f"  [WARN] v7 shape mismatch for {pname}: {d_mat.shape} vs {self.params[pname].shape if pname in self.params else None}")

        print(f"[DeltaEngine] Loaded {len(self.entries)} non-zero task-vector tensors ({tot_delta_bytes/1e9:.2f} GB) + {len(self.v7_entries)} Wisp v7 shexp deltas", flush=True)
        for i, gn in enumerate(GENE_NAMES):
            print(f"  gene[{i:2d}] {gn:14s}: {gene_counts[i]:4d} tensors", flush=True)

    @torch.inference_mode()
    def apply_genes(self, genes: list[float] | np.ndarray) -> None:
        """In-place W <- W_clef + sum_g alpha_g * Delta_g + alpha_v7 * Delta_v7."""
        for e in self.entries:
            a = float(genes[e["gene"]])
            p = e["param"].data
            if self.store_device == self.device:
                p.copy_(e["base"])
                if abs(a) > 1e-6:
                    p.add_(e["delta"], alpha=a)
            else:
                p.copy_(e["base"], non_blocking=True)
                if abs(a) > 1e-6:
                    p.add_(e["delta"].to(self.device, non_blocking=True), alpha=a)

        a_v7 = float(genes[10])
        if abs(a_v7) > 1e-6:
            for ve in self.v7_entries:
                p = ve["param"].data
                if self.store_device == self.device:
                    p.add_(ve["delta"], alpha=a_v7)
                else:
                    p.add_(ve["delta"].to(self.device, non_blocking=True), alpha=a_v7)

    def get_touched_shards(self) -> list[str]:
        return sorted(set(e["shard"] for e in self.entries))


# =============================================================================
# 5. Stage 1B: MERGEvolve Low-Rank Antithetic ES on Late Shared Experts
# =============================================================================

@torch.inference_mode()
def run_stage1b_lowrank_es(
    model,
    train_batches,
    val_batches,
    base_train_sum: dict,
    base_val_sum: dict,
    start_val_fit: float,
    hf_sync: HFStageSync,
    pop_size: int = 40,
    n_gens: int = 10,
    rank: int = 16,
    sigma: float = 0.03,
    lr: float = 0.02,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Direct Low-Rank Tensor Perturbation ES (MERGEvolve style) on L28..39 shared_expert.
    sigma and lr are relative to each tensor's RMS std so perturbations stay cleanly on-manifold.
    """
    assert pop_size % 2 == 0
    n_pairs = pop_size // 2

    target_names = []
    for lyr in range(28, 40):
        for proj in ("down_proj", "up_proj", "gate_proj"):
            nm = f"model.language_model.layers.{lyr}.mlp.shared_expert.{proj}.weight"
            target_names.append(nm)

    pdict = dict(model.language_model.named_parameters())
    targets = [(nm, pdict[nm]) for nm in target_names if nm in pdict]
    t_stds = {nm: max(float(p.data.float().std().item()), 1e-4) for nm, p in targets}
    print(f"\n[Stage 1B] Low-Rank ES (r={rank}, P={pop_size}, gens={n_gens}, rel_sigma={sigma}, rel_lr={lr}) on {len(targets)} tensors", flush=True)

    # Snapshot Stage 1A starting weights for these 36 small tensors (~150 MB on GPU!)
    w_start = {nm: p.data.detach().clone() for nm, p in targets}
    w_curr = {nm: p.data.detach().clone() for nm, p in targets}
    w_best = {nm: p.data.detach().clone() for nm, p in targets}
    best_val_fit = start_val_fit
    best_val_sum = None
    best_gen = 0
    stall = 0
    history = []

    def apply_seeded_noise(seed: int, scale: float) -> None:
        g = torch.Generator(device=targets[0][1].device)
        g.manual_seed(seed)
        inv_sr = 1.0 / math.sqrt(rank)
        for nm, p in targets:
            m, n = p.shape
            A = torch.randn((m, rank), generator=g, device=p.device, dtype=torch.bfloat16)
            B = torch.randn((rank, n), generator=g, device=p.device, dtype=torch.bfloat16)
            p.data.copy_(w_curr[nm])
            p.data.addmm_(A, B, alpha=scale * t_stds[nm] * inv_sr)

    t_stage = time.time()
    for gen in range(1, n_gens + 1):
        t0 = time.time()
        seeds = [gen * 100000 + k * 7919 + 17 for k in range(n_pairs)]
        fits = []
        for k, seed in enumerate(seeds):
            apply_seeded_noise(seed, +sigma)
            s_pos = eval_batches_full(model, train_batches)
            f_pos = compute_fitness(s_pos, base_train_sum)

            apply_seeded_noise(seed, -sigma)
            s_neg = eval_batches_full(model, train_batches)
            f_neg = compute_fitness(s_neg, base_train_sum)
            fits.append((seed, f_pos, f_neg))

        # Centered rank-normalized utilities across all pop_size candidates (OpenAI ES)
        flat_f = np.array([x for _, fp, fn in fits for x in (fp, fn)], dtype=np.float64)
        order = np.argsort(flat_f)
        ranks = np.empty_like(flat_f)
        ranks[order] = np.linspace(-0.5, 0.5, len(flat_f))

        # Accumulate ES gradient step in-place on w_curr
        inv_sr = 1.0 / math.sqrt(rank)
        for k, (seed, fp, fn) in enumerate(fits):
            diff_u = float(ranks[2 * k] - ranks[2 * k + 1])
            if abs(diff_u) < 1e-8:
                continue
            g = torch.Generator(device=targets[0][1].device)
            g.manual_seed(seed)
            base_s = (lr / n_pairs) * diff_u * inv_sr
            for nm, p in targets:
                m, n = p.shape
                A = torch.randn((m, rank), generator=g, device=p.device, dtype=torch.bfloat16)
                B = torch.randn((rank, n), generator=g, device=p.device, dtype=torch.bfloat16)
                w_curr[nm].addmm_(A, B, alpha=base_s * t_stds[nm])

        # Evaluate updated w_curr on Train and Val
        for nm, p in targets:
            p.data.copy_(w_curr[nm])
        tr_sum = eval_batches_full(model, train_batches)
        va_sum = eval_batches_full(model, val_batches)
        tr_fit = compute_fitness(tr_sum, base_train_sum)
        va_fit = compute_fitness(va_sum, base_val_sum)

        improved = va_fit > best_val_fit + 1e-4
        if improved:
            best_val_fit = va_fit
            best_val_sum = va_sum
            best_gen = gen
            w_best = {nm: w_curr[nm].clone() for nm in w_curr}
            stall = 0
        else:
            stall += 1

        rec = {
            "gen": gen,
            "sec": round(time.time() - t0, 1),
            "train_fit": round(tr_fit, 4),
            "val_fit": round(va_fit, 4),
            "train_weak_acc": round(tr_sum["weak"]["acc"], 4),
            "val_weak_acc": round(va_sum["weak"]["acc"], 4),
            "val_weak_nll": round(va_sum["weak"]["nll"], 4),
            "val_guard_en_acc": round(va_sum["guard_en"]["acc"], 4),
            "val_guard_th_acc": round(va_sum["guard_th"]["acc"], 4),
            "best_val_fit": round(best_val_fit, 4),
            "improved": improved,
        }
        history.append(rec)
        print(
            f"  [1B Gen {gen:2d}/{n_gens}] {rec['sec']:4.1f}s | tr_fit={tr_fit:+.4f} (acc={tr_sum['weak']['acc']:.1%}) | "
            f"val_fit={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
            f"en={va_sum['guard_en']['acc']:.1%}, th={va_sum['guard_th']['acc']:.1%}) {'*BEST*' if improved else ''}",
            flush=True,
        )
        if gen >= 4 and stall >= 3:
            print(f"  [Stage 1B] Early stop at gen {gen} (Val stalled {stall} gens; best gen={best_gen})", flush=True)
            break

    # Restore strictly best Val weights
    for nm, p in targets:
        p.data.copy_(w_best[nm])

    delta_1b = {nm: (w_best[nm] - w_start[nm]).cpu() for nm in w_best}
    delta_norm = float(math.sqrt(sum(float(v.float().pow(2).sum().item()) for v in delta_1b.values())))
    report = {
        "best_gen": best_gen,
        "start_val_fit": start_val_fit,
        "best_val_fit": best_val_fit,
        "improved_over_1a": best_gen > 0,
        "delta_frobenius_norm": delta_norm,
        "elapsed_sec": round(time.time() - t_stage, 1),
        "best_val_summary": best_val_sum,
        "history": history,
    }
    if best_gen > 0:
        dpath = hf_sync.out_dir / "stage1b_lowrank_delta.safetensors"
        save_file(delta_1b, str(dpath))
        hf_sync.push_file(dpath, "stage1b_lowrank_delta.safetensors", f"Stage 1B Low-Rank ES delta (best gen {best_gen})")
    hf_sync.push_json(report, "stage1b_results.json", f"Stage 1B Low-Rank ES results (best_val_fit={best_val_fit:.4f})")
    return delta_1b, report


# =============================================================================
# 6. Stage 2: Cached Hidden-State joint_head ES (P=48, Low-Rank + Full Polish)
# =============================================================================

@torch.inference_mode()
def run_stage2_head_es(
    model,
    cached_train: list[dict],
    cached_val: list[dict],
    base_train_sum: dict,
    base_val_sum: dict,
    hf_sync: HFStageSync,
    pop_size: int = 48,
    gens_lowrank: int = 40,
    gens_full: int = 60,
    rank: int = 16,
) -> dict[str, Any]:
    """Ultra-fast Cached Hidden-State ES on JointSchemaHead (209 MiB)."""
    head = model.head
    out_w = model.language_model.get_output_embeddings().weight
    n_pairs = pop_size // 2

    # Baseline head evaluation on cached features
    s2_tr_0 = eval_cached_head(head, out_w, cached_train)
    s2_va_0 = eval_cached_head(head, out_w, cached_val)
    fit_va_0 = compute_fitness(s2_va_0, base_val_sum, include_visual=True)
    print(
        f"\n[Stage 2] Cached head start | val_fit={fit_va_0:+.4f} | weak={s2_va_0['weak']['acc']:.1%} "
        f"(nll={s2_va_0['weak']['nll']:.3f}) | vis_acc={s2_va_0['visual_all']['acc']:.1%} "
        f"| vis_dlogit={s2_va_0['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    best_val_fit = fit_va_0
    best_val_sum = s2_va_0
    best_step_label = "start"
    history = []
    t_stage = time.time()

    # --- Phase 2A: Low-Rank ES on the 6 input projections + residual_scorer ---
    proj_targets = []
    for nm, p in head.named_parameters():
        if p.ndim == 2 and any(k in nm for k in (
            "question_projection", "option_question_projection",
            "option_context_projection", "option_lexical_projection",
            "memory_projection", "global_projection", "residual_scorer",
        )):
            proj_targets.append((nm, p))
    print(f"[Stage 2A] Low-Rank ES (r={rank}, P={pop_size}, gens={gens_lowrank}) on {len(proj_targets)} head projections", flush=True)

    w_curr = {nm: p.data.detach().clone() for nm, p in proj_targets}
    p_stds = {nm: max(float(p.data.float().std().item()), 1e-4) for nm, p in proj_targets}
    sigma_2a = 0.08   # relative to each projection's std
    lr_2a = 0.06

    for gen in range(1, gens_lowrank + 1):
        t0 = time.time()
        seeds = [2000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
        fits = []
        for seed in seeds:
            for sign in (+1.0, -1.0):
                g = torch.Generator(device=out_w.device)
                g.manual_seed(seed)
                for nm, p in proj_targets:
                    m, n = p.shape
                    r_eff = min(rank, m, n)
                    s = sign * sigma_2a * p_stds[nm] / math.sqrt(r_eff)
                    A = torch.randn((m, r_eff), generator=g, device=p.device, dtype=p.dtype)
                    B = torch.randn((r_eff, n), generator=g, device=p.device, dtype=p.dtype)
                    p.data.copy_(w_curr[nm])
                    p.data.addmm_(A, B, alpha=s)
                sm = eval_cached_head(head, out_w, cached_train)
                fval = compute_fitness(sm, base_train_sum, include_visual=True)
                if sign > 0:
                    f_pos = fval
                else:
                    f_neg = fval
            fits.append((seed, f_pos, f_neg))

        flat_f = np.array([x for _, fp, fn in fits for x in (fp, fn)], dtype=np.float64)
        order = np.argsort(flat_f)
        ranks = np.empty_like(flat_f)
        ranks[order] = np.linspace(-0.5, 0.5, len(flat_f))

        for k, (seed, _, _) in enumerate(fits):
            diff_u = float(ranks[2 * k] - ranks[2 * k + 1])
            if abs(diff_u) < 1e-8:
                continue
            g = torch.Generator(device=out_w.device)
            g.manual_seed(seed)
            for nm, p in proj_targets:
                m, n = p.shape
                r_eff = min(rank, m, n)
                s = (lr_2a / n_pairs) * diff_u * p_stds[nm] / math.sqrt(r_eff)
                A = torch.randn((m, r_eff), generator=g, device=p.device, dtype=p.dtype)
                B = torch.randn((r_eff, n), generator=g, device=p.device, dtype=p.dtype)
                w_curr[nm].addmm_(A, B, alpha=s)

        for nm, p in proj_targets:
            p.data.copy_(w_curr[nm])

        if gen % 2 == 0 or gen == 1 or gen == gens_lowrank:
            tr_sum = eval_cached_head(head, out_w, cached_train)
            va_sum = eval_cached_head(head, out_w, cached_val)
            tr_fit = compute_fitness(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit = va_fit
                best_val_sum = va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"2A_gen{gen}"
            rec = {
                "phase": "2A", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4),
                "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4),
                "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4),
                "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            if gen % 5 == 0 or gen == 1 or imp:
                print(
                    f"  [2A Gen {gen:2d}/{gens_lowrank}] {rec['sec']:4.2f}s | tr={tr_fit:+.4f} | val={va_fit:+.4f} "
                    f"(weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                    f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) "
                    f"{'*BEST*' if imp else ''}",
                    flush=True,
                )

    # Restore best from Phase 2A before Phase 2B Full-Matrix Polish
    head.load_state_dict(best_state, strict=True)

    # --- Phase 2B: Full-Matrix Antithetic ES Polish across all 2D/1D head weights ---
    all_targets = [(nm, p) for nm, p in head.named_parameters() if p.numel() > 1]
    w_curr_b = {nm: p.data.detach().clone() for nm, p in all_targets}
    sigma_2b = 0.0025
    lr_2b = 0.0018
    print(f"[Stage 2B] Full-Matrix ES Polish (P={pop_size}, gens={gens_full}, sigma={sigma_2b}) on {len(all_targets)} tensors", flush=True)

    for gen in range(1, gens_full + 1):
        t0 = time.time()
        seeds = [3000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
        fits = []
        for seed in seeds:
            for sign in (+1.0, -1.0):
                g = torch.Generator(device=out_w.device)
                g.manual_seed(seed)
                for nm, p in all_targets:
                    eps = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
                    p.data.copy_(w_curr_b[nm])
                    p.data.add_(eps, alpha=sign * sigma_2b)
                sm = eval_cached_head(head, out_w, cached_train)
                fval = compute_fitness(sm, base_train_sum, include_visual=True)
                if sign > 0:
                    f_pos = fval
                else:
                    f_neg = fval
            fits.append((seed, f_pos, f_neg))

        flat_f = np.array([x for _, fp, fn in fits for x in (fp, fn)], dtype=np.float64)
        order = np.argsort(flat_f)
        ranks = np.empty_like(flat_f)
        ranks[order] = np.linspace(-0.5, 0.5, len(flat_f))

        for k, (seed, _, _) in enumerate(fits):
            diff_u = float(ranks[2 * k] - ranks[2 * k + 1])
            if abs(diff_u) < 1e-8:
                continue
            g = torch.Generator(device=out_w.device)
            g.manual_seed(seed)
            s = (lr_2b / n_pairs) * diff_u
            for nm, p in all_targets:
                eps = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
                w_curr_b[nm].add_(eps, alpha=s)

        for nm, p in all_targets:
            p.data.copy_(w_curr_b[nm])

        if gen % 3 == 0 or gen == 1 or gen == gens_full:
            tr_sum = eval_cached_head(head, out_w, cached_train)
            va_sum = eval_cached_head(head, out_w, cached_val)
            tr_fit = compute_fitness(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit = va_fit
                best_val_sum = va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"2B_gen{gen}"
            rec = {
                "phase": "2B", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4),
                "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4),
                "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4),
                "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            if gen % 12 == 0 or gen == 1 or imp:
                print(
                    f"  [2B Gen {gen:2d}/{gens_full}] {rec['sec']:4.2f}s | tr={tr_fit:+.4f} | val={va_fit:+.4f} "
                    f"(weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                    f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) "
                    f"{'*BEST*' if imp else ''}",
                    flush=True,
                )

    head.load_state_dict(best_state, strict=True)
    head_path = hf_sync.out_dir / "joint_head.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in best_state.items()}, str(head_path))
    hf_sync.push_file(head_path, "joint_head.safetensors", f"Stage 2 ES joint_head ({best_step_label}, val_fit={best_val_fit:.4f})")

    report = {
        "best_step": best_step_label,
        "start_val_fit": fit_va_0,
        "best_val_fit": best_val_fit,
        "elapsed_sec": round(time.time() - t_stage, 1),
        "start_val_summary": s2_va_0,
        "best_val_summary": best_val_sum,
        "history": history,
    }
    hf_sync.push_json(report, "stage2_results.json", f"Stage 2 head ES results (best_val_fit={best_val_fit:.4f})")
    return report


# =============================================================================
# 7. Dual-Mode Thai Generation Leak Checker
# =============================================================================

@torch.inference_mode()
def check_dual_mode_generation(model, processor, label: str) -> list[dict[str, Any]]:
    lm = model.language_model
    tok = processor.tokenizer
    results = []
    for prompt in DUAL_MODE_TH_PROMPTS:
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(text, return_tensors="pt").to(lm.device)
        out_ids = lm.generate(**inp, max_new_tokens=160, do_sample=False)
        gen = tok.decode(out_ids[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
        # Check stray CJK / Cyrillic outside explicit entity prompt
        has_cyrillic = any("\u0400" <= c <= "\u04FF" for c in gen)
        has_han = any("\u4E00" <= c <= "\u9FFF" for c in gen)
        results.append({
            "prompt": prompt,
            "output": gen,
            "has_cyrillic": has_cyrillic,
            "has_han": has_han,
        })
    print(f"[Dual-Mode {label}] cyrillic_leaks={sum(r['has_cyrillic'] for r in results)}/{len(results)}, "
          f"han_present={sum(r['has_han'] for r in results)}/{len(results)}", flush=True)
    return results


# =============================================================================
# 8. Main End-to-End Orchestrator
# =============================================================================

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="centillex/Clef-2-TH-Bred")
    ap.add_argument("--receipts-dir", default="/workspace/clef2_th_breed/receipts")
    ap.add_argument("--work-dir", default="/workspace/breed_out")
    ap.add_argument("--ga-pop", type=int, default=40)
    ap.add_argument("--ga-gens", type=int, default=8)
    ap.add_argument("--es1b-pop", type=int, default=40)
    ap.add_argument("--es1b-gens", type=int, default=10)
    ap.add_argument("--es2-pop", type=int, default=48)
    ap.add_argument("--es2-lowrank-gens", type=int, default=40)
    ap.add_argument("--es2-full-gens", type=int, default=60)
    ap.add_argument("--no-hf", action="store_true")
    ap.add_argument("--push-modified-shards", action="store_true", default=True)
    ap.add_argument("--resume-from-hf", action="store_true", help="Load baseline + stage1a best genes from HF and jump straight to Stage 1B/2/3")
    ap.add_argument("--skip-1b", action="store_true", help="Skip Stage 1B and jump straight to Stage 2 Cached joint_head ES")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.work_dir)
    hf_sync = HFStageSync(args.repo_id, out_dir, enabled=not args.no_hf)

    # Upload scripts immediately for full reproducibility
    for script_name in ("benchmarks.py", "breed_clef2_th.py"):
        sp = Path(__file__).parent / script_name
        if sp.exists():
            hf_sync.push_file(sp, f"code/{script_name}", f"Upload {script_name}")

    # 1. Download models (ONLY 7 changed shards for OpenThai2.2 & Qwen4!)
    print("\n=== Step 1: Downloading Cloudflare/clef-2 + 7 changed shards of OpenThai2.2 & Qwen4 ===", flush=True)
    t0 = time.time()
    clef_dir = Path(snapshot_download("Cloudflare/clef-2"))
    ot_dir = Path(snapshot_download("iapp/OpenThai2.2-Qwen4-35b-a3b", allow_patterns=CHANGED_SHARDS + ["*.json"]))
    qw_dir = Path(snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=CHANGED_SHARDS + ["*.json"]))
    act_gguf = Path(hf_hub_download("centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp", "shexp_optB_v7_act.gguf"))
    print(f"[Download] Done in {time.time()-t0:.1f}s", flush=True)

    # 2. Load Cloudflare/clef-2 on GPU (offload PLE n-gram table to CPU -> 71 GB VRAM)
    print("\n=== Step 2: Loading Cloudflare/clef-2 (BF16, offload_ngram_to_cpu=True) ===", flush=True)
    jsm = load_clef2_module(clef_dir)
    device = torch.device("cuda:0")
    model, processor = jsm.load_release_model(clef_dir, device=device, dtype=torch.bfloat16, offload_ngram_to_cpu=True)
    pad_id = processor.tokenizer.pad_token_id

    # 3. Pre-encode all disjoint splits
    tr_vis, va_vis, ts_vis = build_visual_splits(args.receipts_dir)
    enc_tr_txt = encode_dataset(jsm, processor, TRAIN_TEXT)
    enc_canary = [x for x in enc_tr_txt if x[0]["canary"]]
    enc_va_txt = encode_dataset(jsm, processor, VAL_TEXT)
    enc_ts_txt = encode_dataset(jsm, processor, SEALED_TEST_TEXT)
    enc_tr_vis = encode_dataset(jsm, processor, tr_vis)
    enc_va_vis = encode_dataset(jsm, processor, va_vis)
    enc_ts_vis = encode_dataset(jsm, processor, ts_vis)

    b_canary = make_batches(jsm, enc_canary, pad_id, device, batch_size=16)
    b_tr_txt = make_batches(jsm, enc_tr_txt, pad_id, device, batch_size=16)
    b_va_txt = make_batches(jsm, enc_va_txt, pad_id, device, batch_size=16)
    b_ts_txt = make_batches(jsm, enc_ts_txt, pad_id, device, batch_size=16)
    b_tr_vis = make_batches(jsm, enc_tr_vis, pad_id, device, batch_size=2)
    b_va_vis = make_batches(jsm, enc_va_vis, pad_id, device, batch_size=2)
    b_ts_vis = make_batches(jsm, enc_ts_vis, pad_id, device, batch_size=2)

    # 4. Evaluate Baseline (or load cached baseline from HF when --resume-from-hf)
    if args.resume_from_hf:
        print("\n=== Step 3: Loading Baseline & Stage 1A Winner from HF (--resume-from-hf) ===", flush=True)
        base_json = json.loads(Path(hf_hub_download(args.repo_id, "baseline_clef2.json")).read_text())
        s1a_report = json.loads(Path(hf_hub_download(args.repo_id, "stage1a_results.json")).read_text())
        base_tr_all = base_json["train"]
        base_va_all = base_json["val"]
        base_ts_all = base_json["sealed_test"]
        base_dual = base_json["dual_mode"]
        base_tr_txt = base_tr_all
        base_va_txt = base_va_all
        best_1a_genes = np.array(s1a_report["best_genes_vec"], dtype=np.float64)
        best_1a_val_fit = float(s1a_report["best_val_fit"])
        print(f"  [Resumed] Stage 1A best_val_fit={best_1a_val_fit:+.4f}, genes={s1a_report['best_genes']}", flush=True)
        print("\n=== Step 4: Applying Stage 1A Winning Delta In-Place ===", flush=True)
        delta_engine = InPlaceDeltaEngine(model, ot_dir, qw_dir, act_gguf, device)
        delta_engine.apply_genes(best_1a_genes)
        touched_shards = delta_engine.get_touched_shards()
        del delta_engine
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("\n=== Step 3: Baseline Cloudflare/clef-2 Evaluation ===", flush=True)
        base_canary = eval_batches_full(model, b_canary)
        base_tr_txt = eval_batches_full(model, b_tr_txt)
        base_va_txt = eval_batches_full(model, b_va_txt)
        base_tr_all = eval_batches_full(model, b_tr_txt + b_tr_vis)
        base_va_all = eval_batches_full(model, b_va_txt + b_va_vis)
        base_ts_all = eval_batches_full(model, b_ts_txt + b_ts_vis)
        base_dual = check_dual_mode_generation(model, processor, "Baseline")

        print(f"  [Baseline Train] weak={base_tr_txt['weak']['acc']:.1%} (nll={base_tr_txt['weak']['nll']:.3f}) | "
              f"clk={base_tr_txt['clock']['acc']:.1%} uni={base_tr_txt['units']['acc']:.1%} law={base_tr_txt['be_fy_law']['acc']:.1%} | "
              f"en={base_tr_txt['guard_en']['acc']:.1%} th={base_tr_txt['guard_th']['acc']:.1%}", flush=True)
        print(f"  [Baseline Val]   weak={base_va_all['weak']['acc']:.1%} (nll={base_va_all['weak']['nll']:.3f}) | "
              f"vis={base_va_all['visual_all']['acc']:.1%} dlogit={base_va_all['vis_delta_logit_th_en']:+.3f}", flush=True)
        print(f"  [Baseline Test]  weak={base_ts_all['weak']['acc']:.1%} (nll={base_ts_all['weak']['nll']:.3f}) | "
              f"vis={base_ts_all['visual_all']['acc']:.1%} dlogit={base_ts_all['vis_delta_logit_th_en']:+.3f}", flush=True)

        hf_sync.push_json({
            "train": base_tr_all, "val": base_va_all, "sealed_test": base_ts_all, "dual_mode": base_dual
        }, "baseline_clef2.json", "Baseline Cloudflare/clef-2 evaluation")

        # 5. Build In-Place Delta Engine (7 shards + Wisp v7 shexp)
        print("\n=== Step 4: Building In-Place Lossless BF16 Delta Engine ===", flush=True)
        delta_engine = InPlaceDeltaEngine(model, ot_dir, qw_dir, act_gguf, device)

        # =====================================================================
        # STAGE 0: 1D Alpha Sweep & Layer-Group Sensitivity Map
        # =====================================================================
        print("\n=== STAGE 0: 1D Alpha Sweep & Sensitivity Map ===", flush=True)
        t_s0 = time.time()
        s0_configs: list[tuple[str, list[float]]] = [
            ("base_zero", [0.0] * 11),
        ]
        for a in (0.15, 0.30, 0.50, 0.70, 1.00):
            s0_configs.append((f"all_{a:.2f}", [a] * 10 + [0.0]))
            s0_configs.append((f"all_{a:.2f}_v7", [a] * 10 + [1.0]))
        for a in (0.30, 0.60, 1.00):
            s0_configs.append((f"dense_{a:.2f}", [a, a, a, a, a, a, 0.0, 0.0, 0.0, 0.0, 0.0]))
            s0_configs.append((f"shexp_{a:.2f}", [a, a, a, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
            s0_configs.append((f"moe_{a:.2f}",   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, a, a, a, 0.0, 0.0]))
            s0_configs.append((f"attn_{a:.2f}",  [0.0, 0.0, 0.0, a, a, a, 0.0, 0.0, 0.0, 0.0, 0.0]))
        s0_configs.append(("lm_only_0.50", [0.0] * 9 + [0.50, 0.0]))
        s0_configs.append(("v7_only_1.00", [0.0] * 10 + [1.0]))

        s0_results = []
        for name, gvec in s0_configs:
            delta_engine.apply_genes(gvec)
            tr_s = eval_batches_full(model, b_tr_txt)
            va_s = eval_batches_full(model, b_va_txt)
            tr_f = compute_fitness(tr_s, base_tr_txt)
            va_f = compute_fitness(va_s, base_va_txt)
            row = {
                "name": name, "genes": gvec,
                "train_fit": round(tr_f, 4), "val_fit": round(va_f, 4),
                "train_weak_acc": round(tr_s["weak"]["acc"], 4), "train_weak_nll": round(tr_s["weak"]["nll"], 4),
                "val_weak_acc": round(va_s["weak"]["acc"], 4), "val_weak_nll": round(va_s["weak"]["nll"], 4),
                "val_clk": round(va_s["clock"]["acc"], 4), "val_uni": round(va_s["units"]["acc"], 4),
                "val_law": round(va_s["be_fy_law"]["acc"], 4),
                "val_en": round(va_s["guard_en"]["acc"], 4), "val_th": round(va_s["guard_th"]["acc"], 4),
            }
            s0_results.append(row)
            print(
                f"  [S0 {name:14s}] tr={tr_f:+.4f} (acc={tr_s['weak']['acc']:.1%}) | "
                f"val={va_f:+.4f} (weak={va_s['weak']['acc']:.1%}: clk={va_s['clock']['acc']:.0%} "
                f"uni={va_s['units']['acc']:.0%} law={va_s['be_fy_law']['acc']:.0%} | en={va_s['guard_en']['acc']:.0%} th={va_s['guard_th']['acc']:.0%})",
                flush=True,
            )

        s0_sorted = sorted(s0_results, key=lambda x: x["val_fit"], reverse=True)
        hf_sync.push_json({"elapsed_sec": round(time.time() - t_s0, 1), "results": s0_sorted}, "stage0_results.json", "Stage 0 1D alpha sweep")

        # =====================================================================
        # STAGE 1A: Block-wise Genetic Algorithm (P=40, 8 gens, Canary Early-Exit)
        # =====================================================================
        print(f"\n=== STAGE 1A: Block-wise GA (P={args.ga_pop}, gens={args.ga_gens}) ===", flush=True)
        t_1a = time.time()
        rng = np.random.default_rng(20261219)

        pop: list[np.ndarray] = [np.array(r["genes"], dtype=np.float64) for r in s0_sorted[:6]]
        best_s0 = np.array(s0_sorted[0]["genes"], dtype=np.float64)
        while len(pop) < args.ga_pop:
            if len(pop) < args.ga_pop // 2:
                parent = np.array(s0_sorted[len(pop) % 3]["genes"], dtype=np.float64)
                child = np.clip(parent + rng.normal(0.0, 0.22, size=11), -0.35, 1.35)
            else:
                child = rng.uniform(-0.15, 1.10, size=11)
            pop.append(child)

        best_1a_genes = best_s0.copy()
        best_1a_val_fit = s0_sorted[0]["val_fit"]
        best_1a_val_sum = None
        ga_history = []
        stall_1a = 0

        for gen in range(1, args.ga_gens + 1):
            t0 = time.time()
            canary_scores = []
            for idx, gvec in enumerate(pop):
                delta_engine.apply_genes(gvec)
                cs = eval_batches_full(model, b_canary)
                cf = compute_fitness(cs, base_canary)
                canary_scores.append((idx, cf))

            canary_sorted = sorted(canary_scores, key=lambda x: x[1], reverse=True)
            n_keep = max(20, int(len(pop) * 0.60))
            keep_idxs = {idx for idx, _ in canary_sorted[:n_keep]}

            train_scored = []
            for idx, cf in canary_scores:
                if idx in keep_idxs:
                    delta_engine.apply_genes(pop[idx])
                    ts = eval_batches_full(model, b_tr_txt)
                    tf = compute_fitness(ts, base_tr_txt)
                    train_scored.append((idx, tf, ts["weak"]["acc"], ts["weak"]["nll"]))
                else:
                    train_scored.append((idx, cf - 10.0, 0.0, 9.99))

            train_scored.sort(key=lambda x: x[1], reverse=True)

            val_elites = []
            improved = False
            for rank_i, (idx, tf, t_acc, t_nll) in enumerate(train_scored[:5]):
                delta_engine.apply_genes(pop[idx])
                vs = eval_batches_full(model, b_va_txt)
                vf = compute_fitness(vs, base_va_txt)
                val_elites.append((idx, vf, vs))
                if vf > best_1a_val_fit + 1e-4:
                    best_1a_val_fit = vf
                    best_1a_genes = pop[idx].copy()
                    best_1a_val_sum = vs
                    improved = True

            if improved:
                stall_1a = 0
            else:
                stall_1a += 1

            top_v = max(val_elites, key=lambda x: x[1])
            rec = {
                "gen": gen,
                "sec": round(time.time() - t0, 1),
                "best_train_fit": round(train_scored[0][1], 4),
                "best_train_acc": round(train_scored[0][2], 4),
                "top_val_fit": round(top_v[1], 4),
                "top_val_weak_acc": round(top_v[2]["weak"]["acc"], 4),
                "top_val_weak_nll": round(top_v[2]["weak"]["nll"], 4),
                "top_val_clk": round(top_v[2]["clock"]["acc"], 4),
                "top_val_uni": round(top_v[2]["units"]["acc"], 4),
                "top_val_law": round(top_v[2]["be_fy_law"]["acc"], 4),
                "top_val_en": round(top_v[2]["guard_en"]["acc"], 4),
                "top_val_th": round(top_v[2]["guard_th"]["acc"], 4),
                "best_val_fit_so_far": round(best_1a_val_fit, 4),
                "improved": improved,
            }
            ga_history.append(rec)
            print(
                f"  [1A Gen {gen:2d}/{args.ga_gens}] {rec['sec']:4.1f}s | tr={rec['best_train_fit']:+.4f} ({rec['best_train_acc']:.1%}) | "
                f"val={rec['top_val_fit']:+.4f} (weak={rec['top_val_weak_acc']:.1%}: clk={rec['top_val_clk']:.0%} "
                f"uni={rec['top_val_uni']:.0%} law={rec['top_val_law']:.0%} | en={rec['top_val_en']:.0%} th={rec['top_val_th']:.0%}) "
                f"{'*BEST*' if improved else ''}",
                flush=True,
            )

            if gen >= 4 and stall_1a >= 3:
                print(f"  [Stage 1A] Early stop at gen {gen} (Val stalled {stall_1a} gens)", flush=True)
                break

            elites = [pop[idx].copy() for idx, _, _, _ in train_scored[:6]]
            if not any(np.allclose(best_1a_genes, e) for e in elites):
                elites[-1] = best_1a_genes.copy()
            parents_pool = [pop[idx] for idx, _, _, _ in train_scored[:12]]
            mut_sigma = max(0.05, 0.20 * (0.82 ** gen))
            next_pop = list(elites)
            while len(next_pop) < args.ga_pop:
                p1, p2 = parents_pool[int(rng.integers(0, len(parents_pool)))], parents_pool[int(rng.integers(0, len(parents_pool)))]
                blend_w = rng.uniform(-0.15, 1.15, size=11)
                child = blend_w * p1 + (1.0 - blend_w) * p2
                mask = rng.random(11) < 0.45
                child = child + mask * rng.normal(0.0, mut_sigma, size=11)
                child = np.clip(child, -0.40, 1.50)
                next_pop.append(child)
            pop = next_pop

        delta_engine.apply_genes(best_1a_genes)
        if best_1a_val_sum is None:
            best_1a_val_sum = eval_batches_full(model, b_va_txt)
            best_1a_val_fit = compute_fitness(best_1a_val_sum, base_va_txt)

        s1a_report = {
            "best_genes": {gn: round(float(best_1a_genes[i]), 5) for i, gn in enumerate(GENE_NAMES)},
            "best_genes_vec": [round(float(x), 5) for x in best_1a_genes],
            "best_val_fit": best_1a_val_fit,
            "best_val_summary": best_1a_val_sum,
            "elapsed_sec": round(time.time() - t_1a, 1),
            "history": ga_history,
        }
        print("[Stage 1A Best Genes]", s1a_report["best_genes"], flush=True)
        hf_sync.push_json(s1a_report, "stage1a_results.json", f"Stage 1A GA results (val_fit={best_1a_val_fit:.4f})")

        touched_shards = delta_engine.get_touched_shards()
        del delta_engine
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 1B: MERGEvolve Low-Rank Antithetic ES on Late Shared Experts
    # =========================================================================
    if args.skip_1b:
        s1b_report = {"improved_over_1a": False, "skipped": True}
    else:
        delta_1b, s1b_report = run_stage1b_lowrank_es(
            model=model,
            train_batches=b_tr_txt,
            val_batches=b_va_txt,
            base_train_sum=base_tr_txt,
            base_val_sum=base_va_txt,
            start_val_fit=best_1a_val_fit,
            hf_sync=hf_sync,
            pop_size=args.es1b_pop,
            n_gens=args.es1b_gens,
            rank=16,
        )

    # =========================================================================
    # STAGE 2: Cached Hidden-State joint_head ES (P=48, 40 Low-Rank + 60 Full)
    # =========================================================================
    print("\n=== STAGE 2: Caching Backbone Hidden States for Ultra-Fast joint_head ES ===", flush=True)
    t_cache = time.time()
    cached_train = cache_backbone_hidden(model, b_tr_txt + b_tr_vis)
    cached_val = cache_backbone_hidden(model, b_va_txt + b_va_vis)
    print(f"[Stage 2] Cached {len(cached_train)} train batches + {len(cached_val)} val batches in {time.time()-t_cache:.1f}s", flush=True)

    s2_report = run_stage2_head_es(
        model=model,
        cached_train=cached_train,
        cached_val=cached_val,
        base_train_sum=base_tr_all,
        base_val_sum=base_va_all,
        hf_sync=hf_sync,
        pop_size=args.es2_pop,
        gens_lowrank=args.es2_lowrank_gens,
        gens_full=args.es2_full_gens,
        rank=16,
    )

    del cached_train, cached_val
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: Sealed Final Exam + Dual-Mode Check + Save & Upload Artifacts
    # =========================================================================
    print("\n=== STAGE 3: SEALED FINAL EXAM (UNSEEN TEST SET + RECEIPTS + DUAL-MODE) ===", flush=True)
    bred_ts_all = eval_batches_full(model, b_ts_txt + b_ts_vis)
    bred_dual = check_dual_mode_generation(model, processor, "Bred-Final")

    print("\n================= SEALED TEST COMPARISON (Baseline vs Bred) =================", flush=True)
    for k in ("weak", "clock", "units", "be_fy_law", "guard_en", "guard_th", "visual_all"):
        b = base_ts_all[k]
        n = bred_ts_all[k]
        print(
            f"  {k:12s} | Base: {b['acc']*100:5.1f}% (nll={b['nll']:.3f}) -> "
            f"Bred: {n['acc']*100:5.1f}% (nll={n['nll']:.3f}) | dAcc={(n['acc']-b['acc'])*100:+5.1f}%",
            flush=True,
        )
    print(
        f"  {'vis_dlogit':12s} | Base: {base_ts_all['vis_delta_logit_th_en']:+.3f} -> "
        f"Bred: {bred_ts_all['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    final_report = {
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "parents": {
            "anchor": "Qwen/Qwen4-35B-A3B",
            "parent_a": "Cloudflare/clef-2",
            "parent_b": "centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp (lossless BF16 reconstruction)",
        },
        "stage1a_best_genes": s1a_report["best_genes"],
        "stage1b_improved": s1b_report["improved_over_1a"],
        "stage2_best_step": s2_report["best_step"],
        "sealed_baseline": base_ts_all,
        "sealed_bred": bred_ts_all,
        "dual_mode_baseline": base_dual,
        "dual_mode_bred": bred_dual,
    }
    hf_sync.push_json(final_report, "stage3_sealed_report.json", "Stage 3 Final Sealed Test comparison report")

    # Write model card README.md and upload
    readme = f"""---
license: apache-2.0
base_model:
- Cloudflare/clef-2
- centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp
- iapp/OpenThai2.2-Qwen4-35b-a3b
- Qwen/Qwen4-35B-A3B
language:
- th
- en
tags:
- clef-2
- qwen4
- thai
- wisp
- mergevolve
- evolution-strategy
- genetic-algorithm
---

# Clef-2-TH-Bred (GA + MERGEvolve ES)

Thai-enhanced breed of [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) + [`centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp`](https://huggingface.co/centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp) (lossless BF16 reconstruction on the 7 changed shards + Wisp v7 L36–39 AlphaEdit) using a 3-stage Genetic Algorithm + MERGEvolve Antithetic Evolution Strategy (`P = 40–48`) with strict disjoint Train / Val / Sealed Test splits.

## Sealed Unseen Test Results

| Category (Sealed Test) | Baseline `Cloudflare/clef-2` | **Bred `Clef-2-TH`** | Delta |
|---|---:|---:|---:|
| **Thai Weak Overall (48)** | {base_ts_all['weak']['acc']*100:.1f}% (NLL {base_ts_all['weak']['nll']:.3f}) | **{bred_ts_all['weak']['acc']*100:.1f}%** (NLL {bred_ts_all['weak']['nll']:.3f}) | **{(bred_ts_all['weak']['acc']-base_ts_all['weak']['acc'])*100:+.1f}%** |
| Thai 6-Hour Clock (16) | {base_ts_all['clock']['acc']*100:.1f}% (NLL {base_ts_all['clock']['nll']:.3f}) | **{bred_ts_all['clock']['acc']*100:.1f}%** (NLL {bred_ts_all['clock']['nll']:.3f}) | **{(bred_ts_all['clock']['acc']-base_ts_all['clock']['acc'])*100:+.1f}%** |
| Thai Traditional Units (16) | {base_ts_all['units']['acc']*100:.1f}% (NLL {base_ts_all['units']['nll']:.3f}) | **{bred_ts_all['units']['acc']*100:.1f}%** (NLL {bred_ts_all['units']['nll']:.3f}) | **{(bred_ts_all['units']['acc']-base_ts_all['units']['acc'])*100:+.1f}%** |
| BE Age / Fiscal Year / §118 (16) | {base_ts_all['be_fy_law']['acc']*100:.1f}% (NLL {base_ts_all['be_fy_law']['nll']:.3f}) | **{bred_ts_all['be_fy_law']['acc']*100:.1f}%** (NLL {bred_ts_all['be_fy_law']['nll']:.3f}) | **{(bred_ts_all['be_fy_law']['acc']-base_ts_all['be_fy_law']['acc'])*100:+.1f}%** |
| English SystemOne Guard (8) | {base_ts_all['guard_en']['acc']*100:.1f}% (NLL {base_ts_all['guard_en']['nll']:.3f}) | **{bred_ts_all['guard_en']['acc']*100:.1f}%** (NLL {bred_ts_all['guard_en']['nll']:.3f}) | **{(bred_ts_all['guard_en']['acc']-base_ts_all['guard_en']['acc'])*100:+.1f}%** |
| Thai Strong Guard (8) | {base_ts_all['guard_th']['acc']*100:.1f}% (NLL {base_ts_all['guard_th']['nll']:.3f}) | **{bred_ts_all['guard_th']['acc']*100:.1f}%** (NLL {bred_ts_all['guard_th']['nll']:.3f}) | **{(bred_ts_all['guard_th']['acc']-base_ts_all['guard_th']['acc'])*100:+.1f}%** |
| Unseen Receipt Photos EN+TH (32) | {base_ts_all['visual_all']['acc']*100:.1f}% (NLL {base_ts_all['visual_all']['nll']:.3f}) | **{bred_ts_all['visual_all']['acc']*100:.1f}%** (NLL {bred_ts_all['visual_all']['nll']:.3f}) | **{(bred_ts_all['visual_all']['acc']-base_ts_all['visual_all']['acc'])*100:+.1f}%** |
| Visual EN–TH `Δlogit` Shift | `{base_ts_all['vis_delta_logit_th_en']:+.3f}` | **`{bred_ts_all['vis_delta_logit_th_en']:+.3f}`** | — |

## Artifacts Included
- `joint_head.safetensors` (209 MiB drop-in bred `JointSchemaHead`)
- `stage0_results.json`, `stage1a_results.json`, `stage1b_results.json`, `stage2_results.json`, `stage3_sealed_report.json`
- `stage1b_lowrank_delta.safetensors` (if Stage 1B improved over Stage 1A)
- Modified BF16 backbone shards (`{len(touched_shards)}` shards) when `--push-modified-shards` is enabled
"""
    readme_p = out_dir / "README.md"
    readme_p.write_text(readme)
    hf_sync.push_file(readme_p, "README.md", "Upload README with sealed benchmark results")

    # Save & upload ONLY the modified backbone shards so the model is 100% persisted on HF
    if args.push_modified_shards and not args.no_hf:
        print(f"\n=== Saving & Uploading {len(touched_shards)} Modified Backbone Shards to HF ===", flush=True)
        idx_map = json.loads((clef_dir / "model.safetensors.index.json").read_text())["weight_map"]
        lm_params = dict(model.language_model.named_parameters())
        lm_bufs = dict(model.language_model.named_buffers())
        for shard in touched_shards:
            t_sh = time.time()
            shard_keys = [k for k, fn in idx_map.items() if fn == shard]
            out_sd = {}
            for k in shard_keys:
                if k in lm_params:
                    out_sd[k] = lm_params[k].data.detach().cpu().contiguous()
                elif k in lm_bufs:
                    out_sd[k] = lm_bufs[k].detach().cpu().contiguous()
            # Fallback for any tensor not in named_parameters/buffers
            if len(out_sd) < len(shard_keys):
                orig_sd = load_file(clef_dir / shard, device="cpu")
                for k in shard_keys:
                    if k not in out_sd and k in orig_sd:
                        out_sd[k] = orig_sd[k]
            sp = out_dir / shard
            save_file(out_sd, str(sp))
            hf_sync.push_file(sp, f"modified_shards/{shard}", f"Upload bred backbone shard {shard}")
            sp.unlink(missing_ok=True)
            del out_sd
            gc.collect()
            print(f"  Done {shard} ({time.time()-t_sh:.1f}s)", flush=True)

    print(f"\nALL DONE in {(time.time()-t_all)/60:.1f} min! Repo: https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()

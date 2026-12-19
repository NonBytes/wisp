#!/usr/bin/env python3
"""Round 2: 3-Parent GA + Cached Hidden-State joint_head Adam-ES for Thai-Enhanced Cloudflare/clef-2.

Parents:
  - Anchor:   Qwen/Qwen4-35B-A3B (7 changed shards only)
  - Parent A: Cloudflare/clef-2 (BF16 backbone + joint_head.safetensors)
  - Parent B: centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp (lossless BF16 + Wisp v7 L36..39 AlphaEdit)
  - Parent C: Synthetic Thai-Rules Rank-16 LoRA on L24..39 (582 strictly disjoint synthetic records,
              0% overlap with VAL_TEXT and SEALED_TEST_TEXT!)

Stages (every stage uploads immediately to centillex/Clef-2-TH-Bred):
  Stage 2.0: Train Parent C LoRA (L24..39, ~2.5 min)        -> Push round2_parent_c_delta.safetensors
  Stage 2.1: 3-Parent GA (P=40, 8 gens, ~4 min)             -> Push round2_stage1_ga_results.json
  Stage 2.2: Cached joint_head Adam-ES (P=48, 240 gens)     -> Push joint_head.safetensors + json
  Stage 2.3: Sealed Final Exam (EXACT same test as Round 1) -> Push report + README + modified shards
"""
from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file

from benchmarks import (
    SEALED_TEST_TEXT,
    TRAIN_TEXT,
    VAL_TEXT,
    build_visual_splits,
)
from breed_clef2_th import (
    CHANGED_SHARDS,
    HFStageSync,
    InPlaceDeltaEngine,
    cache_backbone_hidden,
    check_dual_mode_generation,
    encode_dataset,
    eval_batches_full,
    eval_cached_head,
    load_clef2_module,
    make_batches,
    score_logits_list,
    summarize_rows,
)
from synthetic_thai_rules import build_parent_c_dataset


R2_GENE_NAMES = [
    # Parent B (OpenThai2.2-Wisp)
    "b_shexp_early",   # 0
    "b_shexp_mid",     # 1
    "b_shexp_late",    # 2
    "b_attn_early",    # 3
    "b_attn_mid",      # 4
    "b_attn_late",     # 5
    "b_lm_head",       # 6
    "b_v7_shexp",      # 7
    # Parent C (Synthetic Thai-Rules LoRA L24..39)
    "c_shexp_24_31",   # 8
    "c_shexp_32_39",   # 9
    "c_attn_24_31",    # 10
    "c_attn_32_39",    # 11
]


def compute_fitness_r2(
    summary: dict[str, Any],
    base_summary: dict[str, Any],
    include_visual: bool = False,
) -> float:
    """Smooth NLL + Accuracy bonus + hinged anti-forgetting guards + visual bias zeroing."""
    nll_weak = summary["weak"]["nll"]
    acc_weak = summary["weak"]["acc"]
    pen_en = max(0.0, summary["guard_en"]["nll"] - base_summary["guard_en"]["nll"] - 0.020)
    pen_th = max(0.0, summary["guard_th"]["nll"] - base_summary["guard_th"]["nll"] - 0.020)
    # Strong accuracy guard too so EN/TH accuracy never drops silently
    pen_en_acc = max(0.0, base_summary["guard_en"]["acc"] - summary["guard_en"]["acc"])
    pen_th_acc = max(0.0, base_summary["guard_th"]["acc"] - summary["guard_th"]["acc"])
    fit = -nll_weak + 0.45 * acc_weak - 3.0 * pen_en - 2.5 * pen_th - 2.0 * pen_en_acc - 1.0 * pen_th_acc
    if include_visual and summary["visual_all"]["n"] > 0:
        pen_vis = max(0.0, summary["visual_all"]["nll"] - base_summary["visual_all"]["nll"] - 0.020)
        pen_vis_acc = max(0.0, base_summary["visual_all"]["acc"] - summary["visual_all"]["acc"])
        fit -= 2.0 * pen_vis + 2.0 * pen_vis_acc
        fit -= 0.55 * abs(summary["vis_delta_logit_th_en"])
    return float(fit)


# =============================================================================
# 1. Lightweight Dependency-Free Rank-16 LoRA for Parent C (Layers 24..39)
# =============================================================================

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        with torch.autocast("cuda", enabled=False):
            delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def delta_bf16(self) -> torch.Tensor:
        return ((self.lora_B @ self.lora_A) * self.scale).to(torch.bfloat16)


def attach_lora_top_layers(
    model,
    start_layer: int = 24,
    end_layer: int = 39,
    r: int = 16,
    alpha: float = 32.0,
) -> list[tuple[str, nn.Module, str, LoRALinear]]:
    """Wrap shared_expert and attention Linear layers in layers[start_layer..end_layer]."""
    wrapped = []
    layers = model.language_model.model.language_model.layers
    for lyr_idx in range(start_layer, min(end_layer + 1, len(layers))):
        layer = layers[lyr_idx]
        for sub_name, mod in list(layer.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            # Target shared_expert & attention projections only (skip routed experts & gate)
            if not (
                "shared_expert." in sub_name
                or "self_attn." in sub_name
                or "linear_attn." in sub_name
            ):
                continue
            if "." in sub_name:
                parent_path, child_attr = sub_name.rsplit(".", 1)
                parent_mod = layer.get_submodule(parent_path)
            else:
                parent_mod, child_attr = layer, sub_name
            lora_mod = LoRALinear(mod, r=r, alpha=alpha)
            setattr(parent_mod, child_attr, lora_mod)
            full_param_name = f"model.language_model.layers.{lyr_idx}.{sub_name}.weight"
            wrapped.append((full_param_name, parent_mod, child_attr, lora_mod))
    return wrapped


def detach_lora_and_extract_deltas(
    wrapped: list[tuple[str, nn.Module, str, LoRALinear]],
    best_ab: dict[str, tuple[torch.Tensor, torch.Tensor]],
    scale: float,
) -> dict[str, torch.Tensor]:
    """Restore original nn.Linear modules cleanly and return BF16 task-vector deltas."""
    deltas: dict[str, torch.Tensor] = {}
    for full_name, parent_mod, child_attr, lora_mod in wrapped:
        A, B = best_ab[full_name]
        deltas[full_name] = ((B.float() @ A.float()) * scale).to(torch.bfloat16).cpu()
        setattr(parent_mod, child_attr, lora_mod.base)
    return deltas


def train_parent_c_lora(
    model,
    jsm,
    processor,
    val_batches,
    base_val_sum: dict,
    hf_sync: HFStageSync,
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 3.0e-4,
    r: int = 16,
    alpha: float = 32.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train Parent C Rank-16 LoRA on 582 synthetic Thai-rules + EN/TH guard records."""
    t0 = time.time()
    synth_records = build_parent_c_dataset(seed=20261219)
    print(f"\n=== STAGE 2.0: Training Parent C LoRA (r={r}, L24..39) on {len(synth_records)} synthetic records ===", flush=True)

    enc_synth = encode_dataset(jsm, processor, synth_records)
    pad_id = processor.tokenizer.pad_token_id

    wrapped = attach_lora_top_layers(model, start_layer=24, end_layer=39, r=r, alpha=alpha)
    lora_params = []
    for _, _, _, lm in wrapped:
        lora_params.extend([lm.lora_A, lm.lora_B])
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"[Parent C] Wrapped {len(wrapped)} linear layers ({n_trainable/1e6:.2f}M trainable params)", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(enc_synth) / (batch_size * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.08)

    best_val_fit = -1e9
    best_val_sum = None
    best_epoch = 0
    best_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        nm: (lm.lora_A.detach().cpu().clone(), lm.lora_B.detach().cpu().clone())
        for nm, _, _, lm in wrapped
    }
    history = []

    rng = random.Random(20261219)
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        rng.shuffle(enc_synth)
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        n_q = 0
        micro = 0

        with torch.enable_grad():
            for i in range(0, len(enc_synth), batch_size):
                chunk = enc_synth[i : i + batch_size]
                recs_meta = [c[0] for c in chunk]
                enc_recs = [c[1] for c in chunk]
                batch = jsm.collate_records(enc_recs, pad_id, device)
                logits_list = model(batch)

                losses = []
                for meta, rec_logits, enc in zip(recs_meta, logits_list, enc_recs):
                    for q_logits, eq in zip(rec_logits, enc.questions):
                        gt_idx = eq.option_ids.index(meta["gt"][eq.question_id])
                        losses.append(F.cross_entropy(q_logits.float().unsqueeze(0), torch.tensor([gt_idx], device=device)))
                loss = torch.stack(losses).mean() / grad_accum
                loss.backward()
                tot_loss += float(loss.item()) * grad_accum * len(losses)
                n_q += len(losses)
                micro += 1

                if micro % grad_accum == 0 or (i + batch_size) >= len(enc_synth):
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

        # Evaluate on UNSEEN Val (text + visual!)
        va_sum = eval_batches_full(model, val_batches)
        va_fit = compute_fitness_r2(va_sum, base_val_sum, include_visual=True)
        imp = va_fit > best_val_fit
        if imp:
            best_val_fit = va_fit
            best_val_sum = va_sum
            best_epoch = ep
            best_ab = {
                nm: (lm.lora_A.detach().cpu().clone(), lm.lora_B.detach().cpu().clone())
                for nm, _, _, lm in wrapped
            }

        rec = {
            "epoch": ep,
            "sec": round(time.time() - t_ep, 1),
            "train_loss": round(tot_loss / max(1, n_q), 4),
            "val_fit": round(va_fit, 4),
            "val_weak_acc": round(va_sum["weak"]["acc"], 4),
            "val_weak_nll": round(va_sum["weak"]["nll"], 4),
            "val_clk": round(va_sum["clock"]["acc"], 4),
            "val_uni": round(va_sum["units"]["acc"], 4),
            "val_law": round(va_sum["be_fy_law"]["acc"], 4),
            "val_en": round(va_sum["guard_en"]["acc"], 4),
            "val_th": round(va_sum["guard_th"]["acc"], 4),
            "val_vis": round(va_sum["visual_all"]["acc"], 4),
            "val_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
            "improved": imp,
        }
        history.append(rec)
        print(
            f"  [Parent C Ep {ep}/{epochs}] {rec['sec']:4.1f}s | tr_loss={rec['train_loss']:.4f} | "
            f"val_fit={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%} nll={va_sum['weak']['nll']:.3f}: "
            f"clk={va_sum['clock']['acc']:.0%} uni={va_sum['units']['acc']:.0%} law={va_sum['be_fy_law']['acc']:.0%} | "
            f"en={va_sum['guard_en']['acc']:.0%} th={va_sum['guard_th']['acc']:.0%} vis={va_sum['visual_all']['acc']:.0%} dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) "
            f"{'*BEST*' if imp else ''}",
            flush=True,
        )

    del opt, sched, lora_params
    deltas_c = detach_lora_and_extract_deltas(wrapped, best_ab, scale=alpha / float(r))
    gc.collect()
    torch.cuda.empty_cache()

    # Upload Parent C delta & metrics immediately to HF!
    c_path = hf_sync.out_dir / "round2_parent_c_delta.safetensors"
    save_file(deltas_c, str(c_path))
    hf_sync.push_file(c_path, "round2_parent_c_delta.safetensors", f"Round 2 Parent C LoRA delta (ep={best_epoch}, val_weak={best_val_sum['weak']['acc']:.1%})")

    report = {
        "best_epoch": best_epoch,
        "best_val_fit": best_val_fit,
        "best_val_summary": best_val_sum,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_tensors": len(deltas_c),
        "n_synth_records": len(synth_records),
        "history": history,
    }
    hf_sync.push_json(report, "round2_parent_c_metrics.json", f"Round 2 Parent C metrics (val_weak={best_val_sum['weak']['acc']:.1%})")
    return deltas_c, report


# =============================================================================
# 2. Three-Parent In-Place Delta Engine (Parent A + Parent B + Parent C)
# =============================================================================

def classify_parent_b_gene(name: str) -> int | None:
    if any(skip in name for skip in (".visual.", "ple_embedding", ".mtp.")):
        return None
    if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        return 6  # b_lm_head
    layer = None
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer = int(parts[i + 1])
            break
    if layer is None:
        return 5  # b_attn_late
    bucket = 0 if layer <= 13 else (1 if layer <= 27 else 2)
    if "shared_expert" in name:
        return bucket      # 0, 1, 2
    if "experts" in name or name.endswith(".mlp.gate.weight"):
        return None        # OpenThai2.2 has 0 MoE diffs anyway
    return 3 + bucket      # 3, 4, 5


def classify_parent_c_gene(name: str) -> int:
    layer = 32
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer = int(parts[i + 1])
            break
    is_shexp = "shared_expert" in name
    is_top = layer >= 32
    if is_shexp:
        return 9 if is_top else 8
    return 11 if is_top else 10


class ThreeParentDeltaEngine:
    """In-place GPU delta switcher combining Parent A (Clef-2), Parent B (OpenThai2.2-Wisp), Parent C (Thai-Rules)."""

    def __init__(
        self,
        model,
        ot_dir: Path,
        qw_dir: Path,
        act_gguf_path: Path,
        deltas_c: dict[str, torch.Tensor],
        clef_index_map: dict[str, str],
        device: torch.device,
    ) -> None:
        self.device = device
        self.params = dict(model.language_model.named_parameters())

        # Reuse Round 1's Parent B loader logic to extract Parent B + Wisp v7 deltas cleanly
        tmp_b = InPlaceDeltaEngine(model, ot_dir, qw_dir, act_gguf_path, device)
        self.store_device = tmp_b.store_device

        # Collect unified map of all touched tensor names -> base tensor + (b_gene, b_delta) + (v7_delta) + (c_gene, c_delta)
        records_by_name: dict[str, dict[str, Any]] = {}

        def ensure(name: str) -> dict[str, Any]:
            if name not in records_by_name:
                p_ref = self.params[name]
                records_by_name[name] = {
                    "name": name,
                    "param": p_ref,
                    "base": p_ref.data.detach().to(device=self.store_device, dtype=torch.bfloat16).clone(),
                    "b_gene": None,
                    "b_delta": None,
                    "v7_delta": None,
                    "c_gene": None,
                    "c_delta": None,
                    "shard": clef_index_map.get(name),
                }
            return records_by_name[name]

        for e in tmp_b.entries:
            bg = classify_parent_b_gene(e["name"])
            if bg is None:
                continue
            r = ensure(e["name"])
            r["b_gene"] = bg
            r["b_delta"] = e["delta"]
        for ve in tmp_b.v7_entries:
            r = ensure(ve["name"])
            r["v7_delta"] = ve["delta"]
        del tmp_b
        gc.collect()

        for k, dc in deltas_c.items():
            if k not in self.params:
                continue
            r = ensure(k)
            r["c_gene"] = classify_parent_c_gene(k)
            r["c_delta"] = dc.to(device=self.store_device, dtype=torch.bfloat16)

        self.entries = list(records_by_name.values())
        print(f"[3ParentEngine] Unified {len(self.entries)} touched tensors across Parent B + Wisp v7 + Parent C on {self.store_device}", flush=True)

    @torch.inference_mode()
    def apply_genes(self, genes: list[float] | np.ndarray) -> None:
        a_v7 = float(genes[7])
        for e in self.entries:
            p = e["param"].data
            if self.store_device == self.device:
                p.copy_(e["base"])
                if e["b_delta"] is not None:
                    ab = float(genes[e["b_gene"]])
                    if abs(ab) > 1e-6:
                        p.add_(e["b_delta"], alpha=ab)
                if e["v7_delta"] is not None and abs(a_v7) > 1e-6:
                    p.add_(e["v7_delta"], alpha=a_v7)
                if e["c_delta"] is not None:
                    ac = float(genes[e["c_gene"]])
                    if abs(ac) > 1e-6:
                        p.add_(e["c_delta"], alpha=ac)
            else:
                p.copy_(e["base"], non_blocking=True)
                if e["b_delta"] is not None:
                    ab = float(genes[e["b_gene"]])
                    if abs(ab) > 1e-6:
                        p.add_(e["b_delta"].to(self.device, non_blocking=True), alpha=ab)
                if e["v7_delta"] is not None and abs(a_v7) > 1e-6:
                    p.add_(e["v7_delta"].to(self.device, non_blocking=True), alpha=a_v7)
                if e["c_delta"] is not None:
                    ac = float(genes[e["c_gene"]])
                    if abs(ac) > 1e-6:
                        p.add_(e["c_delta"].to(self.device, non_blocking=True), alpha=ac)

    def get_touched_shards(self) -> list[str]:
        return sorted({e["shard"] for e in self.entries if e["shard"]})


# =============================================================================
# 3. Upgraded Stage 2: Cached Hidden-State joint_head Adam-ES (P=48, 240 gens)
# =============================================================================

@torch.inference_mode()
def run_stage2_adam_es(
    model,
    cached_train: list[dict],
    cached_val: list[dict],
    base_train_sum: dict,
    base_val_sum: dict,
    hf_sync: HFStageSync,
    pop_size: int = 48,
    gens_lowrank: int = 80,
    gens_full: int = 160,
    rank: int = 16,
) -> dict[str, Any]:
    """Cached Hidden-State Adam-ES on JointSchemaHead (209 MiB) with Cosine LR & Val Early-Stop."""
    head = model.head
    out_w = model.language_model.get_output_embeddings().weight
    n_pairs = pop_size // 2

    s2_va_0 = eval_cached_head(head, out_w, cached_val)
    fit_va_0 = compute_fitness_r2(s2_va_0, base_val_sum, include_visual=True)
    print(
        f"\n[Stage 2.2 Adam-ES] Start | val_fit={fit_va_0:+.4f} | weak={s2_va_0['weak']['acc']:.1%} "
        f"(nll={s2_va_0['weak']['nll']:.3f}) | en={s2_va_0['guard_en']['acc']:.0%} th={s2_va_0['guard_th']['acc']:.0%} "
        f"| vis={s2_va_0['visual_all']['acc']:.1%} dlogit={s2_va_0['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    best_val_fit = fit_va_0
    best_val_sum = s2_va_0
    best_step_label = "start"
    history = []
    t_stage = time.time()

    # --- Phase 2A: Low-Rank Adam-ES on 6 input projections + residual_scorer ---
    proj_targets = [
        (nm, p) for nm, p in head.named_parameters()
        if p.ndim == 2 and any(k in nm for k in (
            "question_projection", "option_question_projection",
            "option_context_projection", "option_lexical_projection",
            "memory_projection", "global_projection", "residual_scorer",
        ))
    ]
    w_curr = {nm: p.data.detach().float().clone() for nm, p in proj_targets}
    m_buf = {nm: torch.zeros_like(w_curr[nm]) for nm in w_curr}
    v_buf = {nm: torch.zeros_like(w_curr[nm]) for nm in w_curr}
    p_stds = {nm: max(float(w_curr[nm].std().item()), 1e-4) for nm in w_curr}
    beta1, beta2, eps_adam = 0.85, 0.98, 1e-8
    sigma_2a = 0.06
    lr_2a_max = 0.0020
    stall_2a = 0
    print(f"[Stage 2.2A] Low-Rank Adam-ES (r={rank}, P={pop_size}, gens={gens_lowrank}) on {len(proj_targets)} projections", flush=True)

    for gen in range(1, gens_lowrank + 1):
        t0 = time.time()
        seeds = [4000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
        fits = []
        for seed in seeds:
            for sign in (+1.0, -1.0):
                g = torch.Generator(device=out_w.device)
                g.manual_seed(seed)
                for nm, p in proj_targets:
                    m_dim, n_dim = p.shape
                    r_eff = min(rank, m_dim, n_dim)
                    s = sign * sigma_2a * p_stds[nm] / math.sqrt(r_eff)
                    A = torch.randn((m_dim, r_eff), generator=g, device=p.device, dtype=p.dtype)
                    B = torch.randn((r_eff, n_dim), generator=g, device=p.device, dtype=p.dtype)
                    p.data.copy_(w_curr[nm].to(p.dtype))
                    p.data.addmm_(A, B, alpha=s)
                sm = eval_cached_head(head, out_w, cached_train)
                fval = compute_fitness_r2(sm, base_train_sum, include_visual=True)
                if sign > 0:
                    f_pos = fval
                else:
                    f_neg = fval
            fits.append((seed, f_pos, f_neg))

        flat_f = np.array([x for _, fp, fn in fits for x in (fp, fn)], dtype=np.float64)
        order = np.argsort(flat_f)
        ranks = np.empty_like(flat_f)
        ranks[order] = np.linspace(-0.5, 0.5, len(flat_f))

        # Accumulate ES pseudo-gradient in fp32
        grads = {nm: torch.zeros_like(w_curr[nm]) for nm in w_curr}
        for k, (seed, _, _) in enumerate(fits):
            diff_u = float(ranks[2 * k] - ranks[2 * k + 1])
            if abs(diff_u) < 1e-8:
                continue
            g = torch.Generator(device=out_w.device)
            g.manual_seed(seed)
            for nm, p in proj_targets:
                m_dim, n_dim = p.shape
                r_eff = min(rank, m_dim, n_dim)
                s = (diff_u / n_pairs) / math.sqrt(r_eff)
                A = torch.randn((m_dim, r_eff), generator=g, device=p.device, dtype=p.dtype).float()
                B = torch.randn((r_eff, n_dim), generator=g, device=p.device, dtype=p.dtype).float()
                grads[nm].addmm_(A, B, alpha=s)

        lr_t = lr_2a_max * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * gen / gens_lowrank)))
        bc1 = 1.0 - beta1 ** gen
        bc2 = 1.0 - beta2 ** gen
        for nm, p in proj_targets:
            gr = grads[nm]
            m_buf[nm].mul_(beta1).add_(gr, alpha=1.0 - beta1)
            v_buf[nm].mul_(beta2).addcmul_(gr, gr, value=1.0 - beta2)
            m_hat = m_buf[nm] / bc1
            v_hat = v_buf[nm] / bc2
            w_curr[nm].addcdiv_(m_hat, v_hat.sqrt().add_(eps_adam), value=lr_t * p_stds[nm])
            p.data.copy_(w_curr[nm].to(p.dtype))

        if gen % 4 == 0 or gen == 1 or gen == gens_lowrank:
            tr_sum = eval_cached_head(head, out_w, cached_train)
            va_sum = eval_cached_head(head, out_w, cached_val)
            tr_fit = compute_fitness_r2(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness_r2(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit = va_fit
                best_val_sum = va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"2A_gen{gen}"
                stall_2a = 0
            else:
                stall_2a += 4
            rec = {
                "phase": "2A", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4), "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4), "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4), "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            print(
                f"  [2A Gen {gen:3d}/{gens_lowrank}] {rec['sec']:4.2f}s | tr={tr_fit:+.4f} | val={va_fit:+.4f} "
                f"(weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) "
                f"{'*BEST*' if imp else ''}",
                flush=True,
            )
            if gen >= 24 and stall_2a >= 24:
                print(f"  [Stage 2.2A] Early stop at gen {gen} (Val stalled {stall_2a} gens)", flush=True)
                break

    # Restore strictly best 2A state before Phase 2B Full-Matrix Adam-ES
    head.load_state_dict(best_state, strict=True)
    del w_curr, m_buf, v_buf
    gc.collect()

    all_targets = [(nm, p) for nm, p in head.named_parameters() if p.numel() > 1]
    w_curr_b = {nm: p.data.detach().float().clone() for nm, p in all_targets}
    m_buf_b = {nm: torch.zeros_like(w_curr_b[nm]) for nm in w_curr_b}
    v_buf_b = {nm: torch.zeros_like(w_curr_b[nm]) for nm in w_curr_b}
    sigma_2b = 0.0025
    lr_2b_max = 0.0006
    stall_2b = 0
    print(f"[Stage 2.2B] Full-Matrix Adam-ES Polish (P={pop_size}, gens={gens_full}) on {len(all_targets)} tensors", flush=True)

    for gen in range(1, gens_full + 1):
        t0 = time.time()
        seeds = [5000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
        fits = []
        for seed in seeds:
            for sign in (+1.0, -1.0):
                g = torch.Generator(device=out_w.device)
                g.manual_seed(seed)
                for nm, p in all_targets:
                    eps = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
                    p.data.copy_(w_curr_b[nm].to(p.dtype))
                    p.data.add_(eps, alpha=sign * sigma_2b)
                sm = eval_cached_head(head, out_w, cached_train)
                fval = compute_fitness_r2(sm, base_train_sum, include_visual=True)
                if sign > 0:
                    f_pos = fval
                else:
                    f_neg = fval
            fits.append((seed, f_pos, f_neg))

        flat_f = np.array([x for _, fp, fn in fits for x in (fp, fn)], dtype=np.float64)
        order = np.argsort(flat_f)
        ranks = np.empty_like(flat_f)
        ranks[order] = np.linspace(-0.5, 0.5, len(flat_f))

        grads_b = {nm: torch.zeros_like(w_curr_b[nm]) for nm in w_curr_b}
        for k, (seed, _, _) in enumerate(fits):
            diff_u = float(ranks[2 * k] - ranks[2 * k + 1])
            if abs(diff_u) < 1e-8:
                continue
            g = torch.Generator(device=out_w.device)
            g.manual_seed(seed)
            s = diff_u / n_pairs
            for nm, p in all_targets:
                eps = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype).float()
                grads_b[nm].add_(eps, alpha=s)

        lr_t = lr_2b_max * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * gen / gens_full)))
        bc1 = 1.0 - beta1 ** gen
        bc2 = 1.0 - beta2 ** gen
        for nm, p in all_targets:
            gr = grads_b[nm]
            m_buf_b[nm].mul_(beta1).add_(gr, alpha=1.0 - beta1)
            v_buf_b[nm].mul_(beta2).addcmul_(gr, gr, value=1.0 - beta2)
            m_hat = m_buf_b[nm] / bc1
            v_hat = v_buf_b[nm] / bc2
            w_curr_b[nm].addcdiv_(m_hat, v_hat.sqrt().add_(eps_adam), value=lr_t)
            p.data.copy_(w_curr_b[nm].to(p.dtype))

        if gen % 5 == 0 or gen == 1 or gen == gens_full:
            tr_sum = eval_cached_head(head, out_w, cached_train)
            va_sum = eval_cached_head(head, out_w, cached_val)
            tr_fit = compute_fitness_r2(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness_r2(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit = va_fit
                best_val_sum = va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"2B_gen{gen}"
                stall_2b = 0
            else:
                stall_2b += 5
            rec = {
                "phase": "2B", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4), "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4), "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4), "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            print(
                f"  [2B Gen {gen:3d}/{gens_full}] {rec['sec']:4.2f}s | tr={tr_fit:+.4f} | val={va_fit:+.4f} "
                f"(weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) "
                f"{'*BEST*' if imp else ''}",
                flush=True,
            )
            if gen >= 30 and stall_2b >= 30:
                print(f"  [Stage 2.2B] Early stop at gen {gen} (Val stalled {stall_2b} gens)", flush=True)
                break

    head.load_state_dict(best_state, strict=True)
    head_path = hf_sync.out_dir / "joint_head.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in best_state.items()}, str(head_path))
    hf_sync.push_file(head_path, "joint_head.safetensors", f"Round 2 joint_head Adam-ES ({best_step_label}, val_fit={best_val_fit:.4f})")

    report = {
        "best_step": best_step_label,
        "start_val_fit": fit_va_0,
        "best_val_fit": best_val_fit,
        "elapsed_sec": round(time.time() - t_stage, 1),
        "start_val_summary": s2_va_0,
        "best_val_summary": best_val_sum,
        "history": history,
    }
    hf_sync.push_json(report, "round2_stage2_results.json", f"Round 2 Stage 2 Adam-ES results (val_weak={best_val_sum['weak']['acc']:.1%})")
    return report


# =============================================================================
# 4. Main Round 2 Orchestrator
# =============================================================================

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="centillex/Clef-2-TH-Bred")
    ap.add_argument("--receipts-dir", default="/workspace/clef2_th_breed/receipts")
    ap.add_argument("--work-dir", default="/workspace/breed_out_r2")
    ap.add_argument("--parent-c-epochs", type=int, default=4)
    ap.add_argument("--ga-pop", type=int, default=40)
    ap.add_argument("--ga-gens", type=int, default=8)
    ap.add_argument("--es2-pop", type=int, default=48)
    ap.add_argument("--es2-lowrank-gens", type=int, default=80)
    ap.add_argument("--es2-full-gens", type=int, default=160)
    ap.add_argument("--push-modified-shards", action="store_true", default=True)
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.work_dir)
    hf_sync = HFStageSync(args.repo_id, out_dir, enabled=True)

    for script_name in ("synthetic_thai_rules.py", "breed_clef2_round2.py"):
        sp = Path(__file__).parent / script_name
        if sp.exists():
            hf_sync.push_file(sp, f"code/{script_name}", f"Upload {script_name}")

    # 1. Download base models + load cached baseline from HF
    print("\n=== Step 1: Downloading Cloudflare/clef-2 + 7 changed shards of OpenThai2.2 & Qwen4 ===", flush=True)
    t0 = time.time()
    clef_dir = Path(snapshot_download("Cloudflare/clef-2"))
    ot_dir = Path(snapshot_download("iapp/OpenThai2.2-Qwen4-35b-a3b", allow_patterns=CHANGED_SHARDS + ["*.json"]))
    qw_dir = Path(snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=CHANGED_SHARDS + ["*.json"]))
    act_gguf = Path(hf_hub_download("centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp", "shexp_optB_v7_act.gguf"))
    base_json = json.loads(Path(hf_hub_download(args.repo_id, "baseline_clef2.json")).read_text())
    r1_json = json.loads(Path(hf_hub_download(args.repo_id, "stage3_sealed_report.json")).read_text())
    print(f"[Download] Done in {time.time()-t0:.1f}s", flush=True)

    base_tr_all = base_json["train"]
    base_va_all = base_json["val"]
    base_ts_all = base_json["sealed_test"]
    base_dual = base_json["dual_mode"]

    # 2. Load Cloudflare/clef-2 on H200
    print("\n=== Step 2: Loading Cloudflare/clef-2 (BF16, offload_ngram_to_cpu=True) ===", flush=True)
    jsm = load_clef2_module(clef_dir)
    device = torch.device("cuda:0")
    model, processor = jsm.load_release_model(clef_dir, device=device, dtype=torch.bfloat16, offload_ngram_to_cpu=True)
    pad_id = processor.tokenizer.pad_token_id
    clef_idx_map = json.loads((clef_dir / "model.safetensors.index.json").read_text())["weight_map"]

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
    base_canary = eval_batches_full(model, b_canary)

    # =========================================================================
    # STAGE 2.0: Train Parent C (Synthetic Thai-Rules LoRA on L24..39)
    # =========================================================================
    deltas_c, pc_report = train_parent_c_lora(
        model=model,
        jsm=jsm,
        processor=processor,
        val_batches=b_va_txt + b_va_vis,
        base_val_sum=base_va_all,
        hf_sync=hf_sync,
        device=device,
        epochs=args.parent_c_epochs,
        batch_size=8,
        grad_accum=2,
        lr=3.0e-4,
        r=16,
        alpha=32.0,
    )

    # =========================================================================
    # STAGE 2.1: 3-Parent Genetic Algorithm (Parent A + Parent B + Parent C)
    # =========================================================================
    print(f"\n=== STAGE 2.1: 3-Parent GA (P={args.ga_pop}, gens={args.ga_gens}) ===", flush=True)
    t_ga = time.time()
    engine = ThreeParentDeltaEngine(model, ot_dir, qw_dir, act_gguf, deltas_c, clef_idx_map, device)
    del deltas_c
    gc.collect()

    rng = np.random.default_rng(20261220)
    # Smart seed bank covering pure Parent A, pure Parent C, Round 1 Parent B, and B+C blends
    seeds_init = [
        [0.0]*8 + [1.0, 1.0, 1.0, 1.0],                             # pure Parent C
        [0.0]*8 + [0.8, 0.8, 0.8, 0.8],                             # 0.8 Parent C
        [0.0]*8 + [1.2, 1.2, 1.0, 1.0],                             # boosted Parent C
        [0.67, 0.11, 0.52, -0.12, 0.18, -0.04, 0.52, 0.22, 1.0, 1.0, 1.0, 1.0],  # R1 B + full C
        [0.50, 0.15, 0.45, 0.0, 0.10, 0.0, 0.50, 0.50, 0.9, 1.0, 0.8, 0.9],      # balanced B + C
        [0.30, 0.20, 0.30, 0.0, 0.0, 0.0, 0.40, 1.00, 1.0, 1.0, 1.0, 1.0],       # B_shexp + v7 + C
        [0.0]*8 + [0.6, 1.0, 0.5, 1.0],                             # top-heavy C
        [0.40, 0.0, 0.40, 0.0, 0.0, 0.0, 0.30, 0.50, 1.1, 1.1, 0.7, 0.9],        # shexp-focused B+C
    ]
    pop: list[np.ndarray] = [np.array(g, dtype=np.float64) for g in seeds_init]
    while len(pop) < args.ga_pop:
        if len(pop) < args.ga_pop // 2:
            base_g = pop[len(pop) % len(seeds_init)]
            child = np.clip(base_g + rng.normal(0.0, 0.22, size=12), -0.25, 1.50)
        else:
            child = np.concatenate([
                rng.uniform(-0.10, 0.90, size=8),
                rng.uniform(0.30, 1.35, size=4),
            ])
        pop.append(child)

    best_ga_genes = pop[0].copy()
    best_ga_val_fit = -1e9
    best_ga_val_sum = None
    ga_history = []
    stall_ga = 0

    for gen in range(1, args.ga_gens + 1):
        t0 = time.time()
        # Canary screen (16 hard cases = 1 batch)
        canary_scores = []
        for idx, gvec in enumerate(pop):
            engine.apply_genes(gvec)
            cs = eval_batches_full(model, b_canary)
            cf = compute_fitness_r2(cs, base_canary)
            canary_scores.append((idx, cf))
        canary_sorted = sorted(canary_scores, key=lambda x: x[1], reverse=True)
        n_keep = max(20, int(len(pop) * 0.60))
        keep_idxs = {idx for idx, _ in canary_sorted[:n_keep]}

        train_scored = []
        for idx, cf in canary_scores:
            if idx in keep_idxs:
                engine.apply_genes(pop[idx])
                ts = eval_batches_full(model, b_tr_txt)
                tf = compute_fitness_r2(ts, base_tr_all)
                train_scored.append((idx, tf, ts["weak"]["acc"], ts["weak"]["nll"]))
            else:
                train_scored.append((idx, cf - 10.0, 0.0, 9.99))
        train_scored.sort(key=lambda x: x[1], reverse=True)

        # Evaluate Top-5 elites on UNSEEN Val (text + visual receipts!)
        val_elites = []
        improved = False
        for idx, tf, _, _ in train_scored[:5]:
            engine.apply_genes(pop[idx])
            vs = eval_batches_full(model, b_va_txt + b_va_vis)
            vf = compute_fitness_r2(vs, base_va_all, include_visual=True)
            val_elites.append((idx, vf, vs))
            if vf > best_ga_val_fit + 1e-4:
                best_ga_val_fit = vf
                best_ga_genes = pop[idx].copy()
                best_ga_val_sum = vs
                improved = True

        stall_ga = 0 if improved else (stall_ga + 1)
        top_v = max(val_elites, key=lambda x: x[1])
        rec = {
            "gen": gen, "sec": round(time.time() - t0, 1),
            "best_train_fit": round(train_scored[0][1], 4), "best_train_acc": round(train_scored[0][2], 4),
            "top_val_fit": round(top_v[1], 4),
            "top_val_weak_acc": round(top_v[2]["weak"]["acc"], 4), "top_val_weak_nll": round(top_v[2]["weak"]["nll"], 4),
            "top_val_clk": round(top_v[2]["clock"]["acc"], 4), "top_val_uni": round(top_v[2]["units"]["acc"], 4),
            "top_val_law": round(top_v[2]["be_fy_law"]["acc"], 4),
            "top_val_en": round(top_v[2]["guard_en"]["acc"], 4), "top_val_th": round(top_v[2]["guard_th"]["acc"], 4),
            "top_val_vis": round(top_v[2]["visual_all"]["acc"], 4), "top_val_dlogit": round(top_v[2]["vis_delta_logit_th_en"], 4),
            "best_val_fit": round(best_ga_val_fit, 4), "improved": improved,
        }
        ga_history.append(rec)
        print(
            f"  [R2-GA Gen {gen:2d}/{args.ga_gens}] {rec['sec']:4.1f}s | tr={rec['best_train_fit']:+.4f} ({rec['best_train_acc']:.1%}) | "
            f"val={rec['top_val_fit']:+.4f} (weak={rec['top_val_weak_acc']:.1%} nll={rec['top_val_weak_nll']:.3f}: "
            f"clk={rec['top_val_clk']:.0%} uni={rec['top_val_uni']:.0%} law={rec['top_val_law']:.0%} | "
            f"en={rec['top_val_en']:.0%} th={rec['top_val_th']:.0%} vis={rec['top_val_vis']:.0%} dlogit={rec['top_val_dlogit']:+.3f}) "
            f"{'*BEST*' if improved else ''}",
            flush=True,
        )
        if gen >= 4 and stall_ga >= 3:
            print(f"  [Stage 2.1] Early stop at gen {gen} (Val stalled {stall_ga} gens)", flush=True)
            break

        # Breed next gen
        elites = [pop[idx].copy() for idx, _, _, _ in train_scored[:6]]
        if not any(np.allclose(best_ga_genes, e) for e in elites):
            elites[-1] = best_ga_genes.copy()
        parents_pool = [pop[idx] for idx, _, _, _ in train_scored[:12]]
        mut_sigma = max(0.05, 0.20 * (0.82 ** gen))
        next_pop = list(elites)
        while len(next_pop) < args.ga_pop:
            p1 = parents_pool[int(rng.integers(0, len(parents_pool)))]
            p2 = parents_pool[int(rng.integers(0, len(parents_pool)))]
            blend_w = rng.uniform(-0.15, 1.15, size=12)
            child = blend_w * p1 + (1.0 - blend_w) * p2
            mask = rng.random(12) < 0.45
            child = np.clip(child + mask * rng.normal(0.0, mut_sigma, size=12), -0.35, 1.60)
            next_pop.append(child)
        pop = next_pop

    engine.apply_genes(best_ga_genes)
    touched_shards = engine.get_touched_shards()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    s21_report = {
        "best_genes": {gn: round(float(best_ga_genes[i]), 5) for i, gn in enumerate(R2_GENE_NAMES)},
        "best_genes_vec": [round(float(x), 5) for x in best_ga_genes],
        "best_val_fit": best_ga_val_fit,
        "best_val_summary": best_ga_val_sum,
        "touched_shards": touched_shards,
        "elapsed_sec": round(time.time() - t_ga, 1),
        "history": ga_history,
    }
    print("[Stage 2.1 Best 3-Parent Genes]", s21_report["best_genes"], flush=True)
    hf_sync.push_json(s21_report, "round2_stage1_ga_results.json", f"Round 2 Stage 1 3-Parent GA (val_weak={best_ga_val_sum['weak']['acc']:.1%})")

    # =========================================================================
    # STAGE 2.2: Cached Hidden-State joint_head Adam-ES (P=48, 240 gens)
    # =========================================================================
    print("\n=== STAGE 2.2: Caching 3-Parent Backbone Hidden States ===", flush=True)
    t_c = time.time()
    cached_train = cache_backbone_hidden(model, b_tr_txt + b_tr_vis)
    cached_val = cache_backbone_hidden(model, b_va_txt + b_va_vis)
    print(f"[Stage 2.2] Cached {len(cached_train)} train + {len(cached_val)} val batches in {time.time()-t_c:.1f}s", flush=True)

    s22_report = run_stage2_adam_es(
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
    # STAGE 2.3: SEALED FINAL EXAM (EXACT SAME UNSEEN TEST AS ROUND 1!)
    # =========================================================================
    print("\n=== STAGE 2.3: SEALED FINAL EXAM (Baseline vs Round 1 vs Round 2) ===", flush=True)
    bred_r2_ts = eval_batches_full(model, b_ts_txt + b_ts_vis)
    bred_r2_dual = check_dual_mode_generation(model, processor, "Round2-Final")

    r1_ts = r1_json["sealed_bred"]
    print("\n=========== SEALED TEST: Baseline -> Round 1 -> Round 2 ===========", flush=True)
    for k in ("weak", "clock", "units", "be_fy_law", "guard_en", "guard_th", "visual_all"):
        b = base_ts_all[k]
        r1 = r1_ts[k]
        r2 = bred_r2_ts[k]
        print(
            f"  {k:11s} | Base: {b['acc']*100:5.1f}% ({b['nll']:.3f}) -> "
            f"R1: {r1['acc']*100:5.1f}% ({r1['nll']:.3f}) -> "
            f"R2: {r2['acc']*100:5.1f}% ({r2['nll']:.3f}) | dAcc={(r2['acc']-b['acc'])*100:+5.1f}%",
            flush=True,
        )
    print(
        f"  {'vis_dlogit':11s} | Base: {base_ts_all['vis_delta_logit_th_en']:+.3f} -> "
        f"R1: {r1_ts['vis_delta_logit_th_en']:+.3f} -> R2: {bred_r2_ts['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    final_r2 = {
        "round": 2,
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "parents": {
            "anchor": "Qwen/Qwen4-35B-A3B",
            "parent_a": "Cloudflare/clef-2",
            "parent_b": "centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp (lossless BF16 + Wisp v7)",
            "parent_c": "Synthetic Thai-Rules Rank-16 LoRA L24..39 (582 disjoint records)",
        },
        "parent_c_val_weak_acc": pc_report["best_val_summary"]["weak"]["acc"],
        "stage21_best_genes": s21_report["best_genes"],
        "stage22_best_step": s22_report["best_step"],
        "sealed_baseline": base_ts_all,
        "sealed_round1": r1_ts,
        "sealed_round2": bred_r2_ts,
        "dual_mode_baseline": base_dual,
        "dual_mode_round2": bred_r2_dual,
    }
    hf_sync.push_json(final_r2, "round2_stage3_sealed_report.json", f"Round 2 Sealed Final Exam (weak={bred_r2_ts['weak']['acc']:.1%})")

    # Build comprehensive Experiment Logbook README.md preserving EVERY Round & Stage!
    s0_r1 = json.loads(Path(hf_hub_download(args.repo_id, "stage0_results.json")).read_text())
    s1a_r1 = json.loads(Path(hf_hub_download(args.repo_id, "stage1a_results.json")).read_text())
    s1b_r1 = json.loads(Path(hf_hub_download(args.repo_id, "stage1b_results.json")).read_text())
    s2_r1 = json.loads(Path(hf_hub_download(args.repo_id, "stage2_results.json")).read_text())
    s0_best = s0_r1["results"][0]
    pc_val = pc_report["best_val_summary"]
    ga_val = s21_report["best_val_summary"]
    s22_val = s22_report["best_val_summary"]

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

# Clef-2-TH-Bred — Evolutionary Model Breeding Logbook (Round 1 & Round 2)

Systematic Weight-Space Breeding & Evolution Strategy (`P = 40–48`) to repair Thai weaknesses in [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) (Thai 6-hour spoken clock, traditional Thai units, Buddhist Era age / Thai Fiscal Year / Labor Law §118, visual EN–TH logit bias, and Dual-Mode Thai script leakage) while strictly preserving English SystemOne reasoning (`100%`) and photographed Thai receipt accuracy (`96.9%–100%`).

All evaluations use **three strictly disjoint splits** (`0%` overlap verified programmatically):
- **Train:** `64` text cases + `3` receipt photos (`receipt_00–02`, EN+TH pairs) + Round 2 `582` synthetic rule cases (`0` overlap with Val/Sealed)
- **Val (Model Selection / Early-Stop):** `60` unseen text cases + `3` unseen receipt photos (`receipt_03–05`, EN+TH pairs)
- **Sealed Test (Touched ONLY ONCE per round):** `64` unseen text cases (`16` clock, `16` units, `16` BE/FY/§118, `8` EN guard, `8` TH guard) + `4` unseen receipt photos (`receipt_06–09`, `32` visual decisions EN+TH) + `4` Dual-Mode Thai generation checks

---

## Overall Sealed Unseen Test Progression (Baseline → Round 1 → Round 2)

| Category (Sealed Unseen Test) | Baseline `Cloudflare/clef-2` | Round 1 (2-Parent GA + ES) | **Round 2 (3-Parent GA + Adam-ES)** | Gain vs Base |
|---|---:|---:|---:|---:|
| **Thai Weak Overall (48)** | {base_ts_all['weak']['acc']*100:.1f}% (NLL {base_ts_all['weak']['nll']:.3f}) | {r1_ts['weak']['acc']*100:.1f}% (NLL {r1_ts['weak']['nll']:.3f}) | **{bred_r2_ts['weak']['acc']*100:.1f}%** (NLL {bred_r2_ts['weak']['nll']:.3f}) | **{(bred_r2_ts['weak']['acc']-base_ts_all['weak']['acc'])*100:+.1f}%** (NLL {bred_r2_ts['weak']['nll']-base_ts_all['weak']['nll']:+.3f}) |
| ├ Thai 6-Hour Clock (16) | {base_ts_all['clock']['acc']*100:.1f}% (NLL {base_ts_all['clock']['nll']:.3f}) | {r1_ts['clock']['acc']*100:.1f}% (NLL {r1_ts['clock']['nll']:.3f}) | **{bred_r2_ts['clock']['acc']*100:.1f}%** (NLL {bred_r2_ts['clock']['nll']:.3f}) | **{(bred_r2_ts['clock']['acc']-base_ts_all['clock']['acc'])*100:+.1f}%** |
| ├ Thai Traditional Units (16) | {base_ts_all['units']['acc']*100:.1f}% (NLL {base_ts_all['units']['nll']:.3f}) | {r1_ts['units']['acc']*100:.1f}% (NLL {r1_ts['units']['nll']:.3f}) | **{bred_r2_ts['units']['acc']*100:.1f}%** (NLL {bred_r2_ts['units']['nll']:.3f}) | **{(bred_r2_ts['units']['acc']-base_ts_all['units']['acc'])*100:+.1f}%** |
| └ BE Age / Fiscal Year / §118 (16) | {base_ts_all['be_fy_law']['acc']*100:.1f}% (NLL {base_ts_all['be_fy_law']['nll']:.3f}) | {r1_ts['be_fy_law']['acc']*100:.1f}% (NLL {r1_ts['be_fy_law']['nll']:.3f}) | **{bred_r2_ts['be_fy_law']['acc']*100:.1f}%** (NLL {bred_r2_ts['be_fy_law']['nll']:.3f}) | **{(bred_r2_ts['be_fy_law']['acc']-base_ts_all['be_fy_law']['acc'])*100:+.1f}%** |
| **English SystemOne Guard (8)** | {base_ts_all['guard_en']['acc']*100:.1f}% (NLL {base_ts_all['guard_en']['nll']:.3f}) | {r1_ts['guard_en']['acc']*100:.1f}% (NLL {r1_ts['guard_en']['nll']:.3f}) | **{bred_r2_ts['guard_en']['acc']*100:.1f}%** (NLL {bred_r2_ts['guard_en']['nll']:.3f}) | **{(bred_r2_ts['guard_en']['acc']-base_ts_all['guard_en']['acc'])*100:+.1f}%** |
| **Thai Strong Guard (8)** | {base_ts_all['guard_th']['acc']*100:.1f}% (NLL {base_ts_all['guard_th']['nll']:.3f}) | {r1_ts['guard_th']['acc']*100:.1f}% (NLL {r1_ts['guard_th']['nll']:.3f}) | **{bred_r2_ts['guard_th']['acc']*100:.1f}%** (NLL {bred_r2_ts['guard_th']['nll']:.3f}) | **{(bred_r2_ts['guard_th']['acc']-base_ts_all['guard_th']['acc'])*100:+.1f}%** |
| **Unseen Receipt Photos EN+TH (32)** | {base_ts_all['visual_all']['acc']*100:.1f}% (NLL {base_ts_all['visual_all']['nll']:.3f}) | {r1_ts['visual_all']['acc']*100:.1f}% (NLL {r1_ts['visual_all']['nll']:.3f}) | **{bred_r2_ts['visual_all']['acc']*100:.1f}%** (NLL {bred_r2_ts['visual_all']['nll']:.3f}) | **{(bred_r2_ts['visual_all']['acc']-base_ts_all['visual_all']['acc'])*100:+.1f}%** |
| **Visual EN–TH `Δlogit` Bias** | `{base_ts_all['vis_delta_logit_th_en']:+.3f}` | `{r1_ts['vis_delta_logit_th_en']:+.3f}` | **`{bred_r2_ts['vis_delta_logit_th_en']:+.3f}`** | — |
| **Dual-Mode Stray Han/Cyrillic Leaks** | `1 / 3` (Han leak on §118) | `0 / 3` (Entity preserved) | **`{sum(int(r['has_cyrillic'] or r['has_han']) for r in bred_r2_dual[:3])} / 3`** (Entity `{bred_r2_dual[3]['has_han']}`) | — |

---

## Round 1 — 2-Parent GA + MERGEvolve ES (`Cloudflare/clef-2` + `OpenThai2.2-Wisp`)

### Parents & Discovery
- **Anchor:** `Qwen/Qwen4-35B-A3B` (7 changed shards only)
- **Parent A:** `Cloudflare/clef-2` (BF16 + `joint_head.safetensors`)
- **Parent B:** Lossless BF16 reconstruction of `centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp` (`iapp/OpenThai2.2-Qwen4-35b-a3b` 7 changed shards + Wisp v7 Rank-1 Null-Space AlphaEdit on `L36..39 shared_expert.down_proj`)
- **Key Finding:** `OpenThai2.2` only modifies **251 non-zero tensors (`3.83 GB`)** in dense `shared_expert + attn + lm_head` (0 MoE routed experts changed), enabling 100% in-VRAM delta switching on H200 (`<30ms/candidate`).

### Round 1 Stage-by-Stage Results (Unseen Val & Sealed Test)
| Round 1 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Baseline** | Unmodified `Cloudflare/clef-2` | Val Weak `44.4%` (`NLL 1.835`), Sealed Weak `47.9%` (`NLL 2.200`), Visual `Δlogit -0.703` | `baseline_clef2.json` |
| **Stage 0** | 1D Alpha Sweep (25 configs: dense / shexp / attn / lm / v7) | Best `{s0_best['name']}`: Val Weak **`{s0_best['val_weak_acc']*100:.1f}%`** (`NLL {s0_best['val_weak_nll']:.3f}`), EN/TH Guard `100%/100%` | `stage0_results.json` |
| **Stage 1A** | Block-wise GA (`P=40`, 11 genes, Canary-16 early-exit, early-stop gen 5) | Best at Gen 2: Val Weak **`{s1a_r1['best_val_summary']['weak']['acc']*100:.1f}%`** (`NLL {s1a_r1['best_val_summary']['weak']['nll']:.3f}`), pulled `shexp_early (+0.67)`, `shexp_late (+0.52)`, `lm_head (+0.52)`, `v7_shexp (+0.22)` | `stage1a_results.json` |
| **Stage 1B** | MERGEvolve Low-Rank ES (`r=16`, `P=40`, L28–39 `shared_expert`) | Early-stop Gen 4 (did not beat Stage 1A on Val; reverted to Stage 1A backbone) | `stage1b_results.json` |
| **Stage 2 (2A + 2B)** | Cached Hidden-State `joint_head` ES (`P=48`, 40 Low-Rank + 60 Full = 4,800 evals) | Monotonic `*BEST*` across all 100 gens (`{s2_r1['best_step']}`): Val Weak NLL `1.854 → {s2_r1['best_val_summary']['weak']['nll']:.3f}`, Val `Δlogit -0.330 → {s2_r1['best_val_summary']['vis_delta_logit_th_en']:+.3f}`, Visual Acc `100%` | `stage2_results.json` |
| **Stage 3 (R1 Sealed)** | Final exam on Sealed Unseen Test | Sealed Weak NLL **`2.200 → 1.632` (`-0.568`)**, Units `+6.2%`, EN `100%`, Visual `96.9%`, Dual-Mode `0/3` Chinese leaks | `stage3_sealed_report.json` |

---

## Round 2 — 3-Parent GA + Cached `joint_head` Adam-ES (`+ Parent C: Thai-Rules LoRA`)

### Why Round 2 Was Added
Round 1 proved that linear/GA merging of `Clef-2 + OpenThai2.2-Wisp` fixed Dual-Mode Thai purity (`0/3` Chinese leaks) and ES monotonically cut Sealed NLL by `-0.568`, but neither parent contained sharp single-pass features for spoken Thai 6-hour morning clock (`ห้าโมงเช้า = 11:00`) or Labor Law §118 severance tiers. Round 2 introduces **Parent C** trained on **582 strictly disjoint synthetic rule records** (`0` overlap with Val/Sealed) and upgrades Stage 2 to **Adam-ES (`beta1=0.85, beta2=0.98`, `P=48`, up to 240 gens)** with margin + accuracy + stronger visual bias zeroing.

### Round 2 Stage-by-Stage Results
| Round 2 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Stage 2.0 (Parent C)** | Rank-16 LoRA on `L24..39` (`shared_expert` + `attn`), 582 synthetic records (`0` Val/Test overlap), {args.parent_c_epochs} epochs | Best ep `{pc_report['best_epoch']}`: Val Weak **`{pc_val['weak']['acc']*100:.1f}%`** (`NLL {pc_val['weak']['nll']:.3f}` — clk `{pc_val['clock']['acc']*100:.0f}%`, uni `{pc_val['units']['acc']*100:.0f}%`, law `{pc_val['be_fy_law']['acc']*100:.0f}%`), EN `{pc_val['guard_en']['acc']*100:.0f}%`, Vis `{pc_val['visual_all']['acc']*100:.0f}%` | `round2_parent_c_delta.safetensors`, `round2_parent_c_metrics.json` |
| **Stage 2.1 (3-Parent GA)** | 12-gene GA (`P={args.ga_pop}`, Parent A + Parent B + Wisp v7 + Parent C) | Val Weak **`{ga_val['weak']['acc']*100:.1f}%`** (`NLL {ga_val['weak']['nll']:.3f}`), EN `{ga_val['guard_en']['acc']*100:.0f}%`, TH `{ga_val['guard_th']['acc']*100:.0f}%`, Vis `{ga_val['visual_all']['acc']*100:.0f}%`, `Δlogit {ga_val['vis_delta_logit_th_en']:+.3f}` | `round2_stage1_ga_results.json` |
| **Stage 2.2 (Cached Adam-ES)** | Cached Hidden-State `joint_head` Adam-ES (`P={args.es2_pop}`, Low-Rank `{args.es2_lowrank_gens}` + Full `{args.es2_full_gens}` gens) | Best `{s22_report['best_step']}`: Val Weak **`{s22_val['weak']['acc']*100:.1f}%`** (`NLL {s22_val['weak']['nll']:.3f}`), Vis `{s22_val['visual_all']['acc']*100:.0f}%`, `Δlogit {s22_val['vis_delta_logit_th_en']:+.3f}` | `joint_head.safetensors`, `round2_stage2_results.json` |
| **Stage 2.3 (R2 Sealed)** | Final exam on exact same Sealed Unseen Test | Sealed Weak **`{bred_r2_ts['weak']['acc']*100:.1f}%`** (`NLL {bred_r2_ts['weak']['nll']:.3f}`), EN `{bred_r2_ts['guard_en']['acc']*100:.1f}%`, Vis `{bred_r2_ts['visual_all']['acc']*100:.1f}%`, `Δlogit {bred_r2_ts['vis_delta_logit_th_en']:+.3f}` | `round2_stage3_sealed_report.json`, `modified_shards/` |

### Winning Round 2 3-Parent Backbone Genome
```json
{json.dumps(s21_report["best_genes"], indent=2)}
```

---

## Repository Contents
- `joint_head.safetensors` (`218 MB`): Latest Round 2 bred `JointSchemaHead`
- `modified_shards/`: The `{len(touched_shards)}` modified BF16 backbone shards (drop-in replacements on top of `Cloudflare/clef-2`)
- `round2_parent_c_delta.safetensors`: Exact BF16 Rank-16 task vector for Parent C (`L24..39`)
- `baseline_clef2.json`, `stage0_results.json`, `stage1a_results.json`, `stage1b_results.json`, `stage2_results.json`, `stage3_sealed_report.json` (Round 1 full history)
- `round2_parent_c_metrics.json`, `round2_stage1_ga_results.json`, `round2_stage2_results.json`, `round2_stage3_sealed_report.json` (Round 2 full history)
- `code/`: `benchmarks.py`, `synthetic_thai_rules.py`, `breed_clef2_th.py`, `breed_clef2_round2.py`
"""
    rp = out_dir / "README.md"
    rp.write_text(readme)
    hf_sync.push_file(rp, "README.md", f"Update README with Round 2 results (weak={bred_r2_ts['weak']['acc']:.1%})")

    # Save & upload modified shards so the complete Round 2 model is persisted on HF
    if args.push_modified_shards:
        print(f"\n=== Saving & Uploading {len(touched_shards)} Modified Round 2 Backbone Shards ===", flush=True)
        lm_params = dict(model.language_model.named_parameters())
        lm_bufs = dict(model.language_model.named_buffers())
        for shard in touched_shards:
            t_sh = time.time()
            shard_keys = [k for k, fn in clef_idx_map.items() if fn == shard]
            out_sd = {}
            for k in shard_keys:
                if k in lm_params:
                    out_sd[k] = lm_params[k].data.detach().cpu().contiguous()
                elif k in lm_bufs:
                    out_sd[k] = lm_bufs[k].detach().cpu().contiguous()
            if len(out_sd) < len(shard_keys):
                orig_sd = load_file(clef_dir / shard, device="cpu")
                for k in shard_keys:
                    if k not in out_sd and k in orig_sd:
                        out_sd[k] = orig_sd[k]
            sp = out_dir / shard
            save_file(out_sd, str(sp))
            hf_sync.push_file(sp, f"modified_shards/{shard}", f"Round 2 bred backbone shard {shard}")
            sp.unlink(missing_ok=True)
            del out_sd
            gc.collect()
            print(f"  Done {shard} ({time.time()-t_sh:.1f}s)", flush=True)

    print(f"\nROUND 2 ALL DONE in {(time.time()-t_all)/60:.1f} min! Repo: https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()

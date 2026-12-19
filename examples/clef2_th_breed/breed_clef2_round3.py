#!/usr/bin/env python3
"""Round 3 (AC/DC Self-Breeding): Round 2 Champion + Parent D Hard-Case LoRA + GA (P=40) + Rich Cached Adam-ES (P=48).

Lineage:
  - Parent A' (Base): Round 2 Champion from centillex/Clef-2-TH-Bred (79.2% Sealed Weak, EN 100%, Vis 96.9%)
  - Parent B (Adjust): centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp (lossless BF16 + Wisp v7 L36..39)
  - Parent D (New):    Hard-Case Specialist Rank-16 LoRA on L20..39 trained on 552 disjoint hard cases
                       (multi-item gold addition, 3-part rai/ngan/wa, time-window clock, tight BE/§118, 0% Val/Sealed overlap)

Stages (auto-uploads to centillex/Clef-2-TH-Bred after every stage):
  Stage 3.0: Train Parent D LoRA on top of Round 2 Champion (L20..39, 3 ep) -> Push round3_parent_d_delta.safetensors
  Stage 3.1: Self-Breeding GA (P=40, 10 genes, Canary-16, Val early-stop)   -> Push round3_stage1_ga_results.json
  Stage 3.2: Rich Cached joint_head Adam-ES (P=48, 248+6 train cached, 120g)-> Push joint_head.safetensors + json
  Stage 3.3: Exact Same Sealed Exam + Logbook README (R1+R2+R3 + Da Vinci)  -> Push report + README + modified shards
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
from breed_clef2_round2 import (
    LoRALinear,
    attach_lora_top_layers,
    detach_lora_and_extract_deltas,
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
)
from synthetic_hard_cases_r3 import (
    build_parent_d_dataset,
    build_stage2_cached_train_pool,
)

R3_GENE_NAMES = [
    # Parent D (Hard-Case Specialist LoRA L20..39)
    "d_shexp_20_26",   # 0
    "d_shexp_27_33",   # 1
    "d_shexp_34_39",   # 2
    "d_attn_20_26",    # 3
    "d_attn_27_33",    # 4
    "d_attn_34_39",    # 5
    # Parent B (OpenThai2.2-Wisp fine adjustment relative to R2)
    "b_shexp_adj",     # 6
    "b_attn_adj",      # 7
    "b_lm_head_adj",   # 8
    "b_v7_adj",        # 9
]


def compute_fitness_r3(
    summary: dict[str, Any],
    base_summary: dict[str, Any],
    include_visual: bool = False,
) -> float:
    """Smooth NLL + Accuracy bonus + strict anti-forgetting guards + stronger visual bias zeroing."""
    nll_weak = summary["weak"]["nll"]
    acc_weak = summary["weak"]["acc"]
    pen_en = max(0.0, summary["guard_en"]["nll"] - base_summary["guard_en"]["nll"] - 0.025)
    pen_th = max(0.0, summary["guard_th"]["nll"] - base_summary["guard_th"]["nll"] - 0.025)
    pen_en_acc = max(0.0, base_summary["guard_en"]["acc"] - summary["guard_en"]["acc"])
    pen_th_acc = max(0.0, base_summary["guard_th"]["acc"] - summary["guard_th"]["acc"])
    fit = -nll_weak + 0.50 * acc_weak - 3.0 * pen_en - 2.5 * pen_th - 2.5 * pen_en_acc - 1.2 * pen_th_acc
    if include_visual and summary["visual_all"]["n"] > 0:
        pen_vis = max(0.0, summary["visual_all"]["nll"] - base_summary["visual_all"]["nll"] - 0.025)
        pen_vis_acc = max(0.0, base_summary["visual_all"]["acc"] - summary["visual_all"]["acc"])
        fit -= 2.0 * pen_vis + 2.5 * pen_vis_acc
        fit -= 0.75 * abs(summary["vis_delta_logit_th_en"])
    return float(fit)


# =============================================================================
# 1. Stage 3.0: Train Parent D Hard-Case Specialist LoRA on L20..39
# =============================================================================

def train_parent_d_lora(
    model,
    jsm,
    processor,
    val_batches,
    base_val_sum: dict,
    hf_sync: HFStageSync,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 1.6e-4,
    r: int = 16,
    alpha: float = 32.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.time()
    hard_records = build_parent_d_dataset(seed=20261221)
    print(f"\n=== STAGE 3.0: Training Parent D Hard-Case LoRA (r={r}, L20..39) on {len(hard_records)} records ===", flush=True)

    enc_hard = encode_dataset(jsm, processor, hard_records)
    pad_id = processor.tokenizer.pad_token_id

    wrapped = attach_lora_top_layers(model, start_layer=20, end_layer=39, r=r, alpha=alpha)
    lora_params = []
    for _, _, _, lm in wrapped:
        lora_params.extend([lm.lora_A, lm.lora_B])
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"[Parent D] Wrapped {len(wrapped)} linear layers ({n_trainable/1e6:.2f}M trainable params)", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.015)
    steps_per_epoch = math.ceil(len(enc_hard) / (batch_size * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.10)

    best_val_fit = -1e9
    best_val_sum = None
    best_epoch = 0
    best_ab = {nm: (lm.lora_A.detach().cpu().clone(), lm.lora_B.detach().cpu().clone()) for nm, _, _, lm in wrapped}
    history = []

    rng = random.Random(20261221)
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        rng.shuffle(enc_hard)
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        n_q = 0
        micro = 0

        with torch.enable_grad():
            for i in range(0, len(enc_hard), batch_size):
                chunk = enc_hard[i : i + batch_size]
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

                if micro % grad_accum == 0 or (i + batch_size) >= len(enc_hard):
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

        va_sum = eval_batches_full(model, val_batches)
        va_fit = compute_fitness_r3(va_sum, base_val_sum, include_visual=True)
        imp = va_fit > best_val_fit
        if imp:
            best_val_fit = va_fit
            best_val_sum = va_sum
            best_epoch = ep
            best_ab = {nm: (lm.lora_A.detach().cpu().clone(), lm.lora_B.detach().cpu().clone()) for nm, _, _, lm in wrapped}

        rec = {
            "epoch": ep, "sec": round(time.time() - t_ep, 1),
            "train_loss": round(tot_loss / max(1, n_q), 4),
            "val_fit": round(va_fit, 4),
            "val_weak_acc": round(va_sum["weak"]["acc"], 4), "val_weak_nll": round(va_sum["weak"]["nll"], 4),
            "val_clk": round(va_sum["clock"]["acc"], 4), "val_uni": round(va_sum["units"]["acc"], 4),
            "val_law": round(va_sum["be_fy_law"]["acc"], 4),
            "val_en": round(va_sum["guard_en"]["acc"], 4), "val_th": round(va_sum["guard_th"]["acc"], 4),
            "val_vis": round(va_sum["visual_all"]["acc"], 4), "val_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
            "improved": imp,
        }
        history.append(rec)
        print(
            f"  [Parent D Ep {ep}/{epochs}] {rec['sec']:4.1f}s | tr_loss={rec['train_loss']:.4f} | "
            f"val_fit={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%} nll={va_sum['weak']['nll']:.3f}: "
            f"clk={va_sum['clock']['acc']:.0%} uni={va_sum['units']['acc']:.0%} law={va_sum['be_fy_law']['acc']:.0%} | "
            f"en={va_sum['guard_en']['acc']:.0%} th={va_sum['guard_th']['acc']:.0%} vis={va_sum['visual_all']['acc']:.0%} dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) "
            f"{'*BEST*' if imp else ''}",
            flush=True,
        )

    del opt, sched, lora_params
    deltas_d = detach_lora_and_extract_deltas(wrapped, best_ab, scale=alpha / float(r))
    gc.collect()
    torch.cuda.empty_cache()

    d_path = hf_sync.out_dir / "round3_parent_d_delta.safetensors"
    save_file(deltas_d, str(d_path))
    hf_sync.push_file(d_path, "round3_parent_d_delta.safetensors", f"Round 3 Parent D Hard-Case LoRA delta (ep={best_epoch}, val_weak={best_val_sum['weak']['acc']:.1%})")

    report = {
        "best_epoch": best_epoch,
        "best_val_fit": best_val_fit,
        "best_val_summary": best_val_sum,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_tensors": len(deltas_d),
        "n_records": len(hard_records),
        "history": history,
    }
    hf_sync.push_json(report, "round3_parent_d_metrics.json", f"Round 3 Parent D metrics (val_weak={best_val_sum['weak']['acc']:.1%})")
    return deltas_d, report


# =============================================================================
# 2. Round 3 Self-Breeding Delta Engine (Base = Round 2 Champion + Parent D + Parent B adj)
# =============================================================================

def classify_parent_d_gene(name: str) -> int:
    layer = 30
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer = int(parts[i + 1])
            break
    bucket = 0 if layer <= 26 else (1 if layer <= 33 else 2)
    return bucket if "shared_expert" in name else (3 + bucket)


def classify_parent_b_adj_gene(name: str) -> int | None:
    if any(skip in name for skip in (".visual.", "ple_embedding", ".mtp.")):
        return None
    if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        return 8
    if "shared_expert" in name:
        return 6
    if "experts" in name or name.endswith(".mlp.gate.weight"):
        return None
    return 7


class Round3SelfBreedEngine:
    """Base = Round 2 Champion; overlays Parent D (L20..39) + optional Parent B fine-adjustment."""

    def __init__(
        self,
        model,
        ot_dir: Path,
        qw_dir: Path,
        act_gguf_path: Path,
        deltas_d: dict[str, torch.Tensor],
        clef_idx_map: dict[str, str],
        device: torch.device,
    ) -> None:
        self.device = device
        self.params = dict(model.language_model.named_parameters())

        tmp_b = InPlaceDeltaEngine(model, ot_dir, qw_dir, act_gguf_path, device)
        self.store_device = tmp_b.store_device

        records_by_name: dict[str, dict[str, Any]] = {}

        def ensure(name: str) -> dict[str, Any]:
            if name not in records_by_name:
                p_ref = self.params[name]
                records_by_name[name] = {
                    "name": name,
                    "param": p_ref,
                    "base": p_ref.data.detach().to(device=self.store_device, dtype=torch.bfloat16).clone(),
                    "d_gene": None, "d_delta": None,
                    "b_gene": None, "b_delta": None,
                    "v7_delta": None,
                    "shard": clef_idx_map.get(name),
                }
            return records_by_name[name]

        for e in tmp_b.entries:
            bg = classify_parent_b_adj_gene(e["name"])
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

        for k, dd in deltas_d.items():
            if k not in self.params:
                continue
            r = ensure(k)
            r["d_gene"] = classify_parent_d_gene(k)
            r["d_delta"] = dd.to(device=self.store_device, dtype=torch.bfloat16)

        self.entries = list(records_by_name.values())
        print(f"[R3Engine] Unified {len(self.entries)} tensors (R2 Base + Parent D L20..39 + Parent B adj) on {self.store_device}", flush=True)

    @torch.inference_mode()
    def apply_genes(self, genes: list[float] | np.ndarray) -> None:
        a_v7 = float(genes[9])
        for e in self.entries:
            p = e["param"].data
            if self.store_device == self.device:
                p.copy_(e["base"])
                if e["d_delta"] is not None:
                    ad = float(genes[e["d_gene"]])
                    if abs(ad) > 1e-6:
                        p.add_(e["d_delta"], alpha=ad)
                if e["b_delta"] is not None:
                    ab = float(genes[e["b_gene"]])
                    if abs(ab) > 1e-6:
                        p.add_(e["b_delta"], alpha=ab)
                if e["v7_delta"] is not None and abs(a_v7) > 1e-6:
                    p.add_(e["v7_delta"], alpha=a_v7)
            else:
                p.copy_(e["base"], non_blocking=True)
                if e["d_delta"] is not None:
                    ad = float(genes[e["d_gene"]])
                    if abs(ad) > 1e-6:
                        p.add_(e["d_delta"].to(self.device, non_blocking=True), alpha=ad)
                if e["b_delta"] is not None:
                    ab = float(genes[e["b_gene"]])
                    if abs(ab) > 1e-6:
                        p.add_(e["b_delta"].to(self.device, non_blocking=True), alpha=ab)
                if e["v7_delta"] is not None and abs(a_v7) > 1e-6:
                    p.add_(e["v7_delta"].to(self.device, non_blocking=True), alpha=a_v7)

    def get_touched_shards(self) -> list[str]:
        return sorted({e["shard"] for e in self.entries if e["shard"]})


# =============================================================================
# 3. Stage 3.2: Rich Cached Hidden-State joint_head Adam-ES (P=48, 248+6 train)
# =============================================================================

@torch.inference_mode()
def run_stage32_rich_adam_es(
    model,
    cached_train: list[dict],
    cached_val: list[dict],
    base_train_sum: dict,
    base_val_sum: dict,
    hf_sync: HFStageSync,
    pop_size: int = 48,
    gens_lowrank: int = 40,
    gens_full: int = 80,
    rank: int = 16,
) -> dict[str, Any]:
    head = model.head
    out_w = model.language_model.get_output_embeddings().weight
    n_pairs = pop_size // 2

    s_va_0 = eval_cached_head(head, out_w, cached_val)
    fit_va_0 = compute_fitness_r3(s_va_0, base_val_sum, include_visual=True)
    print(
        f"\n[Stage 3.2 Rich Adam-ES] Start | val_fit={fit_va_0:+.4f} | weak={s_va_0['weak']['acc']:.1%} "
        f"(nll={s_va_0['weak']['nll']:.3f}) | en={s_va_0['guard_en']['acc']:.0%} th={s_va_0['guard_th']['acc']:.0%} "
        f"| vis={s_va_0['visual_all']['acc']:.1%} dlogit={s_va_0['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    best_val_fit = fit_va_0
    best_val_sum = s_va_0
    best_step_label = "start_r2_head"
    history = []
    t_stage = time.time()
    beta1, beta2, eps_adam = 0.85, 0.98, 1e-8

    # --- Phase 3.2A: Low-Rank Adam-ES on 6 input projections + residual_scorer ---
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
    sigma_a, lr_a_max = 0.05, 0.0018
    stall_a = 0
    print(f"[Stage 3.2A] Low-Rank Adam-ES (r={rank}, P={pop_size}, gens={gens_lowrank}) on {len(proj_targets)} projections", flush=True)

    for gen in range(1, gens_lowrank + 1):
        t0 = time.time()
        seeds = [6000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
        fits = []
        for seed in seeds:
            for sign in (+1.0, -1.0):
                g = torch.Generator(device=out_w.device)
                g.manual_seed(seed)
                for nm, p in proj_targets:
                    m_dim, n_dim = p.shape
                    r_eff = min(rank, m_dim, n_dim)
                    s = sign * sigma_a * p_stds[nm] / math.sqrt(r_eff)
                    A = torch.randn((m_dim, r_eff), generator=g, device=p.device, dtype=p.dtype)
                    B = torch.randn((r_eff, n_dim), generator=g, device=p.device, dtype=p.dtype)
                    p.data.copy_(w_curr[nm].to(p.dtype))
                    p.data.addmm_(A, B, alpha=s)
                sm = eval_cached_head(head, out_w, cached_train)
                fval = compute_fitness_r3(sm, base_train_sum, include_visual=True)
                if sign > 0:
                    f_pos = fval
                else:
                    f_neg = fval
            fits.append((seed, f_pos, f_neg))

        flat_f = np.array([x for _, fp, fn in fits for x in (fp, fn)], dtype=np.float64)
        order = np.argsort(flat_f)
        ranks = np.empty_like(flat_f)
        ranks[order] = np.linspace(-0.5, 0.5, len(flat_f))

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

        lr_t = lr_a_max * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * gen / gens_lowrank)))
        bc1, bc2 = 1.0 - beta1 ** gen, 1.0 - beta2 ** gen
        for nm, p in proj_targets:
            gr = grads[nm]
            m_buf[nm].mul_(beta1).add_(gr, alpha=1.0 - beta1)
            v_buf[nm].mul_(beta2).addcmul_(gr, gr, value=1.0 - beta2)
            w_curr[nm].addcdiv_(m_buf[nm] / bc1, (v_buf[nm] / bc2).sqrt().add_(eps_adam), value=lr_t * p_stds[nm])
            p.data.copy_(w_curr[nm].to(p.dtype))

        if gen % 4 == 0 or gen == 1 or gen == gens_lowrank:
            tr_sum = eval_cached_head(head, out_w, cached_train)
            va_sum = eval_cached_head(head, out_w, cached_val)
            tr_fit = compute_fitness_r3(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness_r3(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit, best_val_sum = va_fit, va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"3A_gen{gen}"
                stall_a = 0
            else:
                stall_a += 4
            rec = {
                "phase": "3A", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4), "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4), "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4), "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            print(
                f"  [3A Gen {gen:2d}/{gens_lowrank}] {rec['sec']:5.2f}s | tr={tr_fit:+.4f} ({tr_sum['weak']['acc']:.1%}) | "
                f"val={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) {'*BEST*' if imp else ''}",
                flush=True,
            )
            if gen >= 16 and stall_a >= 16:
                print(f"  [Stage 3.2A] Early stop at gen {gen}", flush=True)
                break

    head.load_state_dict(best_state, strict=True)
    del w_curr, m_buf, v_buf
    gc.collect()

    # --- Phase 3.2B: Full-Matrix Adam-ES Polish ---
    all_targets = [(nm, p) for nm, p in head.named_parameters() if p.numel() > 1]
    w_curr_b = {nm: p.data.detach().float().clone() for nm, p in all_targets}
    m_buf_b = {nm: torch.zeros_like(w_curr_b[nm]) for nm in w_curr_b}
    v_buf_b = {nm: torch.zeros_like(w_curr_b[nm]) for nm in w_curr_b}
    sigma_b, lr_b_max = 0.0022, 0.00055
    stall_b = 0
    print(f"[Stage 3.2B] Full-Matrix Adam-ES Polish (P={pop_size}, gens={gens_full}) on {len(all_targets)} tensors", flush=True)

    for gen in range(1, gens_full + 1):
        t0 = time.time()
        seeds = [7000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
        fits = []
        for seed in seeds:
            for sign in (+1.0, -1.0):
                g = torch.Generator(device=out_w.device)
                g.manual_seed(seed)
                for nm, p in all_targets:
                    eps = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
                    p.data.copy_(w_curr_b[nm].to(p.dtype))
                    p.data.add_(eps, alpha=sign * sigma_b)
                sm = eval_cached_head(head, out_w, cached_train)
                fval = compute_fitness_r3(sm, base_train_sum, include_visual=True)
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

        lr_t = lr_b_max * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * gen / gens_full)))
        bc1, bc2 = 1.0 - beta1 ** gen, 1.0 - beta2 ** gen
        for nm, p in all_targets:
            gr = grads_b[nm]
            m_buf_b[nm].mul_(beta1).add_(gr, alpha=1.0 - beta1)
            v_buf_b[nm].mul_(beta2).addcmul_(gr, gr, value=1.0 - beta2)
            w_curr_b[nm].addcdiv_(m_buf_b[nm] / bc1, (v_buf_b[nm] / bc2).sqrt().add_(eps_adam), value=lr_t)
            p.data.copy_(w_curr_b[nm].to(p.dtype))

        if gen % 4 == 0 or gen == 1 or gen == gens_full:
            tr_sum = eval_cached_head(head, out_w, cached_train)
            va_sum = eval_cached_head(head, out_w, cached_val)
            tr_fit = compute_fitness_r3(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness_r3(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit, best_val_sum = va_fit, va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"3B_gen{gen}"
                stall_b = 0
            else:
                stall_b += 4
            rec = {
                "phase": "3B", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4), "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4), "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4), "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            print(
                f"  [3B Gen {gen:2d}/{gens_full}] {rec['sec']:5.2f}s | tr={tr_fit:+.4f} ({tr_sum['weak']['acc']:.1%}) | "
                f"val={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) {'*BEST*' if imp else ''}",
                flush=True,
            )
            if gen >= 24 and stall_b >= 24:
                print(f"  [Stage 3.2B] Early stop at gen {gen}", flush=True)
                break

    head.load_state_dict(best_state, strict=True)
    head_path = hf_sync.out_dir / "joint_head.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in best_state.items()}, str(head_path))
    hf_sync.push_file(head_path, "joint_head.safetensors", f"Round 3 joint_head Adam-ES ({best_step_label}, val_weak={best_val_sum['weak']['acc']:.1%})")

    report = {
        "best_step": best_step_label,
        "start_val_fit": fit_va_0,
        "best_val_fit": best_val_fit,
        "elapsed_sec": round(time.time() - t_stage, 1),
        "start_val_summary": s_va_0,
        "best_val_summary": best_val_sum,
        "history": history,
    }
    hf_sync.push_json(report, "round3_stage2_results.json", f"Round 3 Stage 2 Rich Adam-ES ({best_step_label}, val_weak={best_val_sum['weak']['acc']:.1%})")
    return report


# =============================================================================
# 4. Main Round 3 Orchestrator
# =============================================================================

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="centillex/Clef-2-TH-Bred")
    ap.add_argument("--receipts-dir", default="/workspace/clef2_th_breed/receipts")
    ap.add_argument("--work-dir", default="/workspace/breed_out_r3")
    ap.add_argument("--parent-d-epochs", type=int, default=3)
    ap.add_argument("--ga-pop", type=int, default=40)
    ap.add_argument("--ga-gens", type=int, default=8)
    ap.add_argument("--es2-pop", type=int, default=48)
    ap.add_argument("--es2-lowrank-gens", type=int, default=40)
    ap.add_argument("--es2-full-gens", type=int, default=80)
    ap.add_argument("--push-modified-shards", action="store_true", default=True)
    ap.add_argument("--resume-stage32", action="store_true", help="Load round3_parent_d_delta + round3_stage1_ga_results from work_dir and jump straight to Stage 3.2 & 3.3")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.work_dir)
    hf_sync = HFStageSync(args.repo_id, out_dir, enabled=True)

    # Upload Round 3 scripts + Da Vinci Codex SVG/PNG immediately!
    here = Path(__file__).parent
    for fname, repo_path in [
        ("synthetic_hard_cases_r3.py", "code/synthetic_hard_cases_r3.py"),
        ("breed_clef2_round3.py", "code/breed_clef2_round3.py"),
        ("clef2_th_davinci_codex.svg", "assets/clef2_th_davinci_codex.svg"),
        ("clef2_th_davinci_codex.png", "assets/clef2_th_davinci_codex.png"),
    ]:
        p = here / fname
        if p.exists():
            hf_sync.push_file(p, repo_path, f"Upload {repo_path}")

    # 1. Download models + Round 2 Champion shards & head + prior JSON logs
    print("\n=== Step 1: Downloading Base Models + Round 2 Champion from HF ===", flush=True)
    t0 = time.time()
    clef_dir = Path(snapshot_download("Cloudflare/clef-2"))
    ot_dir = Path(snapshot_download("iapp/OpenThai2.2-Qwen4-35b-a3b", allow_patterns=CHANGED_SHARDS + ["*.json"]))
    qw_dir = Path(snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=CHANGED_SHARDS + ["*.json"]))
    act_gguf = Path(hf_hub_download("centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp", "shexp_optB_v7_act.gguf"))
    r2_dir = Path(snapshot_download(
        args.repo_id,
        allow_patterns=["modified_shards/*.safetensors", "joint_head.safetensors", "*.json"],
    ))
    print(f"[Download] Done in {time.time()-t0:.1f}s", flush=True)

    base_json = json.loads((r2_dir / "baseline_clef2.json").read_text())
    r1_json = json.loads((r2_dir / "stage3_sealed_report.json").read_text())
    r2_json = json.loads((r2_dir / "round2_stage3_sealed_report.json").read_text())
    base_tr_all = base_json["train"]
    base_va_all = base_json["val"]
    base_ts_all = base_json["sealed_test"]
    base_dual = base_json["dual_mode"]

    # 2. Load Cloudflare/clef-2 and overlay Round 2 Champion weights + joint_head!
    print("\n=== Step 2: Loading Round 2 Champion (Parent A') onto H200 ===", flush=True)
    jsm = load_clef2_module(clef_dir)
    device = torch.device("cuda:0")
    model, processor = jsm.load_release_model(clef_dir, device=device, dtype=torch.bfloat16, offload_ngram_to_cpu=True)
    pad_id = processor.tokenizer.pad_token_id
    clef_idx_map = json.loads((clef_dir / "model.safetensors.index.json").read_text())["weight_map"]

    # Overlay Round 2 Champion modified shards + joint_head directly onto GPU
    lm_params = dict(model.language_model.named_parameters())
    n_overlaid = 0
    for shard_p in sorted((r2_dir / "modified_shards").glob("*.safetensors")):
        sd = load_file(shard_p, device="cpu")
        for k, v in sd.items():
            if k in lm_params and lm_params[k].shape == v.shape:
                lm_params[k].data.copy_(v.to(device=lm_params[k].device, dtype=lm_params[k].dtype))
                n_overlaid += 1
        del sd
    r2_head_sd = load_file(r2_dir / "joint_head.safetensors", device=str(device))
    model.head.load_state_dict(r2_head_sd, strict=True)
    del r2_head_sd
    gc.collect()
    print(f"[Parent A'] Overlaid {n_overlaid} Round 2 backbone tensors + Round 2 joint_head.safetensors", flush=True)

    # 3. Pre-encode splits
    tr_vis, va_vis, ts_vis = build_visual_splits(args.receipts_dir)
    rich_train_txt = build_stage2_cached_train_pool(seed=20261222)

    enc_tr_txt = encode_dataset(jsm, processor, TRAIN_TEXT)
    enc_rich_txt = encode_dataset(jsm, processor, rich_train_txt)
    enc_canary = [x for x in enc_tr_txt if x[0]["canary"]]
    enc_va_txt = encode_dataset(jsm, processor, VAL_TEXT)
    enc_ts_txt = encode_dataset(jsm, processor, SEALED_TEST_TEXT)
    enc_tr_vis = encode_dataset(jsm, processor, tr_vis)
    enc_va_vis = encode_dataset(jsm, processor, va_vis)
    enc_ts_vis = encode_dataset(jsm, processor, ts_vis)

    b_canary = make_batches(jsm, enc_canary, pad_id, device, batch_size=16)
    b_tr_txt = make_batches(jsm, enc_tr_txt, pad_id, device, batch_size=16)
    b_rich_txt = make_batches(jsm, enc_rich_txt, pad_id, device, batch_size=16)
    b_va_txt = make_batches(jsm, enc_va_txt, pad_id, device, batch_size=16)
    b_ts_txt = make_batches(jsm, enc_ts_txt, pad_id, device, batch_size=16)
    b_tr_vis = make_batches(jsm, enc_tr_vis, pad_id, device, batch_size=2)
    b_va_vis = make_batches(jsm, enc_va_vis, pad_id, device, batch_size=2)
    b_ts_vis = make_batches(jsm, enc_ts_vis, pad_id, device, batch_size=2)

    # Verify Round 2 Champion starting Val score
    r2_val_check = eval_batches_full(model, b_va_txt + b_va_vis)
    r2_val_fit = compute_fitness_r3(r2_val_check, base_va_all, include_visual=True)
    r2_canary_check = eval_batches_full(model, b_canary)
    print(
        f"[Verify Round 2 Start] Val weak={r2_val_check['weak']['acc']:.1%} (nll={r2_val_check['weak']['nll']:.3f}) | "
        f"en={r2_val_check['guard_en']['acc']:.0%} th={r2_val_check['guard_th']['acc']:.0%} "
        f"vis={r2_val_check['visual_all']['acc']:.0%} dlogit={r2_val_check['vis_delta_logit_th_en']:+.3f} | fit={r2_val_fit:+.4f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 3.0 & 3.1 (or instant resume from disk when --resume-stage32)
    # =========================================================================
    if args.resume_stage32:
        print("\n=== RESUMING AT STAGE 3.2 (loading Parent D + Stage 3.1 winner from disk) ===", flush=True)
        pd_report = json.loads((out_dir / "round3_parent_d_metrics.json").read_text())
        s31_report = json.loads((out_dir / "round3_stage1_ga_results.json").read_text())
        deltas_d = load_file(out_dir / "round3_parent_d_delta.safetensors", device="cpu")
        best_ga_genes = np.array(s31_report["best_genes_vec"], dtype=np.float64)
        engine = Round3SelfBreedEngine(model, ot_dir, qw_dir, act_gguf, deltas_d, clef_idx_map, device)
        engine.apply_genes(best_ga_genes)
        touched_shards = engine.get_touched_shards()
        del deltas_d, engine
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Resumed] Applied Stage 3.1 winning genes ({s31_report['best_genes']}); touched_shards={len(touched_shards)}", flush=True)
    else:
        deltas_d, pd_report = train_parent_d_lora(
            model=model,
            jsm=jsm,
            processor=processor,
            val_batches=b_va_txt + b_va_vis,
            base_val_sum=base_va_all,
            hf_sync=hf_sync,
            device=device,
            epochs=args.parent_d_epochs,
            batch_size=8,
            grad_accum=2,
            lr=1.6e-4,
            r=16,
            alpha=32.0,
        )

        # =====================================================================
        # STAGE 3.1: AC/DC Self-Breeding GA (P=40, Base=Round 2 + Parent D + Parent B adj)
        # =====================================================================
        print(f"\n=== STAGE 3.1: AC/DC Self-Breeding GA (P={args.ga_pop}, gens={args.ga_gens}) ===", flush=True)
        t_ga = time.time()
        engine = Round3SelfBreedEngine(model, ot_dir, qw_dir, act_gguf, deltas_d, clef_idx_map, device)
        del deltas_d
        gc.collect()

        rng = np.random.default_rng(20261223)
        seeds_init = [
            [0.0]*10,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.8, 0.9, 0.6, 0.8, 0.9, 0.6, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.5, 1.0, 0.8, 0.5, 0.0, 0.0, 0.0, 0.15],
            [0.5, 0.7, 0.5, 0.5, 0.7, 0.5, 0.0, 0.0, 0.0, 0.0],
            [1.2, 1.0, 0.7, 1.0, 0.8, 0.6, 0.05, 0.0, 0.05, 0.10],
            [0.6, 0.8, 0.4, 0.4, 0.6, 0.3, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.5, 0.3, 0.3, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0],
        ]
        pop: list[np.ndarray] = [np.array(g, dtype=np.float64) for g in seeds_init]
        while len(pop) < args.ga_pop:
            if len(pop) < args.ga_pop // 2:
                base_g = pop[len(pop) % len(seeds_init)]
                child = base_g + rng.normal(0.0, 0.20, size=10)
            else:
                child = np.concatenate([rng.uniform(0.0, 1.30, size=6), rng.uniform(-0.20, 0.30, size=4)])
            child[:6] = np.clip(child[:6], -0.25, 1.50)
            child[6:] = np.clip(child[6:], -0.35, 0.45)
            pop.append(child)

        best_ga_genes = np.zeros(10, dtype=np.float64)
        best_ga_val_fit = r2_val_fit
        best_ga_val_sum = r2_val_check
        ga_history = []
        stall_ga = 0

        for gen in range(1, args.ga_gens + 1):
            t0 = time.time()
            canary_scores = []
            for idx, gvec in enumerate(pop):
                engine.apply_genes(gvec)
                cs = eval_batches_full(model, b_canary)
                cf = compute_fitness_r3(cs, r2_canary_check)
                canary_scores.append((idx, cf))
            canary_sorted = sorted(canary_scores, key=lambda x: x[1], reverse=True)
            n_keep = max(20, int(len(pop) * 0.60))
            keep_idxs = {idx for idx, _ in canary_sorted[:n_keep]}

            train_scored = []
            for idx, cf in canary_scores:
                if idx in keep_idxs:
                    engine.apply_genes(pop[idx])
                    ts = eval_batches_full(model, b_tr_txt)
                    tf = compute_fitness_r3(ts, base_tr_all)
                    train_scored.append((idx, tf, ts["weak"]["acc"], ts["weak"]["nll"]))
                else:
                    train_scored.append((idx, cf - 10.0, 0.0, 9.99))
            train_scored.sort(key=lambda x: x[1], reverse=True)

            val_elites = []
            improved = False
            for idx, tf, _, _ in train_scored[:5]:
                engine.apply_genes(pop[idx])
                vs = eval_batches_full(model, b_va_txt + b_va_vis)
                vf = compute_fitness_r3(vs, base_va_all, include_visual=True)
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
                f"  [R3-GA Gen {gen:2d}/{args.ga_gens}] {rec['sec']:4.1f}s | tr={rec['best_train_fit']:+.4f} ({rec['best_train_acc']:.1%}) | "
                f"val={rec['top_val_fit']:+.4f} (weak={rec['top_val_weak_acc']:.1%} nll={rec['top_val_weak_nll']:.3f}: "
                f"clk={rec['top_val_clk']:.0%} uni={rec['top_val_uni']:.0%} law={rec['top_val_law']:.0%} | "
                f"en={rec['top_val_en']:.0%} th={rec['top_val_th']:.0%} vis={rec['top_val_vis']:.0%} dlogit={rec['top_val_dlogit']:+.3f}) "
                f"{'*BEST*' if improved else ''}",
                flush=True,
            )
            if gen >= 4 and stall_ga >= 3:
                print(f"  [Stage 3.1] Early stop at gen {gen} (Val stalled {stall_ga} gens)", flush=True)
                break

            elites = [pop[idx].copy() for idx, _, _, _ in train_scored[:6]]
            if not any(np.allclose(best_ga_genes, e) for e in elites):
                elites[-1] = best_ga_genes.copy()
            parents_pool = [pop[idx] for idx, _, _, _ in train_scored[:12]]
            mut_sigma = max(0.04, 0.18 * (0.82 ** gen))
            next_pop = list(elites)
            while len(next_pop) < args.ga_pop:
                p1 = parents_pool[int(rng.integers(0, len(parents_pool)))]
                p2 = parents_pool[int(rng.integers(0, len(parents_pool)))]
                blend_w = rng.uniform(-0.15, 1.15, size=10)
                child = blend_w * p1 + (1.0 - blend_w) * p2
                mask = rng.random(10) < 0.45
                child = child + mask * rng.normal(0.0, mut_sigma, size=10)
                child[:6] = np.clip(child[:6], -0.25, 1.50)
                child[6:] = np.clip(child[6:], -0.35, 0.45)
                next_pop.append(child)
            pop = next_pop

        engine.apply_genes(best_ga_genes)
        touched_shards = engine.get_touched_shards()
        del engine
        gc.collect()
        torch.cuda.empty_cache()

        s31_report = {
            "best_genes": {gn: round(float(best_ga_genes[i]), 5) for i, gn in enumerate(R3_GENE_NAMES)},
            "best_genes_vec": [round(float(x), 5) for x in best_ga_genes],
            "start_r2_val_fit": r2_val_fit,
            "best_val_fit": best_ga_val_fit,
            "best_val_summary": best_ga_val_sum,
            "touched_shards": touched_shards,
            "elapsed_sec": round(time.time() - t_ga, 1),
            "history": ga_history,
        }
        print("[Stage 3.1 Best R3 Genes]", s31_report["best_genes"], flush=True)
        hf_sync.push_json(s31_report, "round3_stage1_ga_results.json", f"Round 3 Stage 1 AC/DC GA (val_weak={best_ga_val_sum['weak']['acc']:.1%})")

    # =========================================================================
    # STAGE 3.2: Rich Cached Hidden-State joint_head Adam-ES (P=48, 248+6 train)
    # =========================================================================
    print("\n=== STAGE 3.2: Caching Rich 248-Text + 6-Visual Hidden States ===", flush=True)
    t_c = time.time()
    cached_train = cache_backbone_hidden(model, b_rich_txt + b_tr_vis)
    cached_val = cache_backbone_hidden(model, b_va_txt + b_va_vis)
    print(f"[Stage 3.2] Cached {len(cached_train)} train batches (248 txt + 6 vis) + {len(cached_val)} val batches in {time.time()-t_c:.1f}s", flush=True)

    # Baseline guard summary on rich train pool (measured once on current head)
    rich_tr_base = eval_cached_head(model.head, model.language_model.get_output_embeddings().weight, cached_train)
    s32_report = run_stage32_rich_adam_es(
        model=model,
        cached_train=cached_train,
        cached_val=cached_val,
        base_train_sum=rich_tr_base,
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
    # STAGE 3.3: SEALED FINAL EXAM (Baseline -> Round 1 -> Round 2 -> Round 3!)
    # =========================================================================
    print("\n=== STAGE 3.3: SEALED FINAL EXAM (Baseline -> R1 -> R2 -> R3) ===", flush=True)
    bred_r3_ts = eval_batches_full(model, b_ts_txt + b_ts_vis)
    bred_r3_dual = check_dual_mode_generation(model, processor, "Round3-Final")

    r1_ts = r1_json["sealed_bred"]
    r2_ts = r2_json["sealed_round2"]
    print("\n========= SEALED TEST: Base -> R1 -> R2 -> R3 =========", flush=True)
    for k in ("weak", "clock", "units", "be_fy_law", "guard_en", "guard_th", "visual_all"):
        b, r1, r2, r3 = base_ts_all[k], r1_ts[k], r2_ts[k], bred_r3_ts[k]
        print(
            f"  {k:11s} | Base {b['acc']*100:5.1f}% ({b['nll']:.3f}) -> "
            f"R1 {r1['acc']*100:5.1f}% ({r1['nll']:.3f}) -> "
            f"R2 {r2['acc']*100:5.1f}% ({r2['nll']:.3f}) -> "
            f"R3 {r3['acc']*100:5.1f}% ({r3['nll']:.3f}) | vsBase={(r3['acc']-b['acc'])*100:+5.1f}%",
            flush=True,
        )
    print(
        f"  {'vis_dlogit':11s} | Base {base_ts_all['vis_delta_logit_th_en']:+.3f} -> "
        f"R1 {r1_ts['vis_delta_logit_th_en']:+.3f} -> R2 {r2_ts['vis_delta_logit_th_en']:+.3f} -> "
        f"R3 {bred_r3_ts['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    final_r3 = {
        "round": 3,
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "lineage": {
            "parent_a_prime": "centillex/Clef-2-TH-Bred (Round 2 Champion)",
            "parent_b_adj": "centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp",
            "parent_d": "Hard-Case Specialist Rank-16 LoRA L20..39 (552 disjoint records)",
        },
        "ga_pop": args.ga_pop,
        "es_pop": args.es2_pop,
        "parent_d_val_weak_acc": pd_report["best_val_summary"]["weak"]["acc"],
        "stage31_best_genes": s31_report["best_genes"],
        "stage32_best_step": s32_report["best_step"],
        "sealed_baseline": base_ts_all,
        "sealed_round1": r1_ts,
        "sealed_round2": r2_ts,
        "sealed_round3": bred_r3_ts,
        "dual_mode_baseline": base_dual,
        "dual_mode_round3": bred_r3_dual,
    }
    hf_sync.push_json(final_r3, "round3_stage3_sealed_report.json", f"Round 3 Sealed Final Exam (weak={bred_r3_ts['weak']['acc']:.1%})")

    # Build Complete Experiment Logbook README.md (Da Vinci Codex + Round 1 + Round 2 + Round 3!)
    s0_r1 = json.loads((r2_dir / "stage0_results.json").read_text())
    s1a_r1 = json.loads((r2_dir / "stage1a_results.json").read_text())
    s2_r1 = json.loads((r2_dir / "stage2_results.json").read_text())
    pc_r2 = json.loads((r2_dir / "round2_parent_c_metrics.json").read_text())
    ga_r2 = json.loads((r2_dir / "round2_stage1_ga_results.json").read_text())
    s2_r2 = json.loads((r2_dir / "round2_stage2_results.json").read_text())
    s0_best = s0_r1["results"][0]
    pc_val, ga2_val, s22_val = pc_r2["best_val_summary"], ga_r2["best_val_summary"], s2_r2["best_val_summary"]
    pd_val, ga3_val, s32_val = pd_report["best_val_summary"], s31_report["best_val_summary"], s32_report["best_val_summary"]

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
- acdc-coevolution
---

# Clef-2-TH-Bred — Evolutionary Model Breeding Logbook (Rounds 1, 2 & 3)

![Clef-2-TH-Bred Da Vinci Codex Family Tree & Evolutionary Selection](./assets/clef2_th_davinci_codex.png)

Systematic Weight-Space Breeding, Genetic Algorithms (`P = 40`), and Antithetic Evolution Strategies (`P = 48`) to repair Thai weaknesses in [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) while strictly preserving English SystemOne reasoning (`100%`) and photographed Thai receipt OCR (`96.9%–100%`).

All rounds are evaluated on the **exact same strictly disjoint Sealed Unseen Test set** (`0%` overlap verified programmatically across every round):
- **Val (Model Selection / Early-Stop):** `60` unseen text cases + `3` unseen receipt photos (`receipt_03–05`, EN+TH pairs)
- **Sealed Test (Touched ONLY ONCE per round):** `64` unseen text cases (`16` clock, `16` units, `16` BE/FY/§118, `8` EN guard, `8` TH guard) + `4` unseen receipt photos (`receipt_06–09`, `32` visual decisions EN+TH) + `4` Dual-Mode Thai generation checks

---

## Overall Sealed Unseen Test Progression (Baseline → Round 1 → Round 2 → Round 3)

| Category (Sealed Unseen Test) | Baseline `Cloudflare/clef-2` | Round 1 (2-Parent) | Round 2 (3-Parent) | **Round 3 (AC/DC Self-Bred)** | Total Gain vs Base |
|---|---:|---:|---:|---:|---:|
| **Thai Weak Overall (48)** | {base_ts_all['weak']['acc']*100:.1f}% ({base_ts_all['weak']['nll']:.3f}) | {r1_ts['weak']['acc']*100:.1f}% ({r1_ts['weak']['nll']:.3f}) | {r2_ts['weak']['acc']*100:.1f}% ({r2_ts['weak']['nll']:.3f}) | **{bred_r3_ts['weak']['acc']*100:.1f}% ({bred_r3_ts['weak']['nll']:.3f})** | **{(bred_r3_ts['weak']['acc']-base_ts_all['weak']['acc'])*100:+.1f}%** (NLL {bred_r3_ts['weak']['nll']-base_ts_all['weak']['nll']:+.3f}) |
| ├ Thai 6-Hour Clock (16) | {base_ts_all['clock']['acc']*100:.1f}% ({base_ts_all['clock']['nll']:.3f}) | {r1_ts['clock']['acc']*100:.1f}% ({r1_ts['clock']['nll']:.3f}) | {r2_ts['clock']['acc']*100:.1f}% ({r2_ts['clock']['nll']:.3f}) | **{bred_r3_ts['clock']['acc']*100:.1f}% ({bred_r3_ts['clock']['nll']:.3f})** | **{(bred_r3_ts['clock']['acc']-base_ts_all['clock']['acc'])*100:+.1f}%** |
| ├ Thai Traditional Units (16) | {base_ts_all['units']['acc']*100:.1f}% ({base_ts_all['units']['nll']:.3f}) | {r1_ts['units']['acc']*100:.1f}% ({r1_ts['units']['nll']:.3f}) | {r2_ts['units']['acc']*100:.1f}% ({r2_ts['units']['nll']:.3f}) | **{bred_r3_ts['units']['acc']*100:.1f}% ({bred_r3_ts['units']['nll']:.3f})** | **{(bred_r3_ts['units']['acc']-base_ts_all['units']['acc'])*100:+.1f}%** |
| └ BE Age / Fiscal Year / §118 (16) | {base_ts_all['be_fy_law']['acc']*100:.1f}% ({base_ts_all['be_fy_law']['nll']:.3f}) | {r1_ts['be_fy_law']['acc']*100:.1f}% ({r1_ts['be_fy_law']['nll']:.3f}) | {r2_ts['be_fy_law']['acc']*100:.1f}% ({r2_ts['be_fy_law']['nll']:.3f}) | **{bred_r3_ts['be_fy_law']['acc']*100:.1f}% ({bred_r3_ts['be_fy_law']['nll']:.3f})** | **{(bred_r3_ts['be_fy_law']['acc']-base_ts_all['be_fy_law']['acc'])*100:+.1f}%** |
| **English SystemOne Guard (8)** | {base_ts_all['guard_en']['acc']*100:.1f}% ({base_ts_all['guard_en']['nll']:.3f}) | {r1_ts['guard_en']['acc']*100:.1f}% ({r1_ts['guard_en']['nll']:.3f}) | {r2_ts['guard_en']['acc']*100:.1f}% ({r2_ts['guard_en']['nll']:.3f}) | **{bred_r3_ts['guard_en']['acc']*100:.1f}% ({bred_r3_ts['guard_en']['nll']:.3f})** | **{(bred_r3_ts['guard_en']['acc']-base_ts_all['guard_en']['acc'])*100:+.1f}%** |
| **Thai Strong Guard (8)** | {base_ts_all['guard_th']['acc']*100:.1f}% ({base_ts_all['guard_th']['nll']:.3f}) | {r1_ts['guard_th']['acc']*100:.1f}% ({r1_ts['guard_th']['nll']:.3f}) | {r2_ts['guard_th']['acc']*100:.1f}% ({r2_ts['guard_th']['nll']:.3f}) | **{bred_r3_ts['guard_th']['acc']*100:.1f}% ({bred_r3_ts['guard_th']['nll']:.3f})** | **{(bred_r3_ts['guard_th']['acc']-base_ts_all['guard_th']['acc'])*100:+.1f}%** |
| **Unseen Receipt Photos EN+TH (32)** | {base_ts_all['visual_all']['acc']*100:.1f}% ({base_ts_all['visual_all']['nll']:.3f}) | {r1_ts['visual_all']['acc']*100:.1f}% ({r1_ts['visual_all']['nll']:.3f}) | {r2_ts['visual_all']['acc']*100:.1f}% ({r2_ts['visual_all']['nll']:.3f}) | **{bred_r3_ts['visual_all']['acc']*100:.1f}% ({bred_r3_ts['visual_all']['nll']:.3f})** | **{(bred_r3_ts['visual_all']['acc']-base_ts_all['visual_all']['acc'])*100:+.1f}%** |
| **Visual EN–TH `Δlogit` Bias** | `{base_ts_all['vis_delta_logit_th_en']:+.3f}` | `{r1_ts['vis_delta_logit_th_en']:+.3f}` | `{r2_ts['vis_delta_logit_th_en']:+.3f}` | **`{bred_r3_ts['vis_delta_logit_th_en']:+.3f}`** | — |
| **Dual-Mode Stray Han/Cyrillic Leaks** | `1 / 3` | `0 / 3` | `0 / 3` | **`{sum(int(r['has_cyrillic'] or r['has_han']) for r in bred_r3_dual[:3])} / 3`** (Entity `{bred_r3_dual[3]['has_han']}`) | — |

---

## Round 1 — 2-Parent GA + MERGEvolve ES (`Cloudflare/clef-2` + `OpenThai2.2-Wisp`)

- **Discovery:** `iapp/OpenThai2.2-Qwen4-35b-a3b` modifies only **251 non-zero tensors (`3.83 GB`)** in dense `shared_expert + attn + lm_head` (0 MoE routed experts), enabling in-VRAM delta switching (`<30ms/candidate`).

| Round 1 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Baseline** | Unmodified `Cloudflare/clef-2` | Val Weak `44.4%` (`1.835`), Sealed Weak `47.9%` (`2.200`), `Δlogit -0.703` | `baseline_clef2.json` |
| **Stage 0** | 1D Alpha Sweep (25 configs) | Best `{s0_best['name']}`: Val Weak `{s0_best['val_weak_acc']*100:.1f}%` (`{s0_best['val_weak_nll']:.3f}`) | `stage0_results.json` |
| **Stage 1A** | Block-wise GA (`P=40`, 11 genes, Canary-16) | Gen 2 winner: Val Weak `{s1a_r1['best_val_summary']['weak']['acc']*100:.1f}%` (`{s1a_r1['best_val_summary']['weak']['nll']:.3f}`) | `stage1a_results.json` |
| **Stage 1B** | Low-Rank ES (`r=16`, `P=40`, L28–39 `shexp`) | Early-stop Gen 4 (kept Stage 1A backbone) | `stage1b_results.json` |
| **Stage 2 (2A+2B)** | Cached `joint_head` ES (`P=48`, 100 gens = 4,800 evals) | Monotonic `*BEST*` all 100 gens: Val NLL `1.854 → {s2_r1['best_val_summary']['weak']['nll']:.3f}` | `stage2_results.json` |
| **Stage 3 (R1)** | Sealed Exam | Sealed NLL `2.200 → 1.632 (-0.568)`, Units `+6.2%`, Dual-Mode `0/3` leaks | `stage3_sealed_report.json` |

---

## Round 2 — 3-Parent GA + Cached `joint_head` Adam-ES (`+ Parent C: Thai-Rules LoRA`)

- **Key Breakthrough:** 3-Parent GA beat pure Parent C LoRA on Generation 1 by dialing `Parent C L24–31 = 1.07×` while tapering `L32–39 = 0.71×` + `Wisp v7 = 0.32×`, recovering Visual OCR `96% → 100%` while jumping Sealed Weak `+31.2%` (`47.9% → 79.2%`).

| Round 2 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Stage 2.0 (Parent C)** | Rank-16 LoRA `L24..39` (582 disjoint rules, 4 ep) | Best ep `{pc_r2['best_epoch']}`: Val Weak `{pc_val['weak']['acc']*100:.1f}%` (`{pc_val['weak']['nll']:.3f}`), Vis `96%` | `round2_parent_c_delta.safetensors`, `round2_parent_c_metrics.json` |
| **Stage 2.1 (3-Parent GA)** | 12-gene GA (`P=40`: A + B + v7 + C) | Gen 1 winner: Val Weak `{ga2_val['weak']['acc']*100:.1f}%`, Vis **`100%`**, `Δlogit +0.024` | `round2_stage1_ga_results.json` |
| **Stage 2.2 (Adam-ES)** | Cached `joint_head` Adam-ES (`P=48`, 80+160 gens) | Best `{s2_r2['best_step']}`: Val `fit -0.330`, `Δlogit +0.002`! | `round2_stage2_results.json` |
| **Stage 2.3 (R2)** | Sealed Exam | Sealed Weak **`79.2%`** (`NLL 0.484`), EN `100%`, Vis `96.9%`, `Δlogit -0.426`, `0/3` leaks | `round2_stage3_sealed_report.json` |

---

## Round 3 — AC/DC Self-Breeding (`Round 2 Champion` + `Parent D Hard-Case LoRA` + `GA P=40` + `Rich Cached Adam-ES P=48`)

- **Methodology:** Promoted Round 2 Champion (`79.2%`) to `Parent A'`, trained `Parent D` (`L20..39`, 552 disjoint hard cases targeting compound multi-gold/rai-ngan-wa units, clock maintenance windows, tight BE/§118 boundaries, and triple-negation/counterfactual Thai guards), bred via 10-gene GA (`P=40`), and upgraded Stage 3.2 Cached `joint_head` Adam-ES (`P=48` = 24 antithetic `±ε` pairs) from `64` to **`248` balanced Train cases + `6` visual receipt pairs**.

| Round 3 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Stage 3.0 (Parent D)** | Rank-16 LoRA `L20..39` on top of R2 Champion (552 hard cases, {args.parent_d_epochs} ep) | Best ep `{pd_report['best_epoch']}`: Val Weak **`{pd_val['weak']['acc']*100:.1f}%`** (`{pd_val['weak']['nll']:.3f}` — clk `{pd_val['clock']['acc']*100:.0f}%`, uni `{pd_val['units']['acc']*100:.0f}%`, law `{pd_val['be_fy_law']['acc']*100:.0f}%`), EN `{pd_val['guard_en']['acc']*100:.0f}%`, Vis `{pd_val['visual_all']['acc']*100:.0f}%` | `round3_parent_d_delta.safetensors`, `round3_parent_d_metrics.json` |
| **Stage 3.1 (Self-Breed GA)** | 10-gene GA (`P={args.ga_pop}`: R2 Base + Parent D + Parent B adj) | Val Weak **`{ga3_val['weak']['acc']*100:.1f}%`** (`{ga3_val['weak']['nll']:.3f}`), EN `{ga3_val['guard_en']['acc']*100:.0f}%`, TH `{ga3_val['guard_th']['acc']*100:.0f}%`, Vis `{ga3_val['visual_all']['acc']*100:.0f}%`, `Δlogit {ga3_val['vis_delta_logit_th_en']:+.3f}` | `round3_stage1_ga_results.json` |
| **Stage 3.2 (Rich Adam-ES)** | Cached `joint_head` Adam-ES (`P={args.es2_pop}`, **248 text + 6 vis cached**, 40+80 gens) | Best `{s32_report['best_step']}`: Val Weak **`{s32_val['weak']['acc']*100:.1f}%`** (`{s32_val['weak']['nll']:.3f}`), Vis `{s32_val['visual_all']['acc']*100:.0f}%`, `Δlogit {s32_val['vis_delta_logit_th_en']:+.3f}` | `joint_head.safetensors`, `round3_stage2_results.json` |
| **Stage 3.3 (R3 Sealed)** | Final exam on exact same Sealed Unseen Test | Sealed Weak **`{bred_r3_ts['weak']['acc']*100:.1f}%`** (`NLL {bred_r3_ts['weak']['nll']:.3f}`), EN `{bred_r3_ts['guard_en']['acc']*100:.1f}%`, Vis `{bred_r3_ts['visual_all']['acc']*100:.1f}%`, `Δlogit {bred_r3_ts['vis_delta_logit_th_en']:+.3f}` | `round3_stage3_sealed_report.json`, `modified_shards/` |

### Winning Round 3 Self-Breeding Genome (Relative to Round 2 Champion)
```json
{json.dumps(s31_report["best_genes"], indent=2)}
```

---

## Repository Contents
- `assets/clef2_th_davinci_codex.svg` & `.png`: Da Vinci Codex family tree & evolutionary selection diagram
- `joint_head.safetensors` (`218 MB`): Latest Round 3 bred `JointSchemaHead`
- `modified_shards/`: The `{len(touched_shards)}` modified BF16 backbone shards (drop-in on top of `Cloudflare/clef-2`)
- `round2_parent_c_delta.safetensors`, `round3_parent_d_delta.safetensors`: Exact BF16 task vectors for Parent C & Parent D
- Full JSON logs for every stage across Rounds 1, 2, and 3 + complete reproducible scripts under `code/`
"""
    rp = out_dir / "README.md"
    rp.write_text(readme)
    hf_sync.push_file(rp, "README.md", f"Update Experiment Logbook README with Round 3 (weak={bred_r3_ts['weak']['acc']:.1%}) + Da Vinci diagram")

    # Save & upload final Round 3 modified backbone shards
    if args.push_modified_shards:
        print(f"\n=== Saving & Uploading {len(touched_shards)} Modified Round 3 Backbone Shards ===", flush=True)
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
            hf_sync.push_file(sp, f"modified_shards/{shard}", f"Round 3 bred backbone shard {shard}")
            sp.unlink(missing_ok=True)
            del out_sd
            gc.collect()
            print(f"  Done {shard} ({time.time()-t_sh:.1f}s)", flush=True)

    print(f"\nROUND 3 ALL DONE in {(time.time()-t_all)/60:.1f} min! Repo: https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Round 4 (Pareto-Optimal Release Breed):
  - Multimodal-Anchored Parent E LoRA (L24..39, 540 hard text + 3 Train Receipt photos EN/TH replay)
  - Pareto Crossover GA (P=40): R2 (Visual 96.9%) x R3 (Weak 89.6%) x Parent E (Multimodal) x Wisp v7
  - Tuned Cached joint_head Adam-ES (P=48): 160 text + upweighted Visual EN/TH, 60 Low-Rank + 40 Gentle Polish
  - Surgical Wisp v7 + v3.7 Dual-Mode lm_head.weight Patch (0/3 stray Chinese + entity preservation + anti-loop)
  - Exact Same Sealed Final Exam + Complete 4-Round Logbook README + Modified Shards Upload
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
    attach_lora_top_layers,
    detach_lora_and_extract_deltas,
)
from breed_clef2_th import (
    CHANGED_SHARDS,
    HFStageSync,
    cache_backbone_hidden,
    check_dual_mode_generation,
    encode_dataset,
    eval_batches_full,
    eval_cached_head,
    load_clef2_module,
    make_batches,
    read_gguf_tensors_f32,
    solve_shexp_alphaedit_np,
)
from synthetic_r4_multimodal import (
    build_parent_e_text_dataset,
    build_stage42_cached_text_pool,
)

R4_GENE_NAMES = [
    # Parent D (R3 delta on top of R2: 0.0 = R2, 1.0 = R3)
    "d_shexp_20_26",   # 0
    "d_shexp_27_33",   # 1
    "d_shexp_34_39",   # 2
    "d_attn_20_26",    # 3
    "d_attn_27_33",    # 4
    "d_attn_34_39",    # 5
    # Parent E (Multimodal-Anchored LoRA L24..39)
    "e_shexp_24_31",   # 6
    "e_shexp_32_39",   # 7
    "e_attn_24_31",    # 8
    "e_attn_32_39",    # 9
    # Wisp v7 L36..39 shexp AlphaEdit
    "v7_shexp",        # 10
]


def compute_fitness_r4(
    summary: dict[str, Any],
    base_summary: dict[str, Any],
    include_visual: bool = False,
) -> float:
    """Pareto fitness protecting BOTH visual_en and visual_th + EN/TH guards + strong visual bias zeroing."""
    nll_weak = summary["weak"]["nll"]
    acc_weak = summary["weak"]["acc"]
    pen_en = max(0.0, summary["guard_en"]["nll"] - base_summary["guard_en"]["nll"] - 0.025)
    pen_th = max(0.0, summary["guard_th"]["nll"] - base_summary["guard_th"]["nll"] - 0.025)
    pen_en_acc = max(0.0, base_summary["guard_en"]["acc"] - summary["guard_en"]["acc"])
    pen_th_acc = max(0.0, base_summary["guard_th"]["acc"] - summary["guard_th"]["acc"])
    # Also reward improving guard_th accuracy & NLL!
    bonus_th = 0.20 * summary["guard_th"]["acc"] - 0.15 * summary["guard_th"]["nll"]
    fit = -nll_weak + 0.55 * acc_weak + bonus_th - 3.0 * pen_en - 2.5 * pen_th - 2.5 * pen_en_acc - 1.5 * pen_th_acc
    if include_visual and summary["visual_all"]["n"] > 0:
        pen_vis = max(0.0, summary["visual_all"]["nll"] - base_summary["visual_all"]["nll"] - 0.025)
        pen_ven_acc = max(0.0, base_summary["visual_en"]["acc"] - summary["visual_en"]["acc"])
        pen_vth_acc = max(0.0, base_summary["visual_th"]["acc"] - summary["visual_th"]["acc"])
        fit -= 2.5 * pen_vis + 4.0 * pen_ven_acc + 4.0 * pen_vth_acc
        fit -= 0.85 * abs(summary["vis_delta_logit_th_en"])
    return float(fit)


# =============================================================================
# 1. Stage 4.0: Multimodal-Anchored Parent E LoRA (L24..39, Text + Visual Replay)
# =============================================================================

def train_parent_e_multimodal_lora(
    model,
    jsm,
    processor,
    enc_tr_vis: list[tuple[dict, Any]],
    val_batches,
    base_val_sum: dict,
    hf_sync: HFStageSync,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 1.2e-4,
    r: int = 16,
    alpha: float = 32.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.time()
    text_records = build_parent_e_text_dataset(seed=20261224)
    print(f"\n=== STAGE 4.0: Training Multimodal Parent E LoRA (r={r}, L24..39) on {len(text_records)} text + 3 receipt photos (8x replay) ===", flush=True)

    enc_text = encode_dataset(jsm, processor, text_records)
    pad_id = processor.tokenizer.pad_token_id

    # Pair visual records as [en_rec, th_rec] per photo (3 pairs -> 24 paired visual steps per epoch!)
    vis_pairs = [enc_tr_vis[i : i + 2] for i in range(0, len(enc_tr_vis), 2)]

    wrapped = attach_lora_top_layers(model, start_layer=24, end_layer=39, r=r, alpha=alpha)
    lora_params = []
    for _, _, _, lm in wrapped:
        lora_params.extend([lm.lora_A, lm.lora_B])
    print(f"[Parent E] Wrapped {len(wrapped)} linear layers ({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params)", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.015)
    n_text_batches = math.ceil(len(enc_text) / batch_size)
    n_vis_batches = len(vis_pairs) * 8  # 24 visual pair batches/epoch
    total_steps = max(1, math.ceil((n_text_batches + n_vis_batches) / grad_accum) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.10)

    best_val_fit = -1e9
    best_val_sum = None
    best_epoch = 0
    best_ab = {nm: (lm.lora_A.detach().cpu().clone(), lm.lora_B.detach().cpu().clone()) for nm, _, _, lm in wrapped}
    history = []

    rng = random.Random(20261224)
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        rng.shuffle(enc_text)

        # Build interleaved schedule of ("text", chunk) and ("vis", pair)
        work_items: list[tuple[str, list]] = []
        for i in range(0, len(enc_text), batch_size):
            work_items.append(("text", enc_text[i : i + batch_size]))
        for _ in range(8):
            for vp in vis_pairs:
                work_items.append(("vis", vp))
        rng.shuffle(work_items)

        opt.zero_grad(set_to_none=True)
        tot_loss, n_q, micro = 0.0, 0, 0

        with torch.enable_grad():
            for wi, (kind, chunk) in enumerate(work_items):
                recs_meta = [c[0] for c in chunk]
                enc_recs = [c[1] for c in chunk]
                batch = jsm.collate_records(enc_recs, pad_id, device)
                logits_list = model(batch)

                losses = []
                for meta, rec_logits, enc in zip(recs_meta, logits_list, enc_recs):
                    for q_logits, eq in zip(rec_logits, enc.questions):
                        gt_idx = eq.option_ids.index(meta["gt"][eq.question_id])
                        losses.append(F.cross_entropy(q_logits.float().unsqueeze(0), torch.tensor([gt_idx], device=device)))
                loss_ce = torch.stack(losses).mean()

                # Paired EN-TH visual logit alignment loss on valid_invoice!
                if kind == "vis" and len(logits_list) == 2:
                    en_vi = logits_list[0][0].float()
                    th_vi = logits_list[1][0].float()
                    dlogit = (th_vi[0] - th_vi[1]) - (en_vi[0] - en_vi[1])
                    loss = (loss_ce + 0.15 * (dlogit ** 2)) / grad_accum
                else:
                    loss = loss_ce / grad_accum

                loss.backward()
                tot_loss += float(loss_ce.item()) * len(losses)
                n_q += len(losses)
                micro += 1

                if micro % grad_accum == 0 or (wi + 1) == len(work_items):
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

        va_sum = eval_batches_full(model, val_batches)
        va_fit = compute_fitness_r4(va_sum, base_val_sum, include_visual=True)
        imp = va_fit > best_val_fit
        if imp:
            best_val_fit, best_val_sum, best_epoch = va_fit, va_sum, ep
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
            f"  [Parent E Ep {ep}/{epochs}] {rec['sec']:4.1f}s | tr_loss={rec['train_loss']:.4f} | "
            f"val_fit={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%} nll={va_sum['weak']['nll']:.3f}: "
            f"clk={va_sum['clock']['acc']:.0%} uni={va_sum['units']['acc']:.0%} law={va_sum['be_fy_law']['acc']:.0%} | "
            f"en={va_sum['guard_en']['acc']:.0%} th={va_sum['guard_th']['acc']:.0%} vis={va_sum['visual_all']['acc']:.0%} dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) "
            f"{'*BEST*' if imp else ''}",
            flush=True,
        )

    del opt, sched, lora_params
    deltas_e = detach_lora_and_extract_deltas(wrapped, best_ab, scale=alpha / float(r))
    gc.collect()
    torch.cuda.empty_cache()

    e_path = hf_sync.out_dir / "round4_parent_e_delta.safetensors"
    save_file(deltas_e, str(e_path))
    hf_sync.push_file(e_path, "round4_parent_e_delta.safetensors", f"Round 4 Multimodal Parent E LoRA delta (ep={best_epoch}, val_weak={best_val_sum['weak']['acc']:.1%})")

    report = {
        "best_epoch": best_epoch,
        "best_val_fit": best_val_fit,
        "best_val_summary": best_val_sum,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_tensors": len(deltas_e),
        "n_text_records": len(text_records),
        "n_visual_replay_steps_per_epoch": n_vis_batches,
        "history": history,
    }
    hf_sync.push_json(report, "round4_parent_e_metrics.json", f"Round 4 Parent E metrics (val_weak={best_val_sum['weak']['acc']:.1%})")
    return deltas_e, report


# =============================================================================
# 2. Pareto Crossover Delta Engine: Base = R2 + alpha_D * Delta_D + alpha_E * Delta_E + alpha_v7 * Delta_v7
# =============================================================================

def _layer_of(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return 30


def classify_d_gene(name: str) -> int:
    lyr = _layer_of(name)
    b = 0 if lyr <= 26 else (1 if lyr <= 33 else 2)
    return b if "shared_expert" in name else (3 + b)


def classify_e_gene(name: str) -> int:
    lyr = _layer_of(name)
    is_top = lyr >= 32
    if "shared_expert" in name:
        return 7 if is_top else 6
    return 9 if is_top else 8


class ParetoR4DeltaEngine:
    """Base = Round 2 Champion (= R3 - Delta_D); mixes Delta_D (R3), Delta_E (Parent E), and Wisp v7 shexp."""

    def __init__(
        self,
        model,
        deltas_d: dict[str, torch.Tensor],
        deltas_e: dict[str, torch.Tensor],
        act_gguf_path: Path,
        clef_idx_map: dict[str, str],
        device: torch.device,
    ) -> None:
        self.device = device
        self.params = dict(model.language_model.named_parameters())

        # Reconstruct Wisp v7 L36..39 shexp AlphaEdit using current lm_head u_ban
        v7_deltas: dict[str, torch.Tensor] = {}
        if act_gguf_path.exists():
            acts = read_gguf_tensors_f32(act_gguf_path)
            lm_f32 = self.params["lm_head.weight"].data.detach().float().cpu()
            w_norms = torch.linalg.norm(lm_f32, dim=1)
            big_m = w_norms > 3.0
            v_ban = lm_f32[big_m].mean(dim=0) if int(big_m.sum()) > 1000 else lm_f32.mean(dim=0)
            u_ban = (v_ban / torch.linalg.norm(v_ban)).numpy()
            del lm_f32
            for lyr, gamma, lam in [(36, 0.20, 40.0), (37, 0.22, 40.0), (38, 0.35, 80.0), (39, 0.65, 450.0)]:
                dw = solve_shexp_alphaedit_np(acts[f"K{lyr}_zp"], acts[f"K{lyr}_zr"], acts[f"K{lyr}_hn"], acts[f"K{lyr}_pr"], gamma, lam)
                pname = f"model.language_model.layers.{lyr}.mlp.shared_expert.down_proj.weight"
                d_mat = torch.from_numpy(np.outer(u_ban, dw)).to(torch.bfloat16)
                if pname in self.params and self.params[pname].shape == d_mat.shape:
                    v7_deltas[pname] = d_mat

        all_keys = sorted((set(deltas_d.keys()) | set(deltas_e.keys()) | set(v7_deltas.keys())) & set(self.params.keys()))
        self.entries = []
        for k in all_keys:
            p_ref = self.params[k]
            w_r3 = p_ref.data.detach().to(device=device, dtype=torch.bfloat16).clone()
            d_gpu = deltas_d[k].to(device=device, dtype=torch.bfloat16) if k in deltas_d else None
            e_gpu = deltas_e[k].to(device=device, dtype=torch.bfloat16) if k in deltas_e else None
            v_gpu = v7_deltas[k].to(device=device, dtype=torch.bfloat16) if k in v7_deltas else None
            # Base = Round 2 (= Round 3 - Delta_D)!
            w_r2 = (w_r3 - d_gpu) if d_gpu is not None else w_r3
            self.entries.append({
                "name": k,
                "param": p_ref,
                "base_r2": w_r2,
                "d_gene": classify_d_gene(k) if d_gpu is not None else None,
                "d_delta": d_gpu,
                "e_gene": classify_e_gene(k) if e_gpu is not None else None,
                "e_delta": e_gpu,
                "v7_delta": v_gpu,
                "shard": clef_idx_map.get(k),
            })
        print(f"[ParetoR4Engine] Loaded {len(self.entries)} tensors on {device} (Base=R2, +D=R3, +E=Multimodal, +v7)", flush=True)

    @torch.inference_mode()
    def apply_genes(self, genes: list[float] | np.ndarray) -> None:
        a_v7 = float(genes[10])
        for e in self.entries:
            p = e["param"].data
            p.copy_(e["base_r2"])
            if e["d_delta"] is not None:
                ad = float(genes[e["d_gene"]])
                if abs(ad) > 1e-6:
                    p.add_(e["d_delta"], alpha=ad)
            if e["e_delta"] is not None:
                ae = float(genes[e["e_gene"]])
                if abs(ae) > 1e-6:
                    p.add_(e["e_delta"], alpha=ae)
            if e["v7_delta"] is not None and abs(a_v7) > 1e-6:
                p.add_(e["v7_delta"], alpha=a_v7)

    def get_touched_shards(self) -> list[str]:
        return sorted({e["shard"] for e in self.entries if e["shard"]})


# =============================================================================
# 3. Stage 4.2: Tuned Cached Hidden-State joint_head Adam-ES (P=48, 60 Low-Rank + 40 Gentle Polish)
# =============================================================================

@torch.inference_mode()
def run_stage42_tuned_adam_es(
    model,
    cached_train: list[dict],
    cached_val: list[dict],
    base_train_sum: dict,
    base_val_sum: dict,
    hf_sync: HFStageSync,
    pop_size: int = 48,
    gens_lowrank: int = 60,
    gens_full: int = 40,
    rank: int = 16,
) -> dict[str, Any]:
    head = model.head
    out_w = model.language_model.get_output_embeddings().weight
    n_pairs = pop_size // 2

    s_va_0 = eval_cached_head(head, out_w, cached_val)
    fit_va_0 = compute_fitness_r4(s_va_0, base_val_sum, include_visual=True)
    print(
        f"\n[Stage 4.2 Tuned Adam-ES] Start | val_fit={fit_va_0:+.4f} | weak={s_va_0['weak']['acc']:.1%} "
        f"(nll={s_va_0['weak']['nll']:.3f}) | en={s_va_0['guard_en']['acc']:.0%} th={s_va_0['guard_th']['acc']:.0%} "
        f"| vis={s_va_0['visual_all']['acc']:.1%} dlogit={s_va_0['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    best_val_fit = fit_va_0
    best_val_sum = s_va_0
    best_step_label = "start_r3_head"
    history = []
    t_stage = time.time()
    beta1, beta2, eps_adam = 0.85, 0.98, 1e-8

    # Phase 4A: Low-Rank Adam-ES (60 gens, expanded from R3's 20 gens where it was still climbing!)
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
    sigma_a, lr_a_max = 0.045, 0.0015
    stall_a = 0
    print(f"[Stage 4.2A] Low-Rank Adam-ES (r={rank}, P={pop_size}, gens={gens_lowrank}) on {len(proj_targets)} projections", flush=True)

    for gen in range(1, gens_lowrank + 1):
        t0 = time.time()
        seeds = [8000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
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
                fval = compute_fitness_r4(sm, base_train_sum, include_visual=True)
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
            tr_fit = compute_fitness_r4(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness_r4(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit, best_val_sum = va_fit, va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"4A_gen{gen}"
                stall_a = 0
            else:
                stall_a += 4
            rec = {
                "phase": "4A", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4), "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4), "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4), "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            print(
                f"  [4A Gen {gen:2d}/{gens_lowrank}] {rec['sec']:5.2f}s | tr={tr_fit:+.4f} ({tr_sum['weak']['acc']:.1%}) | "
                f"val={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) {'*BEST*' if imp else ''}",
                flush=True,
            )
            if gen >= 24 and stall_a >= 24:
                print(f"  [Stage 4.2A] Early stop at gen {gen}", flush=True)
                break

    head.load_state_dict(best_state, strict=True)
    del w_curr, m_buf, v_buf
    gc.collect()

    # Phase 4B: Gentle Full-Matrix Adam-ES Polish (half sigma/lr of R3 so dlogit stays pinned near 0!)
    all_targets = [(nm, p) for nm, p in head.named_parameters() if p.numel() > 1]
    w_curr_b = {nm: p.data.detach().float().clone() for nm, p in all_targets}
    m_buf_b = {nm: torch.zeros_like(w_curr_b[nm]) for nm in w_curr_b}
    v_buf_b = {nm: torch.zeros_like(w_curr_b[nm]) for nm in w_curr_b}
    sigma_b, lr_b_max = 0.0010, 0.00025
    stall_b = 0
    print(f"[Stage 4.2B] Gentle Full-Matrix Adam-ES Polish (P={pop_size}, gens={gens_full}, sigma={sigma_b}) on {len(all_targets)} tensors", flush=True)

    for gen in range(1, gens_full + 1):
        t0 = time.time()
        seeds = [9000000 + gen * 10000 + k * 997 for k in range(n_pairs)]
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
                fval = compute_fitness_r4(sm, base_train_sum, include_visual=True)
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
            tr_fit = compute_fitness_r4(tr_sum, base_train_sum, include_visual=True)
            va_fit = compute_fitness_r4(va_sum, base_val_sum, include_visual=True)
            imp = va_fit > best_val_fit + 1e-4
            if imp:
                best_val_fit, best_val_sum = va_fit, va_sum
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                best_step_label = f"4B_gen{gen}"
                stall_b = 0
            else:
                stall_b += 4
            rec = {
                "phase": "4B", "gen": gen, "sec": round(time.time() - t0, 2),
                "train_fit": round(tr_fit, 4), "val_fit": round(va_fit, 4),
                "val_weak_acc": round(va_sum["weak"]["acc"], 4), "val_weak_nll": round(va_sum["weak"]["nll"], 4),
                "val_vis_acc": round(va_sum["visual_all"]["acc"], 4), "val_vis_dlogit": round(va_sum["vis_delta_logit_th_en"], 4),
                "val_en_acc": round(va_sum["guard_en"]["acc"], 4), "val_th_acc": round(va_sum["guard_th"]["acc"], 4),
                "improved": imp,
            }
            history.append(rec)
            print(
                f"  [4B Gen {gen:2d}/{gens_full}] {rec['sec']:5.2f}s | tr={tr_fit:+.4f} ({tr_sum['weak']['acc']:.1%}) | "
                f"val={va_fit:+.4f} (weak={va_sum['weak']['acc']:.1%}, nll={va_sum['weak']['nll']:.3f}, "
                f"vis={va_sum['visual_all']['acc']:.1%}, dlogit={va_sum['vis_delta_logit_th_en']:+.3f}) {'*BEST*' if imp else ''}",
                flush=True,
            )
            if gen >= 20 and stall_b >= 20:
                print(f"  [Stage 4.2B] Early stop at gen {gen}", flush=True)
                break

    head.load_state_dict(best_state, strict=True)
    head_path = hf_sync.out_dir / "joint_head.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in best_state.items()}, str(head_path))
    hf_sync.push_file(head_path, "joint_head.safetensors", f"Round 4 joint_head Adam-ES ({best_step_label}, val_weak={best_val_sum['weak']['acc']:.1%})")

    report = {
        "best_step": best_step_label,
        "start_val_fit": fit_va_0,
        "best_val_fit": best_val_fit,
        "elapsed_sec": round(time.time() - t_stage, 1),
        "start_val_summary": s_va_0,
        "best_val_summary": best_val_sum,
        "history": history,
    }
    hf_sync.push_json(report, "round4_stage2_results.json", f"Round 4 Stage 2 Adam-ES ({best_step_label}, val_weak={best_val_sum['weak']['acc']:.1%})")
    return report


# =============================================================================
# 4. Stage 4.3: Surgical Wisp v7 (4-Channel Script Guard) + v3.7 Anti-Loop on lm_head.weight
# =============================================================================

def _solve_dual_ridge_np(H_pos: np.ndarray, H_neg: np.ndarray, w_neg: float, lam: float) -> np.ndarray:
    sw = math.sqrt(w_neg)
    Hw = np.vstack([H_pos.astype(np.float64), sw * H_neg.astype(np.float64)])
    yw = np.concatenate([np.ones(len(H_pos), dtype=np.float64), np.zeros(len(H_neg), dtype=np.float64)])
    K = Hw @ Hw.T + lam * np.eye(len(Hw), dtype=np.float64)
    return (Hw.T @ np.linalg.solve(K, yw)).astype(np.float32)  # (D,)


def _is_han_or_cjk_punct(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2FA1F)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2E80 <= cp <= 0x2FFF)
        or (0x3000 <= cp <= 0x303F)
        or (0xFF01 <= cp <= 0xFF5E)
    )


def _is_kana_or_hangul(cp: int) -> bool:
    return (0x3040 <= cp <= 0x30FF) or (0xAC00 <= cp <= 0xD7AF)


@torch.inference_mode()
def apply_wisp_dual_mode_lm_head(
    model,
    processor,
    act_gguf_path: Path,
    v37_npz_path: Path | None,
    val_batches,
    base_val_sum: dict,
) -> dict[str, Any]:
    """Surgically patch lm_head.weight with Wisp v7 4-Channel Script Guard + v3.7 11-row Anti-Loop.
    Verified before & after on BOTH Unseen Val (/v1/systemone) and Dual-Mode Thai Generation!
    """
    print("\n=== STAGE 4.3: Surgical Wisp v7 + v3.7 Dual-Mode Patch on lm_head.weight ===", flush=True)
    tok = processor.tokenizer
    lm_w = model.language_model.lm_head.weight
    w_backup = lm_w.data.detach().clone()

    va_before = eval_batches_full(model, val_batches)
    dual_before = check_dual_mode_generation(model, processor, "Before-Wisp-lm_head")

    V, D = lm_w.shape
    w_f32 = lm_w.data.detach().float().cpu()
    w_norms = torch.linalg.norm(w_f32, dim=1)

    # Identify pure-Han tokens & bare-EN glue tokens directly via tokenizer decode
    m_han = torch.zeros(V, dtype=torch.float32)
    m_en_glue = torch.zeros(V, dtype=torch.float32)
    m_cyr = torch.zeros(V, dtype=torch.float32)
    special_ids = set(getattr(tok, "all_special_ids", []) or [])

    for tid in range(min(V, 248044)):
        if tid in special_ids:
            continue
        try:
            s = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if not s:
            continue
        has_han = any(_is_han_or_cjk_punct(ord(c)) for c in s)
        has_kh = any(_is_kana_or_hangul(ord(c)) for c in s)
        has_cyr = any(0x0400 <= ord(c) <= 0x04FF for c in s)
        if has_han and not has_kh:
            m_han[tid] = 1.0
        elif has_cyr:
            m_cyr[tid] = 1.0
        elif len(s) >= 2 and s.isascii() and s.isalpha() and s[1:].islower():
            # Bare ASCII English token with NO leading space (glued-EN guard!)
            m_en_glue[tid] = -3.5 if s[0].isupper() else -2.0

    print(f"  [Wisp lm_head] Masks: han={int(m_han.sum())}, cyr={int(m_cyr.sum())}, en_glue={int((m_en_glue != 0).sum())}", flush=True)

    # Solve Wisp v7 4-Channel Dual-Ridge vectors from shexp_optB_v7_act.gguf
    acts = read_gguf_tensors_f32(act_gguf_path)
    lam_lm = 10000.0
    RN_zp, RN_zr, RN_cp = acts["RN_zp"], acts["RN_zr"], acts["RN_cp"]
    RN_hn, RN_pr, RN_th, RN_en = acts["RN_hn"], acts["RN_pr"], acts["RN_th"], acts["RN_en"]

    a_zp = _solve_dual_ridge_np(RN_zp, np.vstack([RN_hn, RN_zr, RN_cp, RN_pr]), 2.0, lam_lm)
    a_zr = _solve_dual_ridge_np(RN_zr, np.vstack([RN_hn, RN_pr]), 3.5, lam_lm)
    a_cp = _solve_dual_ridge_np(RN_cp, np.vstack([RN_hn, RN_pr]), 3.5, lam_lm)
    a_th = _solve_dual_ridge_np(RN_th, RN_en, 3.0, lam_lm)

    # Compute exact Qwen4 v_ban suppression direction (mean of Han rows)
    # Using Thai-only suppression vector (-a_th) directly on Han & Cyrillic rows + selective copy_entity boost!
    # Check both classic v_ban (if norm>3 cluster exists) and clean contrastive Thai suppression
    big_m = (w_norms > 3.0)
    print(f"  [Wisp lm_head] Rows with ||w|| > 3.0: {int(big_m.sum())}", flush=True)

    # Build clean surgical Rank-4 delta on ONLY Han / Cyrillic / bare-EN-glue rows (0 Thai & 0 spaced-EN rows touched!)
    # That guarantees ZERO impact on Thai/EN option tokens in JointSchemaHead!
    # On pure-Han rows: strongly suppress along a_th (-18.0 * a_th) while boosting along explicit zh_prompt / zh_req / copy_entity!
    a_comb_han = torch.from_numpy(
        -22.0 * a_th + 46.0 * a_zp + 48.0 * a_zr + 68.0 * a_cp
    )  # (D,)
    a_cyr_sup = torch.from_numpy(-14.0 * a_th)
    a_en_sup = torch.from_numpy(a_th)

    delta_lm = (
        torch.outer(m_han, a_comb_han)
        + torch.outer(m_cyr, a_cyr_sup)
        + torch.outer(m_en_glue, a_en_sup)
    )

    # Add Wisp v3.7 11-row Anti-Spiral Loop-Breaker if npz is provided
    n_v37_rows = 0
    if v37_npz_path is not None and v37_npz_path.exists():
        npz = np.load(v37_npz_path)
        if "a_spiral" in npz and "end_think_id" in npz and "spiral_ids" in npz:
            d_vec = torch.from_numpy(npz["a_spiral"].astype(np.float32).reshape(-1))
            etid = int(np.asarray(npz["end_think_id"]).item())
            if 0 <= etid < V:
                delta_lm[etid] += 9.0 * d_vec
                n_v37_rows += 1
            for sid in np.asarray(npz["spiral_ids"]).reshape(-1).tolist():
                if 0 <= int(sid) < V:
                    delta_lm[int(sid)] += -2.0 * d_vec
                    n_v37_rows += 1
        print(f"  [Wisp lm_head] Added v3.7 anti-spiral loop-breaker on {n_v37_rows} rows", flush=True)

    # Apply to lm_head.weight on GPU
    lm_w.data.copy_((w_f32 + delta_lm).to(device=lm_w.device, dtype=lm_w.dtype))
    del w_f32, delta_lm
    gc.collect()

    va_after = eval_batches_full(model, val_batches)
    dual_after = check_dual_mode_generation(model, processor, "After-Wisp-lm_head")

    leaks_before = sum(int(r["has_cyrillic"] or r["has_han"]) for r in dual_before[:3])
    leaks_after = sum(int(r["has_cyrillic"] or r["has_han"]) for r in dual_after[:3])
    entity_ok = bool(dual_after[3]["has_han"])
    val_drop = va_before["weak"]["acc"] - va_after["weak"]["acc"]
    vis_drop = va_before["visual_all"]["acc"] - va_after["visual_all"]["acc"]
    print(
        f"  [Wisp lm_head Verify] Dual-Mode leaks: {leaks_before}/3 -> {leaks_after}/3 (entity_copy={entity_ok}) | "
        f"Val weak: {va_before['weak']['acc']:.1%} -> {va_after['weak']['acc']:.1%} | "
        f"Val vis: {va_before['visual_all']['acc']:.1%} -> {va_after['visual_all']['acc']:.1%}",
        flush=True,
    )

    kept = (leaks_after <= leaks_before) and (val_drop <= 0.01) and (vis_drop <= 0.01)
    if not kept:
        print("  [Wisp lm_head] Reverting because Val regressed or leaks did not improve!", flush=True)
        lm_w.data.copy_(w_backup)
    del w_backup
    return {
        "applied": kept,
        "leaks_before": leaks_before,
        "leaks_after": leaks_after,
        "entity_preserved": entity_ok,
        "v37_antiloop_rows": n_v37_rows,
        "val_weak_before": va_before["weak"]["acc"],
        "val_weak_after": va_after["weak"]["acc"],
        "val_vis_before": va_before["visual_all"]["acc"],
        "val_vis_after": va_after["visual_all"]["acc"],
    }


# =============================================================================
# 5. Main Round 4 Orchestrator
# =============================================================================

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="centillex/Clef-2-TH-Bred")
    ap.add_argument("--receipts-dir", default="/workspace/clef2_th_breed/receipts")
    ap.add_argument("--work-dir", default="/workspace/breed_out_r4")
    ap.add_argument("--v37-npz", default="/workspace/clef2_th_breed/v37_antiloop.npz")
    ap.add_argument("--parent-e-epochs", type=int, default=3)
    ap.add_argument("--ga-pop", type=int, default=40)
    ap.add_argument("--ga-gens", type=int, default=8)
    ap.add_argument("--es2-pop", type=int, default=48)
    ap.add_argument("--es2-lowrank-gens", type=int, default=60)
    ap.add_argument("--es2-full-gens", type=int, default=40)
    ap.add_argument("--push-modified-shards", action="store_true", default=True)
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.work_dir)
    hf_sync = HFStageSync(args.repo_id, out_dir, enabled=True)

    here = Path(__file__).parent
    for fname, repo_path in [
        ("synthetic_r4_multimodal.py", "code/synthetic_r4_multimodal.py"),
        ("breed_clef2_round4.py", "code/breed_clef2_round4.py"),
    ]:
        p = here / fname
        if p.exists():
            hf_sync.push_file(p, repo_path, f"Upload {repo_path}")

    # 1. Download base Cloudflare/clef-2 + Round 3 Champion + Parent D delta + Wisp v7 act
    print("\n=== Step 1: Downloading Base Clef-2 + Round 3 Champion + Parent D Delta ===", flush=True)
    t0 = time.time()
    clef_dir = Path(snapshot_download("Cloudflare/clef-2"))
    act_gguf = Path(hf_hub_download("centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp", "shexp_optB_v7_act.gguf"))
    r3_dir = Path(snapshot_download(
        args.repo_id,
        allow_patterns=["modified_shards/*.safetensors", "joint_head.safetensors", "round3_parent_d_delta.safetensors", "*.json"],
    ))
    print(f"[Download] Done in {time.time()-t0:.1f}s", flush=True)

    base_json = json.loads((r3_dir / "baseline_clef2.json").read_text())
    r1_json = json.loads((r3_dir / "stage3_sealed_report.json").read_text())
    r2_json = json.loads((r3_dir / "round2_stage3_sealed_report.json").read_text())
    r3_json = json.loads((r3_dir / "round3_stage3_sealed_report.json").read_text())
    base_tr_all = base_json["train"]
    base_va_all = base_json["val"]
    base_ts_all = base_json["sealed_test"]
    base_dual = base_json["dual_mode"]

    # 2. Load Cloudflare/clef-2 and overlay Round 3 Champion shards + joint_head!
    print("\n=== Step 2: Loading Round 3 Champion onto H200 ===", flush=True)
    jsm = load_clef2_module(clef_dir)
    device = torch.device("cuda:0")
    model, processor = jsm.load_release_model(clef_dir, device=device, dtype=torch.bfloat16, offload_ngram_to_cpu=True)
    pad_id = processor.tokenizer.pad_token_id
    clef_idx_map = json.loads((clef_dir / "model.safetensors.index.json").read_text())["weight_map"]

    lm_params = dict(model.language_model.named_parameters())
    n_ov = 0
    for shard_p in sorted((r3_dir / "modified_shards").glob("*.safetensors")):
        sd = load_file(shard_p, device="cpu")
        for k, v in sd.items():
            if k in lm_params and lm_params[k].shape == v.shape:
                lm_params[k].data.copy_(v.to(device=lm_params[k].device, dtype=lm_params[k].dtype))
                n_ov += 1
        del sd
    model.head.load_state_dict(load_file(r3_dir / "joint_head.safetensors", device=str(device)), strict=True)
    gc.collect()
    print(f"[Round 3 Start] Overlaid {n_ov} tensors + Round 3 joint_head.safetensors", flush=True)

    # 3. Pre-encode splits
    tr_vis, va_vis, ts_vis = build_visual_splits(args.receipts_dir)
    s42_train_txt = build_stage42_cached_text_pool(seed=20261225)

    enc_tr_txt = encode_dataset(jsm, processor, TRAIN_TEXT)
    enc_s42_txt = encode_dataset(jsm, processor, s42_train_txt)
    enc_canary = [x for x in enc_tr_txt if x[0]["canary"]]
    enc_va_txt = encode_dataset(jsm, processor, VAL_TEXT)
    enc_ts_txt = encode_dataset(jsm, processor, SEALED_TEST_TEXT)
    enc_tr_vis = encode_dataset(jsm, processor, tr_vis)
    enc_va_vis = encode_dataset(jsm, processor, va_vis)
    enc_ts_vis = encode_dataset(jsm, processor, ts_vis)

    b_canary = make_batches(jsm, enc_canary, pad_id, device, batch_size=16)
    b_tr_txt = make_batches(jsm, enc_tr_txt, pad_id, device, batch_size=16)
    b_s42_txt = make_batches(jsm, enc_s42_txt, pad_id, device, batch_size=16)
    b_va_txt = make_batches(jsm, enc_va_txt, pad_id, device, batch_size=16)
    b_ts_txt = make_batches(jsm, enc_ts_txt, pad_id, device, batch_size=16)
    b_tr_vis = make_batches(jsm, enc_tr_vis, pad_id, device, batch_size=2)
    b_va_vis = make_batches(jsm, enc_va_vis, pad_id, device, batch_size=2)
    b_ts_vis = make_batches(jsm, enc_ts_vis, pad_id, device, batch_size=2)

    r3_val_check = eval_batches_full(model, b_va_txt + b_va_vis)
    r3_val_fit = compute_fitness_r4(r3_val_check, base_va_all, include_visual=True)
    r3_canary_check = eval_batches_full(model, b_canary)
    print(
        f"[Verify Round 3 Start] Val weak={r3_val_check['weak']['acc']:.1%} (nll={r3_val_check['weak']['nll']:.3f}) | "
        f"en={r3_val_check['guard_en']['acc']:.0%} th={r3_val_check['guard_th']['acc']:.0%} "
        f"vis={r3_val_check['visual_all']['acc']:.0%} dlogit={r3_val_check['vis_delta_logit_th_en']:+.3f} | fit={r3_val_fit:+.4f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 4.0: Train Multimodal-Anchored Parent E LoRA (L24..39)
    # =========================================================================
    deltas_e, pe_report = train_parent_e_multimodal_lora(
        model=model,
        jsm=jsm,
        processor=processor,
        enc_tr_vis=enc_tr_vis,
        val_batches=b_va_txt + b_va_vis,
        base_val_sum=base_va_all,
        hf_sync=hf_sync,
        device=device,
        epochs=args.parent_e_epochs,
        batch_size=8,
        grad_accum=2,
        lr=1.2e-4,
        r=16,
        alpha=32.0,
    )

    # =========================================================================
    # STAGE 4.1: Pareto Crossover GA (R2 x R3 x Parent E x Wisp v7, P=40)
    # =========================================================================
    print(f"\n=== STAGE 4.1: Pareto Crossover GA (R2 x R3 x Parent E x v7, P={args.ga_pop}, gens={args.ga_gens}) ===", flush=True)
    t_ga = time.time()
    deltas_d = load_file(r3_dir / "round3_parent_d_delta.safetensors", device="cpu")
    engine = ParetoR4DeltaEngine(model, deltas_d, deltas_e, act_gguf, clef_idx_map, device)
    del deltas_d, deltas_e
    gc.collect()

    rng = np.random.default_rng(20261226)
    seeds_init = [
        [0.0]*11,                                                    # exact Round 2 Champion
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # exact Round 3 Champion
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],     # R3 + full Parent E
        [1.0, 1.0, 0.7, 1.0, 1.0, 0.7, 1.0, 1.0, 1.0, 1.0, 0.5],     # tapered top D + full E + v7
        [0.8, 0.9, 0.6, 0.8, 0.9, 0.6, 1.0, 0.8, 1.0, 0.8, 0.4],     # balanced Pareto D + E + v7
        [0.5, 0.7, 0.5, 0.5, 0.7, 0.5, 1.0, 1.0, 1.0, 1.0, 0.3],     # R2-leaning + full E
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5],     # R3 + 0.5 E + v7
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.5],     # R2 + full E + v7
    ]
    pop: list[np.ndarray] = [np.array(g, dtype=np.float64) for g in seeds_init]
    while len(pop) < args.ga_pop:
        if len(pop) < args.ga_pop // 2:
            bg = pop[len(pop) % len(seeds_init)]
            child = np.clip(bg + rng.normal(0.0, 0.20, size=11), -0.15, 1.45)
        else:
            child = rng.uniform(0.0, 1.25, size=11)
        pop.append(child)

    best_ga_genes = np.array(seeds_init[1], dtype=np.float64)  # start at R3
    best_ga_val_fit = r3_val_fit
    best_ga_val_sum = r3_val_check
    ga_history = []
    stall_ga = 0

    for gen in range(1, args.ga_gens + 1):
        t0 = time.time()
        canary_scores = []
        for idx, gvec in enumerate(pop):
            engine.apply_genes(gvec)
            cs = eval_batches_full(model, b_canary)
            cf = compute_fitness_r4(cs, r3_canary_check)
            canary_scores.append((idx, cf))
        canary_sorted = sorted(canary_scores, key=lambda x: x[1], reverse=True)
        n_keep = max(20, int(len(pop) * 0.60))
        keep_idxs = {idx for idx, _ in canary_sorted[:n_keep]}

        train_scored = []
        for idx, cf in canary_scores:
            if idx in keep_idxs:
                engine.apply_genes(pop[idx])
                ts = eval_batches_full(model, b_tr_txt)
                tf = compute_fitness_r4(ts, base_tr_all)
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
            vf = compute_fitness_r4(vs, base_va_all, include_visual=True)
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
            f"  [R4-GA Gen {gen:2d}/{args.ga_gens}] {rec['sec']:4.1f}s | tr={rec['best_train_fit']:+.4f} ({rec['best_train_acc']:.1%}) | "
            f"val={rec['top_val_fit']:+.4f} (weak={rec['top_val_weak_acc']:.1%} nll={rec['top_val_weak_nll']:.3f}: "
            f"clk={rec['top_val_clk']:.0%} uni={rec['top_val_uni']:.0%} law={rec['top_val_law']:.0%} | "
            f"en={rec['top_val_en']:.0%} th={rec['top_val_th']:.0%} vis={rec['top_val_vis']:.0%} dlogit={rec['top_val_dlogit']:+.3f}) "
            f"{'*BEST*' if improved else ''}",
            flush=True,
        )
        if gen >= 4 and stall_ga >= 3:
            print(f"  [Stage 4.1] Early stop at gen {gen} (Val stalled {stall_ga} gens)", flush=True)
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
            blend_w = rng.uniform(-0.15, 1.15, size=11)
            child = blend_w * p1 + (1.0 - blend_w) * p2
            mask = rng.random(11) < 0.45
            child = np.clip(child + mask * rng.normal(0.0, mut_sigma, size=11), -0.20, 1.50)
            next_pop.append(child)
        pop = next_pop

    engine.apply_genes(best_ga_genes)
    touched_shards = sorted(set(CHANGED_SHARDS) | set(engine.get_touched_shards()))
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    s41_report = {
        "best_genes": {gn: round(float(best_ga_genes[i]), 5) for i, gn in enumerate(R4_GENE_NAMES)},
        "best_genes_vec": [round(float(x), 5) for x in best_ga_genes],
        "start_r3_val_fit": r3_val_fit,
        "best_val_fit": best_ga_val_fit,
        "best_val_summary": best_ga_val_sum,
        "touched_shards": touched_shards,
        "elapsed_sec": round(time.time() - t_ga, 1),
        "history": ga_history,
    }
    print("[Stage 4.1 Best R4 Genes]", s41_report["best_genes"], flush=True)
    hf_sync.push_json(s41_report, "round4_stage1_ga_results.json", f"Round 4 Stage 1 Pareto GA (val_weak={best_ga_val_sum['weak']['acc']:.1%})")

    # =========================================================================
    # STAGE 4.2: Tuned Cached Hidden-State joint_head Adam-ES (P=48, 60+40 gens)
    # =========================================================================
    print("\n=== STAGE 4.2: Caching 160-Text + 6-Visual Hidden States ===", flush=True)
    t_c = time.time()
    cached_train = cache_backbone_hidden(model, b_s42_txt + b_tr_vis)
    cached_val = cache_backbone_hidden(model, b_va_txt + b_va_vis)
    print(f"[Stage 4.2] Cached {len(cached_train)} train + {len(cached_val)} val batches in {time.time()-t_c:.1f}s", flush=True)

    tr_base_s42 = eval_cached_head(model.head, model.language_model.get_output_embeddings().weight, cached_train)
    s42_report = run_stage42_tuned_adam_es(
        model=model,
        cached_train=cached_train,
        cached_val=cached_val,
        base_train_sum=tr_base_s42,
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
    # STAGE 4.3: Surgical Wisp v7 + v3.7 Dual-Mode Patch on lm_head.weight
    # =========================================================================
    v37_p = Path(args.v37_npz) if args.v37_npz else None
    wisp_lm_report = apply_wisp_dual_mode_lm_head(
        model=model,
        processor=processor,
        act_gguf_path=act_gguf,
        v37_npz_path=v37_p,
        val_batches=b_va_txt + b_va_vis,
        base_val_sum=base_va_all,
    )
    hf_sync.push_json(wisp_lm_report, "round4_stage3_wisp_lm_report.json", f"Round 4 Wisp Dual-Mode lm_head patch (leaks={wisp_lm_report['leaks_after']}/3)")

    # =========================================================================
    # STAGE 4.4: SEALED FINAL EXAM (Baseline -> R1 -> R2 -> R3 -> R4!)
    # =========================================================================
    print("\n=== STAGE 4.4: SEALED FINAL EXAM (Base -> R1 -> R2 -> R3 -> R4) ===", flush=True)
    bred_r4_ts = eval_batches_full(model, b_ts_txt + b_ts_vis)
    bred_r4_dual = check_dual_mode_generation(model, processor, "Round4-Final")

    r1_ts = r1_json["sealed_bred"]
    r2_ts = r2_json["sealed_round2"]
    r3_ts = r3_json["sealed_round3"]
    print("\n========= SEALED TEST: Base -> R1 -> R2 -> R3 -> R4 =========", flush=True)
    for k in ("weak", "clock", "units", "be_fy_law", "guard_en", "guard_th", "visual_en", "visual_th", "visual_all"):
        b, r1, r2, r3, r4 = base_ts_all[k], r1_ts[k], r2_ts[k], r3_ts[k], bred_r4_ts[k]
        print(
            f"  {k:11s} | Base {b['acc']*100:5.1f}% -> R2 {r2['acc']*100:5.1f}% -> R3 {r3['acc']*100:5.1f}% -> "
            f"R4 {r4['acc']*100:5.1f}% (nll={r4['nll']:.3f}) | vsBase={(r4['acc']-b['acc'])*100:+5.1f}%",
            flush=True,
        )
    print(
        f"  {'vis_dlogit':11s} | Base {base_ts_all['vis_delta_logit_th_en']:+.3f} -> R2 {r2_ts['vis_delta_logit_th_en']:+.3f} "
        f"-> R3 {r3_ts['vis_delta_logit_th_en']:+.3f} -> R4 {bred_r4_ts['vis_delta_logit_th_en']:+.3f}",
        flush=True,
    )

    final_r4 = {
        "round": 4,
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "lineage": {
            "base_r2": "centillex/Clef-2-TH-Bred (Round 2 Champion)",
            "branch_r3": "Round 3 Parent D (L20..39)",
            "parent_e": "Multimodal-Anchored Specialist Rank-16 LoRA L24..39 (540 hard text + 3 receipt photos EN/TH 8x replay)",
            "wisp_dual_mode": wisp_lm_report,
        },
        "ga_pop": args.ga_pop,
        "es_pop": args.es2_pop,
        "stage41_best_genes": s41_report["best_genes"],
        "stage42_best_step": s42_report["best_step"],
        "sealed_baseline": base_ts_all,
        "sealed_round1": r1_ts,
        "sealed_round2": r2_ts,
        "sealed_round3": r3_ts,
        "sealed_round4": bred_r4_ts,
        "dual_mode_baseline": base_dual,
        "dual_mode_round4": bred_r4_dual,
    }
    hf_sync.push_json(final_r4, "round4_stage4_sealed_report.json", f"Round 4 Sealed Final Exam (weak={bred_r4_ts['weak']['acc']:.1%}, vis={bred_r4_ts['visual_all']['acc']:.1%})")

    # Build Complete 4-Round Experiment Logbook README.md preserving Rounds 1, 2, 3 & 4!
    s0_r1 = json.loads((r3_dir / "stage0_results.json").read_text())
    s1a_r1 = json.loads((r3_dir / "stage1a_results.json").read_text())
    s2_r1 = json.loads((r3_dir / "stage2_results.json").read_text())
    pc_r2 = json.loads((r3_dir / "round2_parent_c_metrics.json").read_text())
    ga_r2 = json.loads((r3_dir / "round2_stage1_ga_results.json").read_text())
    s2_r2 = json.loads((r3_dir / "round2_stage2_results.json").read_text())
    pd_r3 = json.loads((r3_dir / "round3_parent_d_metrics.json").read_text())
    ga_r3 = json.loads((r3_dir / "round3_stage1_ga_results.json").read_text())
    s2_r3 = json.loads((r3_dir / "round3_stage2_results.json").read_text())
    s0_best = s0_r1["results"][0]
    pc_val, ga2_val = pc_r2["best_val_summary"], ga_r2["best_val_summary"]
    pd_val, ga3_val, s32_val = pd_r3["best_val_summary"], ga_r3["best_val_summary"], s2_r3["best_val_summary"]
    pe_val, ga4_val, s42_val = pe_report["best_val_summary"], s41_report["best_val_summary"], s42_report["best_val_summary"]

    r4_leaks = sum(int(r["has_cyrillic"] or r["has_han"]) for r in bred_r4_dual[:3])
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

# Clef-2-TH-Bred — Evolutionary Model Breeding Logbook (Rounds 1–4)

![Clef-2-TH-Bred Da Vinci Codex Family Tree & Evolutionary Selection](./assets/clef2_th_davinci_codex.png)

Systematic Weight-Space Breeding, Genetic Algorithms (`P = 40`), Antithetic Adam-ES (`P = 48`), and Surgical Wisp Script Guarding to build a Thai-sovereign release of [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) — evaluated on the **exact same strictly disjoint Sealed Unseen Test set** (`0%` overlap verified across all 4 rounds).

---

## Overall Sealed Unseen Test Progression (Baseline → Round 1 → Round 2 → Round 3 → Round 4)

| Category (Sealed Unseen Test) | Baseline `Clef-2` | Round 1 | Round 2 | Round 3 | **Round 4 (Pareto + Wisp)** | Gain vs Base |
|---|---:|---:|---:|---:|---:|---:|
| **Thai Weak Overall (48)** | {base_ts_all['weak']['acc']*100:.1f}% ({base_ts_all['weak']['nll']:.3f}) | {r1_ts['weak']['acc']*100:.1f}% ({r1_ts['weak']['nll']:.3f}) | {r2_ts['weak']['acc']*100:.1f}% ({r2_ts['weak']['nll']:.3f}) | {r3_ts['weak']['acc']*100:.1f}% ({r3_ts['weak']['nll']:.3f}) | **{bred_r4_ts['weak']['acc']*100:.1f}% ({bred_r4_ts['weak']['nll']:.3f})** | **{(bred_r4_ts['weak']['acc']-base_ts_all['weak']['acc'])*100:+.1f}%** |
| ├ Thai 6-Hour Clock (16) | {base_ts_all['clock']['acc']*100:.1f}% ({base_ts_all['clock']['nll']:.3f}) | {r1_ts['clock']['acc']*100:.1f}% ({r1_ts['clock']['nll']:.3f}) | {r2_ts['clock']['acc']*100:.1f}% ({r2_ts['clock']['nll']:.3f}) | {r3_ts['clock']['acc']*100:.1f}% ({r3_ts['clock']['nll']:.3f}) | **{bred_r4_ts['clock']['acc']*100:.1f}% ({bred_r4_ts['clock']['nll']:.3f})** | **{(bred_r4_ts['clock']['acc']-base_ts_all['clock']['acc'])*100:+.1f}%** |
| ├ Thai Traditional Units (16) | {base_ts_all['units']['acc']*100:.1f}% ({base_ts_all['units']['nll']:.3f}) | {r1_ts['units']['acc']*100:.1f}% ({r1_ts['units']['nll']:.3f}) | {r2_ts['units']['acc']*100:.1f}% ({r2_ts['units']['nll']:.3f}) | {r3_ts['units']['acc']*100:.1f}% ({r3_ts['units']['nll']:.3f}) | **{bred_r4_ts['units']['acc']*100:.1f}% ({bred_r4_ts['units']['nll']:.3f})** | **{(bred_r4_ts['units']['acc']-base_ts_all['units']['acc'])*100:+.1f}%** |
| └ BE Age / Fiscal Year / §118 (16) | {base_ts_all['be_fy_law']['acc']*100:.1f}% ({base_ts_all['be_fy_law']['nll']:.3f}) | {r1_ts['be_fy_law']['acc']*100:.1f}% ({r1_ts['be_fy_law']['nll']:.3f}) | {r2_ts['be_fy_law']['acc']*100:.1f}% ({r2_ts['be_fy_law']['nll']:.3f}) | {r3_ts['be_fy_law']['acc']*100:.1f}% ({r3_ts['be_fy_law']['nll']:.3f}) | **{bred_r4_ts['be_fy_law']['acc']*100:.1f}% ({bred_r4_ts['be_fy_law']['nll']:.3f})** | **{(bred_r4_ts['be_fy_law']['acc']-base_ts_all['be_fy_law']['acc'])*100:+.1f}%** |
| **English SystemOne Guard (8)** | {base_ts_all['guard_en']['acc']*100:.1f}% | {r1_ts['guard_en']['acc']*100:.1f}% | {r2_ts['guard_en']['acc']*100:.1f}% | {r3_ts['guard_en']['acc']*100:.1f}% | **{bred_r4_ts['guard_en']['acc']*100:.1f}% ({bred_r4_ts['guard_en']['nll']:.3f})** | **{(bred_r4_ts['guard_en']['acc']-base_ts_all['guard_en']['acc'])*100:+.1f}%** |
| **Thai Strong Guard (8)** | {base_ts_all['guard_th']['acc']*100:.1f}% | {r1_ts['guard_th']['acc']*100:.1f}% | {r2_ts['guard_th']['acc']*100:.1f}% | {r3_ts['guard_th']['acc']*100:.1f}% | **{bred_r4_ts['guard_th']['acc']*100:.1f}% ({bred_r4_ts['guard_th']['nll']:.3f})** | **{(bred_r4_ts['guard_th']['acc']-base_ts_all['guard_th']['acc'])*100:+.1f}%** |
| **Unseen Receipt Photos EN+TH (32)** | {base_ts_all['visual_all']['acc']*100:.1f}% | {r1_ts['visual_all']['acc']*100:.1f}% | {r2_ts['visual_all']['acc']*100:.1f}% | {r3_ts['visual_all']['acc']*100:.1f}% | **{bred_r4_ts['visual_all']['acc']*100:.1f}% ({bred_r4_ts['visual_all']['nll']:.3f})** | **{(bred_r4_ts['visual_all']['acc']-base_ts_all['visual_all']['acc'])*100:+.1f}%** |
| **Visual EN–TH `Δlogit` Bias** | `{base_ts_all['vis_delta_logit_th_en']:+.3f}` | `{r1_ts['vis_delta_logit_th_en']:+.3f}` | `{r2_ts['vis_delta_logit_th_en']:+.3f}` | `{r3_ts['vis_delta_logit_th_en']:+.3f}` | **`{bred_r4_ts['vis_delta_logit_th_en']:+.3f}`** | — |
| **Dual-Mode Stray Han/Cyrillic** | `1 / 3` | `0 / 3` | `0 / 3` | `3 / 3` | **`{r4_leaks} / 3`** (Entity `{bred_r4_dual[3]['has_han']}`) | — |

---

## Round 1 — 2-Parent GA + MERGEvolve ES (`Cloudflare/clef-2` + `OpenThai2.2-Wisp`)
- `OpenThai2.2` modifies only **251 non-zero tensors (`3.83 GB`)** in dense `shared_expert + attn + lm_head` (0 MoE experts).
- **Stage 0 (`{s0_best['name']}`):** Val Weak `{s0_best['val_weak_acc']*100:.1f}%` → **Stage 1A GA (`P=40`, Gen 2):** Val Weak `{s1a_r1['best_val_summary']['weak']['acc']*100:.1f}%` → **Stage 2 Cached ES (`P=48`, 100 gens):** Sealed NLL `2.200 → 1.632 (-0.568)`, Dual-Mode `0/3` leaks.

## Round 2 — 3-Parent GA + Cached `joint_head` Adam-ES (`+ Parent C: Thai-Rules LoRA L24..39`)
- **Stage 2.0 (Parent C, 582 synthetic rules):** Val Weak `{pc_val['weak']['acc']*100:.1f}%` (Vis dipped to `96%`).
- **Stage 2.1 (3-Parent GA `P=40`):** Beat pure LoRA on Gen 1 (`L24–31 1.07×`, `L32–39 0.71×`, `v7 +0.32×`), recovering Vis `100%`.
- **Stage 2.2 (Cached Adam-ES `P=48`, `2B_gen15`):** Val `Δlogit +0.002` → **Sealed Weak `79.2%` (`NLL 0.484`)**, EN `100%`, Vis `96.9%`, Dual-Mode `0/3` leaks.

## Round 3 — AC/DC Self-Breeding (`Round 2` + `Parent D Hard-Case LoRA L20..39` + `GA P=40` + `Rich Cached Adam-ES P=48`)
- **Stage 3.0 (Parent D, 552 hard cases):** Val Weak `{pd_val['weak']['acc']*100:.1f}%` (`NLL {pd_val['weak']['nll']:.3f}`).
- **Stage 3.1 (GA `P=40`):** Val Weak `{ga3_val['weak']['acc']*100:.1f}%` (`NLL {ga3_val['weak']['nll']:.3f}`).
- **Stage 3.2 (Rich Cached Adam-ES `P=48`, 248+6 cached, `{s2_r3['best_step']}`):** **Sealed Weak jumped `79.2% → 89.6%` (`NLL 0.203`)** (Clock `87.5%`, Units `87.5%`, BE/§118 `93.8%`, EN `100%`), with minor trade-offs (`Visual EN` dipped 1 case to `93.8%`, Dual-Mode leaked Han `3/3`).

## Round 4 — Pareto-Optimal Release Breed (`R2 × R3 × Multimodal Parent E` + Tuned Adam-ES + Wisp Dual-Mode `lm_head`)
- **Stage 4.0 (Parent E, Multimodal-Anchored LoRA `L24..39`):** Trained on `540` hard text cases (heavy triple-negation/counterfactual Thai guards + precision clock/units/BE) interleaved with **8× Visual Receipt Replay** (`receipt_00..02` EN+TH with paired logit-alignment loss) → Best ep `{pe_report['best_epoch']}`: Val Weak **`{pe_val['weak']['acc']*100:.1f}%`** (`NLL {pe_val['weak']['nll']:.3f}`), TH Guard `{pe_val['guard_th']['acc']*100:.0f}%`, Vis **`{pe_val['visual_all']['acc']*100:.0f}%`**, `Δlogit {pe_val['vis_delta_logit_th_en']:+.3f}`.
- **Stage 4.1 (Pareto Crossover GA `P={args.ga_pop}`):** Crossed `R2 × R3 × Parent E × Wisp v7` → Val Weak **`{ga4_val['weak']['acc']*100:.1f}%`** (`NLL {ga4_val['weak']['nll']:.3f}`), EN `{ga4_val['guard_en']['acc']*100:.0f}%`, TH `{ga4_val['guard_th']['acc']*100:.0f}%`, Vis **`{ga4_val['visual_all']['acc']*100:.0f}%`**, `Δlogit {ga4_val['vis_delta_logit_th_en']:+.3f}`.
- **Stage 4.2 (Tuned Cached Adam-ES `P={args.es2_pop}`, 160+6 cached, 60 Low-Rank + 40 Gentle Polish):** Best `{s42_report['best_step']}` → Val Weak **`{s42_val['weak']['acc']*100:.1f}%`** (`NLL {s42_val['weak']['nll']:.3f}`), Vis `{s42_val['visual_all']['acc']*100:.0f}%`, `Δlogit {s42_val['vis_delta_logit_th_en']:+.3f}`.
- **Stage 4.3 (Surgical Wisp v7 + v3.7 Dual-Mode `lm_head.weight`):** Applied={wisp_lm_report['applied']}, Dual-Mode leaks `{wisp_lm_report['leaks_before']}/3 → {wisp_lm_report['leaks_after']}/3` (Entity preserved={wisp_lm_report['entity_preserved']}), Val drift `0.0%`.
- **Stage 4.4 (Sealed Final Exam):** Sealed Weak **`{bred_r4_ts['weak']['acc']*100:.1f}%`** (`NLL {bred_r4_ts['weak']['nll']:.3f}`), EN `{bred_r4_ts['guard_en']['acc']*100:.1f}%`, TH `{bred_r4_ts['guard_th']['acc']*100:.1f}%`, Vis **`{bred_r4_ts['visual_all']['acc']*100:.1f}%`**, `Δlogit {bred_r4_ts['vis_delta_logit_th_en']:+.3f}`, Dual-Mode **`{r4_leaks}/3` leaks**.

### Winning Round 4 Pareto Backbone Genome
```json
{json.dumps(s41_report["best_genes"], indent=2)}
```
"""
    rp = out_dir / "README.md"
    rp.write_text(readme)
    hf_sync.push_file(rp, "README.md", f"Update 4-Round Experiment Logbook README (R4 weak={bred_r4_ts['weak']['acc']:.1%}, vis={bred_r4_ts['visual_all']['acc']:.1%})")

    # Save & upload final Round 4 modified backbone shards
    if args.push_modified_shards:
        print(f"\n=== Saving & Uploading {len(touched_shards)} Modified Round 4 Backbone Shards ===", flush=True)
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
            hf_sync.push_file(sp, f"modified_shards/{shard}", f"Round 4 Pareto Release shard {shard}")
            sp.unlink(missing_ok=True)
            del out_sd
            gc.collect()
            print(f"  Done {shard} ({time.time()-t_sh:.1f}s)", flush=True)

    print(f"\nROUND 4 ALL DONE in {(time.time()-t_all)/60:.1f} min! Repo: https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()

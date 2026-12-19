---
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

![Clef-2-TH-Bred Da Vinci Codex Family Tree & Evolutionary Selection](./clef2_th_davinci_codex.svg)

Systematic Weight-Space Breeding, Genetic Algorithms (`P = 40`), Antithetic Adam-ES (`P = 48`), and Surgical Wisp Script Guarding to build a Thai-sovereign release of [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) — evaluated on the **exact same strictly disjoint Sealed Unseen Test set** (`0%` overlap verified across all 4 rounds).

---

## Overall Sealed Unseen Test Progression (Baseline → Round 1 → Round 2 → Round 3 → Round 4)

| Category (Sealed Unseen Test) | Baseline `Clef-2` | Round 1 | Round 2 | Round 3 | **Round 4 (Pareto + Wisp)** | Gain vs Base |
|---|---:|---:|---:|---:|---:|---:|
| **Thai Weak Overall (48)** | 47.9% (2.200) | 47.9% (1.632) | 79.2% (0.484) | 89.6% (0.203) | **89.6% (0.216)** | **+41.7%** |
| ├ Thai 6-Hour Clock (16) | 43.8% (3.262) | 43.8% (2.382) | 81.2% (0.369) | 87.5% (0.206) | **87.5% (0.218)** | **+43.8%** |
| ├ Thai Traditional Units (16) | 37.5% (1.843) | 43.8% (1.397) | 75.0% (0.477) | 87.5% (0.179) | **87.5% (0.229)** | **+50.0%** |
| └ BE Age / Fiscal Year / §118 (16) | 62.5% (1.494) | 56.2% (1.116) | 81.2% (0.607) | 93.8% (0.225) | **93.8% (0.203)** | **+31.2%** |
| **English SystemOne Guard (8)** | 100.0% | 100.0% | 100.0% | 100.0% | **100.0% (0.019)** | **+0.0%** |
| **Thai Strong Guard (8)** | 87.5% | 87.5% | 87.5% | 87.5% | **87.5% (0.274)** | **+0.0%** |
| **Unseen Receipt Photos EN+TH (32)** | 96.9% | 96.9% | 96.9% | 93.8% | **100.0% (0.128)** | **+3.1%** |
| **Visual EN–TH `Δlogit` Bias** | `-0.703` | `-0.630` | `-0.426` | `-0.333` | **`-0.345`** | — |
| **Dual-Mode Stray Han/Cyrillic** | `1 / 3` | `0 / 3` | `0 / 3` | `3 / 3` | **`1 / 3`** (Entity `True`) | — |

---

## Round 1 — 2-Parent GA + MERGEvolve ES (`Cloudflare/clef-2` + `OpenThai2.2-Wisp`)
- `OpenThai2.2` modifies only **251 non-zero tensors (`3.83 GB`)** in dense `shared_expert + attn + lm_head` (0 MoE experts).
- **Stage 0 (`all_0.30`):** Val Weak `48.9%` → **Stage 1A GA (`P=40`, Gen 2):** Val Weak `51.1%` → **Stage 2 Cached ES (`P=48`, 100 gens):** Sealed NLL `2.200 → 1.632 (-0.568)`, Dual-Mode `0/3` leaks.

## Round 2 — 3-Parent GA + Cached `joint_head` Adam-ES (`+ Parent C: Thai-Rules LoRA L24..39`)
- **Stage 2.0 (Parent C, 582 synthetic rules):** Val Weak `82.2%` (Vis dipped to `96%`).
- **Stage 2.1 (3-Parent GA `P=40`):** Beat pure LoRA on Gen 1 (`L24–31 1.07×`, `L32–39 0.71×`, `v7 +0.32×`), recovering Vis `100%`.
- **Stage 2.2 (Cached Adam-ES `P=48`, `2B_gen15`):** Val `Δlogit +0.002` → **Sealed Weak `79.2%` (`NLL 0.484`)**, EN `100%`, Vis `96.9%`, Dual-Mode `0/3` leaks.

## Round 3 — AC/DC Self-Breeding (`Round 2` + `Parent D Hard-Case LoRA L20..39` + `GA P=40` + `Rich Cached Adam-ES P=48`)
- **Stage 3.0 (Parent D, 552 hard cases):** Val Weak `82.2%` (`NLL 0.433`).
- **Stage 3.1 (GA `P=40`):** Val Weak `82.2%` (`NLL 0.443`).
- **Stage 3.2 (Rich Cached Adam-ES `P=48`, 248+6 cached, `3A_gen20`):** **Sealed Weak jumped `79.2% → 89.6%` (`NLL 0.203`)** (Clock `87.5%`, Units `87.5%`, BE/§118 `93.8%`, EN `100%`), with minor trade-offs (`Visual EN` dipped 1 case to `93.8%`, Dual-Mode leaked Han `3/3`).

## Round 4 — Pareto-Optimal Release Breed (`R2 × R3 × Multimodal Parent E` + Tuned Adam-ES + Wisp Dual-Mode `lm_head`)
- **Stage 4.0 (Parent E, Multimodal-Anchored LoRA `L24..39`):** Trained on `540` hard text cases (heavy triple-negation/counterfactual Thai guards + precision clock/units/BE) interleaved with **8× Visual Receipt Replay** (`receipt_00..02` EN+TH with paired logit-alignment loss) → Best ep `1`: Val Weak **`80.0%`** (`NLL 0.449`), TH Guard `100%`, Vis **`100%`**, `Δlogit +0.035`.
- **Stage 4.1 (Pareto Crossover GA `P=40`):** Crossed `R2 × R3 × Parent E × Wisp v7` → Val Weak **`86.7%`** (`NLL 0.417`), EN `100%`, TH `100%`, Vis **`100%`**, `Δlogit -0.004`.
- **Stage 4.2 (Tuned Cached Adam-ES `P=48`, 160+6 cached, 60 Low-Rank + 40 Gentle Polish):** Best `start_r3_head` → Val Weak **`86.7%`** (`NLL 0.417`), Vis `100%`, `Δlogit -0.002`.
- **Stage 4.3 (Surgical Wisp v7 + v3.7 Dual-Mode `lm_head.weight`):** Applied=False, Dual-Mode leaks `1/3 → 2/3` (Entity preserved=True), Val drift `0.0%`.
- **Stage 4.4 (Sealed Final Exam):** Sealed Weak **`89.6%`** (`NLL 0.216`), EN `100.0%`, TH `87.5%`, Vis **`100.0%`**, `Δlogit -0.345`, Dual-Mode **`1/3` leaks**.

### Winning Round 4 Pareto Backbone Genome
```json
{
  "d_shexp_20_26": -0.03245,
  "d_shexp_27_33": 0.83227,
  "d_shexp_34_39": 0.52398,
  "d_attn_20_26": 1.08523,
  "d_attn_27_33": 1.19866,
  "d_attn_34_39": 0.98053,
  "e_shexp_24_31": 0.23965,
  "e_shexp_32_39": 0.7528,
  "e_attn_24_31": 0.16635,
  "e_attn_32_39": 0.48551,
  "v7_shexp": 0.08615
}
```

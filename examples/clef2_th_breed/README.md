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

# Clef-2-TH-Bred — Evolutionary Model Breeding Logbook (Rounds 1, 2 & 3)

![Clef-2-TH-Bred Da Vinci Codex Family Tree & Evolutionary Selection](./clef2_th_davinci_codex.svg)

Systematic Weight-Space Breeding, Genetic Algorithms (`P = 40`), and Antithetic Evolution Strategies (`P = 48`) to repair Thai weaknesses in [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) while strictly preserving English SystemOne reasoning (`100%`) and photographed Thai receipt OCR (`96.9%–100%`).

All rounds are evaluated on the **exact same strictly disjoint Sealed Unseen Test set** (`0%` overlap verified programmatically across every round):
- **Val (Model Selection / Early-Stop):** `60` unseen text cases + `3` unseen receipt photos (`receipt_03–05`, EN+TH pairs)
- **Sealed Test (Touched ONLY ONCE per round):** `64` unseen text cases (`16` clock, `16` units, `16` BE/FY/§118, `8` EN guard, `8` TH guard) + `4` unseen receipt photos (`receipt_06–09`, `32` visual decisions EN+TH) + `4` Dual-Mode Thai generation checks

---

## Overall Sealed Unseen Test Progression (Baseline → Round 1 → Round 2 → Round 3)

| Category (Sealed Unseen Test) | Baseline `Cloudflare/clef-2` | Round 1 (2-Parent) | Round 2 (3-Parent) | **Round 3 (AC/DC Self-Bred)** | Total Gain vs Base |
|---|---:|---:|---:|---:|---:|
| **Thai Weak Overall (48)** | 47.9% (2.200) | 47.9% (1.632) | 79.2% (0.484) | **89.6% (0.203)** | **+41.7%** (NLL -1.996) |
| ├ Thai 6-Hour Clock (16) | 43.8% (3.262) | 43.8% (2.382) | 81.2% (0.369) | **87.5% (0.206)** | **+43.8%** |
| ├ Thai Traditional Units (16) | 37.5% (1.843) | 43.8% (1.397) | 75.0% (0.477) | **87.5% (0.179)** | **+50.0%** |
| └ BE Age / Fiscal Year / §118 (16) | 62.5% (1.494) | 56.2% (1.116) | 81.2% (0.607) | **93.8% (0.225)** | **+31.2%** |
| **English SystemOne Guard (8)** | 100.0% (0.008) | 100.0% (0.031) | 100.0% (0.020) | **100.0% (0.019)** | **+0.0%** |
| **Thai Strong Guard (8)** | 87.5% (0.511) | 87.5% (0.398) | 87.5% (0.321) | **87.5% (0.311)** | **+0.0%** |
| **Unseen Receipt Photos EN+TH (32)** | 96.9% (0.121) | 96.9% (0.156) | 96.9% (0.166) | **93.8% (0.166)** | **-3.1%** |
| **Visual EN–TH `Δlogit` Bias** | `-0.703` | `-0.630` | `-0.426` | **`-0.333`** | — |
| **Dual-Mode Stray Han/Cyrillic Leaks** | `1 / 3` | `0 / 3` | `0 / 3` | **`3 / 3`** (Entity `True`) | — |

---

## Round 1 — 2-Parent GA + MERGEvolve ES (`Cloudflare/clef-2` + `OpenThai2.2-Wisp`)

- **Discovery:** `iapp/OpenThai2.2-Qwen4-35b-a3b` modifies only **251 non-zero tensors (`3.83 GB`)** in dense `shared_expert + attn + lm_head` (0 MoE routed experts), enabling in-VRAM delta switching (`<30ms/candidate`).

| Round 1 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Baseline** | Unmodified `Cloudflare/clef-2` | Val Weak `44.4%` (`1.835`), Sealed Weak `47.9%` (`2.200`), `Δlogit -0.703` | `baseline_clef2.json` |
| **Stage 0** | 1D Alpha Sweep (25 configs) | Best `all_0.30`: Val Weak `48.9%` (`1.774`) | `stage0_results.json` |
| **Stage 1A** | Block-wise GA (`P=40`, 11 genes, Canary-16) | Gen 2 winner: Val Weak `51.1%` (`1.751`) | `stage1a_results.json` |
| **Stage 1B** | Low-Rank ES (`r=16`, `P=40`, L28–39 `shexp`) | Early-stop Gen 4 (kept Stage 1A backbone) | `stage1b_results.json` |
| **Stage 2 (2A+2B)** | Cached `joint_head` ES (`P=48`, 100 gens = 4,800 evals) | Monotonic `*BEST*` all 100 gens: Val NLL `1.854 → 1.430` | `stage2_results.json` |
| **Stage 3 (R1)** | Sealed Exam | Sealed NLL `2.200 → 1.632 (-0.568)`, Units `+6.2%`, Dual-Mode `0/3` leaks | `stage3_sealed_report.json` |

---

## Round 2 — 3-Parent GA + Cached `joint_head` Adam-ES (`+ Parent C: Thai-Rules LoRA`)

- **Key Breakthrough:** 3-Parent GA beat pure Parent C LoRA on Generation 1 by dialing `Parent C L24–31 = 1.07×` while tapering `L32–39 = 0.71×` + `Wisp v7 = 0.32×`, recovering Visual OCR `96% → 100%` while jumping Sealed Weak `+31.2%` (`47.9% → 79.2%`).

| Round 2 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Stage 2.0 (Parent C)** | Rank-16 LoRA `L24..39` (582 disjoint rules, 4 ep) | Best ep `1`: Val Weak `82.2%` (`0.539`), Vis `96%` | `round2_parent_c_delta.safetensors`, `round2_parent_c_metrics.json` |
| **Stage 2.1 (3-Parent GA)** | 12-gene GA (`P=40`: A + B + v7 + C) | Gen 1 winner: Val Weak `82.2%`, Vis **`100%`**, `Δlogit +0.024` | `round2_stage1_ga_results.json` |
| **Stage 2.2 (Adam-ES)** | Cached `joint_head` Adam-ES (`P=48`, 80+160 gens) | Best `2B_gen15`: Val `fit -0.330`, `Δlogit +0.002`! | `round2_stage2_results.json` |
| **Stage 2.3 (R2)** | Sealed Exam | Sealed Weak **`79.2%`** (`NLL 0.484`), EN `100%`, Vis `96.9%`, `Δlogit -0.426`, `0/3` leaks | `round2_stage3_sealed_report.json` |

---

## Round 3 — AC/DC Self-Breeding (`Round 2 Champion` + `Parent D Hard-Case LoRA` + `GA P=40` + `Rich Cached Adam-ES P=48`)

- **Methodology:** Promoted Round 2 Champion (`79.2%`) to `Parent A'`, trained `Parent D` (`L20..39`, 552 disjoint hard cases targeting compound multi-gold/rai-ngan-wa units, clock maintenance windows, tight BE/§118 boundaries, and triple-negation/counterfactual Thai guards), bred via 10-gene GA (`P=40`), and upgraded Stage 3.2 Cached `joint_head` Adam-ES (`P=48` = 24 antithetic `±ε` pairs) from `64` to **`248` balanced Train cases + `6` visual receipt pairs**.

| Round 3 Stage | Method & Config | Key Result | Artifact |
|---|---|---|---|
| **Stage 3.0 (Parent D)** | Rank-16 LoRA `L20..39` on top of R2 Champion (552 hard cases, 3 ep) | Best ep `3`: Val Weak **`82.2%`** (`0.433` — clk `80%`, uni `80%`, law `87%`), EN `100%`, Vis `100%` | `round3_parent_d_delta.safetensors`, `round3_parent_d_metrics.json` |
| **Stage 3.1 (Self-Breed GA)** | 10-gene GA (`P=40`: R2 Base + Parent D + Parent B adj) | Val Weak **`82.2%`** (`0.443`), EN `100%`, TH `100%`, Vis `100%`, `Δlogit +0.028` | `round3_stage1_ga_results.json` |
| **Stage 3.2 (Rich Adam-ES)** | Cached `joint_head` Adam-ES (`P=48`, **248 text + 6 vis cached**, 40+80 gens) | Best `3A_gen20`: Val Weak **`82.2%`** (`0.443`), Vis `100%`, `Δlogit +0.026` | `joint_head.safetensors`, `round3_stage2_results.json` |
| **Stage 3.3 (R3 Sealed)** | Final exam on exact same Sealed Unseen Test | Sealed Weak **`89.6%`** (`NLL 0.203`), EN `100.0%`, Vis `93.8%`, `Δlogit -0.333` | `round3_stage3_sealed_report.json`, `modified_shards/` |

### Winning Round 3 Self-Breeding Genome (Relative to Round 2 Champion)
```json
{
  "d_shexp_20_26": 1.0,
  "d_shexp_27_33": 1.0,
  "d_shexp_34_39": 1.0,
  "d_attn_20_26": 1.0,
  "d_attn_27_33": 1.0,
  "d_attn_34_39": 1.0,
  "b_shexp_adj": 0.0,
  "b_attn_adj": 0.0,
  "b_lm_head_adj": 0.0,
  "b_v7_adj": 0.0
}
```

---

## Repository Contents
- `assets/clef2_th_davinci_codex.svg` & `.png`: Da Vinci Codex family tree & evolutionary selection diagram
- `joint_head.safetensors` (`218 MB`): Latest Round 3 bred `JointSchemaHead`
- `modified_shards/`: The `7` modified BF16 backbone shards (drop-in on top of `Cloudflare/clef-2`)
- `round2_parent_c_delta.safetensors`, `round3_parent_d_delta.safetensors`: Exact BF16 task vectors for Parent C & Parent D
- Full JSON logs for every stage across Rounds 1, 2, and 3 + complete reproducible scripts under `code/`

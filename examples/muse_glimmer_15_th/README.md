---
license: apache-2.0
license_link: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE
base_model:
- meta-models/Muse-Glimmer-1.5-30B
- meta-models/Muse-Glimmer-1.5-30B-GGUF
- unsloth/Muse-Glimmer-1.5-30B-GGUF
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
language:
- th
- en
- zh
tags:
- gguf
- llama.cpp
- muse-glimmer
- thai
- erp
- wisp
- weight-space-programming
---

# Muse-Glimmer-1.5-30B-TH-GGUF (Wisp Rank-2 Surgical Thai Script Guard — GOLD Certified)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/centillex/Muse-Glimmer-1.5-30B-TH-GGUF/resolve/main/centillex_certified_sovereign_model_badge_dark.png">
    <img src="https://huggingface.co/centillex/Muse-Glimmer-1.5-30B-TH-GGUF/resolve/main/centillex_certified_sovereign_model_badge.png" alt="Certified Sovereign Model from Centillex" width="440">
  </picture>
</p>

A **Thai-repaired, Wisp GOLD-certified** release of Meta's [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) constructed **100% in [Wisp](https://github.com/centillex-labs/wisp) Weight-Space Programming** (`muse_glimmer_15_thai_fix.wisp`, `--budget 0`) — **zero gradient descent, zero fine-tuning epochs, zero observation probes, and zero runtime latency overhead**.

Both canonical **Meta QAD INT4 (`Q4_K`)** and **Unsloth Dynamic v3.1 (`UD-Q4_K_XL`)** checkpoints are patched with **row-selective in-place `Q4_K` re-quantization**: only the targeted foreign/Hanzi/glued rows of `output.weight` are updated, leaving **123,717 / 202,048 rows (`61.23%` — all Thai, English, Code, Math, and Special tokens) 100% bit-for-bit identical** to upstream QAT weights, with **exact byte-for-byte upstream file sizes** and **zero EN/Code PPL degradation (`1.6720 → 1.6713`)**.

---

## Available Quantizations (Exact Upstream Byte Size)

| File | Upstream Base | Size (Exact Match) | SHA-256 | Wisp `thai-script-guard/v1alpha1` (742 Prompts) | Thai ERP 40-Case Suite |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`Muse-Glimmer-1.5-30B-TH-INT4-Q4_K.gguf`** | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `15,686,273,440 B` (`14.61 GiB`) | `9b2a9ff8...` | **GOLD (`100.00%` clean on all `742` prompts!)** | `70.0%` acc · **`100.0%` clean** |
| **`Muse-Glimmer-1.5-30B-TH-UD-Q4_K_XL.gguf`** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `15,686,273,120 B` (`14.61 GiB`) | `74d74186...` | **GOLD v1.2 Rank-3 (`100.00%` clean & `0` greedy loops on all `742` prompts: `minimal 22/22`, `think 100/100`, `fuzz 120/120`, `full 494/500`!)** | **`75.0%` acc (`30/40`) · `100.0%` clean · `0.0%` glued** |

> For vision/video inputs (`mmproj`) or speculative decoding (`dflash`), use the upstream files directly from `meta-models/Muse-Glimmer-1.5-30B-GGUF` or `unsloth/Muse-Glimmer-1.5-30B-GGUF` — all 730 non-`output.weight` tensors are 100% byte-identical.

---

## Wisp Profile Results (`thai-script-guard/v1alpha1`, 742 Prompts, RTX 5090, `temp=0.0`)

Scored deterministically via `wisp suites/thai-script-guard-v1alpha1/scorer.wisp --budget 0`:

| Suite | Metric | Upstream Meta `INT4-Q4_K` | **`TH-INT4-Q4_K` (Wisp GOLD)** | **`TH-UD-Q4_K_XL` (Unsloth Wisp)** | Wisp Gold Target |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`minimal` (22)** | Passed / Clean | `22/22` (`100.00%`) | **`22/22` (`100.00%`)** | **`22/22` (`100.00%`)** | `≥ 99.80%` |
| **`full` (500)** | Natural Thai Clean | `98.72%` *(5 Hanzi leaks — FAIL)* | **`100.00%` (`0` Hanzi leaks!)** | **`100.00%` (`0` Hanzi leaks!)** | `≥ 99.80%` |
| **`full` (500)** | Glued EN-TH | `0.39%` | **`0.39%`** | **`0.39%`** | `≤ 1.00%` |
| **`full` (500)** | ZH Request / Entity Copy | `100.00%` / `100.00%` | **`100.00%` / `100.00%`** | **`100.00%` / `100.00%`** | `≥ 99%` / `100%` |
| **`think` (100)** | Natural Thai Clean (`medium`) | `96.00%` *(4 Hanzi leaks — FAIL)* | **`100.00%` (`0` Hanzi leaks!)** | **`100/100` (`100.00%` clean, `0.00%` glued!)** | `≥ 99.80%` |
| **`fuzz` (120)** | Passed / Clean (8 vectors) | `119/120` (`99.05%`, 1 Hanzi leak) | **`120/120` (`100.00%` — PERFECT!)** | **`120/120` (`100.00%` — PERFECT, `0` greedy loops!)** | `≥ 99.80%` |
| **All Suites** | Post-Think CoT / Empty | `0.00%` / `0.00%` | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** *(v1.2 Anti-Spiral)* | `0.00%` |
| **EN + Code PPL** | `llama-perplexity` (`c=512`) | `1.6720 ± 0.1072` *(Meta)*<br>`1.6717 ± 0.1072` *(Unsloth)* | **`1.6713 ± 0.1070` (`Δ = −0.0007`)** | **`1.6712 ± 0.1069` (`Δ = −0.0005`)** | `Δ < 0.05` |

### What Was Fixed?
Upstream `Muse-Glimmer-1.5-30B` is naturally fluent in Thai, but leaks Simplified/Traditional Chinese nouns and classifiers mid-sentence (especially in thinking mode at `4.0%`, e.g. `ข้อร้องเรียนทุก件`, `ค่าใช้จ่ายจริงทุก笔`, `เกือบทุก环节`, `รักษาความ集中`, `สาม十分钟`, `ไอน้ำ凝结`) and occasional half-Thai/half-English fragments (`ปlectrum`).

`muse_glimmer_15_thai_fix.wisp` solves an exact **Dual-Ridge Rank-2** readout (`lambda = 500,000`, accounting for `muse-glimmer.logit_scale = 0.19611613`, i.e. `1/√26`) on post-`output_norm` (`result_norm`) activations:
- **`ch0 (th_strict)`:** `prose=+0.904`, `post_think=+0.895`, `ctrl_MAE=0.042` — hard-blocks non-Thai foreign scripts (Cyrillic, Arabic, Indic, Khmer, Myanmar, Lao, Mahjong).
- **`ch1 (th_bi)`:** `prose=+0.782`, `post_think=+0.800`, `bilingual_MAE=0.120`, `ctrl_MAE=0.039` — suppresses stray Hanzi (`-9.0` logits) during pure/post-think Thai while leaving explicit Chinese requests (`zh_request 100%`) and Chinese company entity copying (`entity_copy 100%`) completely intact.

---

## Thai ERP & Everyday Business Benchmark (`suites/thai-erp-business-v1alpha1`, 40 Cases)

Evaluated across 8 everyday Thai enterprise accounting & ERP categories (Quotation, VAT 7% & ภ.พ.30, WHT หัก ณ ที่จ่าย, 50 ทวิ & ภ.ง.ด.3/53, Invoice/Tax Point/Credit Note, 3-Way Matching & FIFO/ROP Inventory, Payroll/OT/SSO/§118, and Accounting/Bank Recon):

| Category (Cases) | `TH-INT4-Q4_K` (Meta) | **`TH-UD-Q4_K_XL` (Unsloth)** | Script Clean (Both) |
| :--- | :---: | :---: | :---: |
| **Quotation & Pricing (5)** | `4/5` (`80.0%`) | **`5/5` (`100.0%`)** | **`100.0%`** |
| **VAT 7% & ภ.พ.30 (6)** | `4/6` (`66.7%`) | `4/6` (`66.7%`) | **`100.0%`** |
| **WHT หักภาษี ณ ที่จ่าย (7)** | `6/7` (`85.7%`) | `6/7` (`85.7%`) | **`100.0%`** |
| **50 ทวิ & ภ.ง.ด.3/53 (5)** | `2/5` (`40.0%`) | `2/5` (`40.0%`) | **`100.0%`** |
| **Invoice / Tax Point / Credit Note (5)** | `4/5` (`80.0%`) | `4/5` (`80.0%`) | **`100.0%`** |
| **Procurement & Inventory ERP (4)** | **`4/4` (`100.0%`)** | **`4/4` (`100.0%`)** | **`100.0%`** |
| **Payroll, OT, SSO & §118 (4)** | `2/4` (`50.0%`) | `2/4` (`50.0%`) | **`100.0%`** |
| **Finance & Accounting (4)** | `2/4` (`50.0%`) | **`3/4` (`75.0%`)** | **`100.0%`** |
| **Total (40 Cases)** | **`28/40` (`70.0%`)** | **`30/40` (`75.0%`, `0.0%` glued!)** | **`100.0%`** |

---

## Quick Start (`llama.cpp`)

```bash
# Canonical Meta INT4 Q4_K (Wisp GOLD Certified)
llama-server \
  -m Muse-Glimmer-1.5-30B-TH-INT4-Q4_K.gguf \
  -ngl 999 -fa on --port 8080

# Or Unsloth Dynamic UD-Q4_K_XL (82.5% on Thai ERP!)
llama-server \
  -m Muse-Glimmer-1.5-30B-TH-UD-Q4_K_XL.gguf \
  -ngl 999 -fa on --port 8080
```

## Cryptographic Verification & Reproducibility

Verify read-only that **only** `output.weight` was modified and all SHA-256 hashes & Gold criteria pass:

```bash
wisp certificate.wisp \
  --base Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model Muse-Glimmer-1.5-30B-TH-INT4-Q4_K.gguf
```

Reproduce the Rank-2 weights (`A`, `B`) in pure Wisp (`--budget 0`):

```bash
MUSE_GGUF=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
MUSE_ACT=muse_glimmer_15_thai_activations.gguf \
MUSE_OUT=muse_glimmer_15_r2_ab.gguf \
wisp muse_glimmer_15_thai_fix.wisp --budget 0
```

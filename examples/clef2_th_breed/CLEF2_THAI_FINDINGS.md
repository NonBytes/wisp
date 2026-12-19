# Cloudflare/clef-2 — Thai Capability, Weakness & Weight-Space Findings

**Date:** 2026-12-18  
**Model Evaluated:** [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) (BF16, `offload_ngram_to_cpu=True`, `71.19 GB` VRAM on 1× RTX PRO 6000 Max-Q 96GB + 189GB RAM)  
**Total Evaluations Run:** **582** structured Thai/EN multimodal & text decisions + generative backbone checks  
**Local Artifacts:**
- 10 photographed Thai receipts + ground truth: `./receipts/` (`metadata.json`, `receipt_00.jpg`–`receipt_09.jpg`)
- 10× scale 312-decision benchmark output: `./clef2_360_results.json`
- 92-case exhaustive weakness diagnostic output: `./clef2_weakness_exhaustive.json`

---

## 1. Architecture & Why Existing `lm_head.weight` Thai Patches (Wisp v3.5–v3.7) Do NOT Affect `/v1/systemone`

- **Backbone:** `Qwen/Qwen4-35B-A3B` (BF16, 1,466 tensors, identical tensor names).
  - Shards `00001–00010` (PLE n-gram tables, ~38 GB) are **100% bit-identical** to `Qwen/Qwen4-35B-A3B`.
  - Shards `00011–00033` (40 decoder layers + MoE experts + `lm_head.weight`) were fine-tuned by Cloudflare.
- **Decision Head:** `joint_head.safetensors` (`209 MiB`, 122 BF16 tensors, 4 transformer layers + 2 evidence routing layers, width `1024`, 16 heads).
  - Reads backbone `last_hidden_state` (`2048`-dim) through **6 bias-free linear projections (`2048 → 1024`)**:
    - `memory_projection.weight`, `question_projection.weight`, `option_question_projection.weight`, `global_projection.weight`, `option_context_projection.weight`, `option_lexical_projection.weight`
  - Final scalar scorer: `residual_scorer.0.weight` `(1024, 4096)` → `residual_scorer.3.weight` `(1, 1024)` + `residual_scorer.3.bias` `(1,)`.
- **Key Architectural Finding:** `joint_schema_model.py` **never invokes `lm_head.weight`** during `/v1/systemone` decision inference. Therefore, patching `lm_head.weight` with Wisp v3.7 has **zero effect** on `/v1/systemone` decisions — it only repairs **Dual-Mode generative text output** if the backbone is also used for Thai explanations/chat.

---

## 2. Where `Cloudflare/clef-2` Is Already Strong in Thai (No Patch Needed)

| Benchmark Suite | Score | Mean `P(gt)` | NLL | Latency |
|---|---:|---:|---:|---|
| 10 Thai Receipt Photos × 6 Qs (`EN_SCHEMA`) | **60/60 (100.0%)** | `0.9873` | `0.0131` | `1.36s/img` (cold) |
| 10 Thai Receipt Photos × 6 Qs (`TH_SCHEMA`) | **60/60 (100.0%)** | **`0.9931`** | **`0.0070`** | **`0.55s/img`** |
| 40 Thai Receipt & Quotation Photos × 4 Qs (`TH-INV` + `TH-QUO`) | **159/160 (99.4%)** | `0.977` | — | `doc_type 40/40`, `over_50k 40/40`, `พ.ศ. 40/40`, `cat 39/40` |
| 16 Hard Enterprise Thai Tasks (Phishing, Ponzi, PDPA, AML, WHT, Sarcasm, RAG Judge) | **16/16 (100.0%)** | `0.9863` (TH) vs `0.9821` (EN) | — | `100%` EN==TH agreement |
| Thai Idioms & Proverbs (`ผักชีโรยหน้า`, `เลี้ยงไข้`, `ตกม้าตาย`, `คลื่นใต้น้ำ`, etc.) | **20/20 (100.0%)** | `0.983` | `0.017` | `2.7s` total |
| Regional Dialects (7 Isan + 7 Northern + 6 Southern) | **20/20 (100.0%)** | `0.961` | `0.048` | `2.7s` total |
| Royal Language (`ราชาศัพท์`) & Court/Gazette Thai | **16/16 (100.0%)** | `0.993` | `0.007` | `2.2s` total |
| Polysemy & Slang (`หมู/แห้ว/โดนเท/แกง/โป๊ะแตก/ดองแชท/ตัวตึง`) | **16/16 (100.0%)** | `0.990` | `0.010` | `2.1s` total |
| Polite Rejection, Irony & Tinglish Ops | **16/16 (100.0%)** | `0.981` | `0.020` | `2.2s` total |
| Thai Prompt Injection, PII/NID & Agent Tool Routing | **14/14 (100.0%)** | `0.993` | `0.007` | `1.9s` total |
| Hard Visual Thai Receipts (`บจก.`/`หจก.`, `0.35 มม.`, 90° & 180° rotation) | **6/6 (100.0%)** | `0.964` | — | `180°` rotated `p=0.966` |
| Visual Tampering Detection (`redacted`, `forged total`, `VOID`, `blur`, `cropped`) | **5/5 (100% TH)** vs 4/5 EN | — | — | TH caught `cropped` (`0.688`) that EN missed (`0.394`) |

---

## 3. Pinpointed Systematic Thai Weaknesses (Evidence-Backed)

Running the targeted **92-case exhaustive diagnostic** dropped Clef-2 to **`68/92 (73.9%)`**, exposing **6 distinct failure clusters**:

### Weakness 1 — Thai 6-Hour Clock System (`15/24 = 62.5%`, Morning `07:00–11:00` = **`0/6 = 0%`**)
Clef-2 fails catastrophically with **99.9% confidence** on spoken Thai morning hours (`โมงเช้า–ห้าโมงเช้า`) and several night/early-morning hours:
- `โมงเช้า` (`07:00`) → predicted `06:00` (`p(gt)=0.2695`)
- `หนึ่งโมงเช้า` (`07:00`) → predicted `13:00` (`p(gt)=0.0006`)
- `สองโมงเช้า` (`08:00`) → predicted `14:00` (`p(gt)=0.0006`)
- `สามโมงเช้า` (`09:00`) → predicted `03:00` (`p(gt)=0.0009`)
- `สี่โมงเช้า` (`10:00`) → predicted `04:00` (`p(gt)=0.0008`)
- `ห้าโมงเช้า` (`11:00`) → predicted `05:00` (`p(gt)=0.0006`)
- `ตีสอง` (`02:00`) → predicted `14:00` (`p(gt)=0.0012`)
- `ตีสี่` (`04:00`) → predicted `16:00` (`p(gt)=0.0034`)
- `ห้าทุ่ม` (`23:00`) → predicted `17:00` (`p(gt)=0.0010`)

### Weakness 2 — Thai Traditional Unit Comparisons (`19/24 = 79.2%`)
Knows memorized definitions (`1 ไร่ = 400 ตร.วา`, `1 บาททอง = 15.2g`), but fails cross-unit threshold comparisons:
- `4 สลึง = 1 บาท` → `FAIL` (`p=0.4506`)
- `5 สลึง > 1 บาท` → `FAIL` (`p=0.0124`)
- `6 สลึง > 1 บาท` → `FAIL` (`p=0.0115`)
- `4 งาน 10 ตร.วา > 1 ไร่` → `FAIL` (`p=0.0144`)
- `2 ไร่ 1 งาน (900 ตร.วา) > 1,000 ตร.วา?` → `FAIL` (`p=0.0856`)

### Weakness 3 — Buddhist Era Age Thresholds, Fiscal Year Boundary & Thai Labor Law §118 (`15/24 = 62.5%`)
- **BE birth-year age checks (`4/4` boundary `true` cases FAILED):**
  - `พ.ศ. 2550` → age 19 ≥ 18 (`p=0.1127`), `พ.ศ. 2548` → age 21 ≥ 20 (`p=0.3500`), `พ.ศ. 2543` vs `พ.ศ. 2569` → age 26 ≥ 20 (`p=0.4188`), `พ.ศ. 2508` → age 61 ≥ 60 (`p=0.3335`).
- **Thai Government Fiscal Year boundary:** `1 ต.ค. 2568` (first day of FY2569, NOT FY2568) → `FAIL` (`p=0.2397`).
- **Thai Labor Protection Act §118 Severance Tiers (`4/9` FAILED — systematically shifted +1 tier):**
  - `90 วัน` (`0d`) → predicted `30d` (`p=0.1499`)
  - `119 วัน` (`0d`) → predicted `30d` (`p=0.0711`)
  - `2 ปี` (`90d`) → predicted `180d` (`p=0.0008`)
  - `4 ปี` (`180d`) → predicted `240d` (`p=0.0056`)

### Weakness 4 — Statistically Significant EN–TH Visual Conservative Bias (`Δlogit = -0.823`, `t = -9.37`, `p < 10⁻⁶`)
- Across 15 clean photographed Thai invoices/quotations (`valid_invoice`):
  - **EN schema:** `13/15` pass (`mean P = 0.7924`, `mean logit = +1.671`)
  - **TH schema:** `12/15` pass (`mean P = 0.6751`, `mean logit = +0.848`)
  - **Signed shift:** **`Δlogit(TH - EN) = -0.823 ± 0.340`** (up to `-1.5` logits on stricter wording).
- **Hidden-state root cause (entering `JointSchemaHead`):**
  - `memory_projection`: `cos(EN, TH) = 0.9862` (image/document representation is language-invariant)
  - **`question_projection`**: **`cos(EN, TH) = 0.2653`** (`rel_L2_shift = 1.5749`)
  - **`option_question_projection`**: **`cos(EN, TH) = 0.4043`** (`rel_L2_shift = 1.1825`)

### Weakness 5 — Multi-Step Arithmetic & Edge-Case Counterfactuals/Triple Negation
- **Single-forward-pass arithmetic (architectural limit, non-Thai-specific):** `0/2` on subtle 100 THB VAT error (`p=0.304`) and 1,000 THB line-item sum error (`p=0.055`). Must be paired with deterministic Python/code arithmetic verification.
- **Edge-case Thai phrasing:** `triple_neg_rarely_not_late` (`แทบไม่เคยที่จะไม่ส่งของช้า` → `p=0.042`), `cf_1_deadline_made` (`เกือบจะส่งงานไม่ทัน...แต่เสร็จก่อนเที่ยงคืน 5 นาที` → `p=0.0255`).

### Weakness 6 — Backbone Generative Thai Script Leakage (Dual-Mode Only)
- When `ClefModel.language_model` is used generatively to write Thai explanations, it exhibits upstream Qwen4 script leakage: Russian (`через`), garbled tokens (`Quelasi`), and Chinese (`同时监控`, `占用`).

---

## 4. Recommended Wisp Remediation Roadmap

1. **Wisp `joint_head.safetensors` Thai Patch (209 MiB drop-in, zero backbone changes):**
   - **Procrustes / Ridge EN↔TH alignment** on `question_projection` & `option_question_projection` to eliminate the `-0.823` logit conservative bias on Thai visual/borderline schemas.
   - **Targeted low-rank `joint_head` calibration** (with strict held-out validation splits!) for:
     - Thai 6-hour clock mapping (`โมงเช้า–ห้าโมงเช้า`, `ตีสอง/ตีสี่/ห้าทุ่ม`),
     - Thai traditional unit thresholds (`4 สลึง = 1 บาท`, `4 งาน = 1 ไร่`),
     - Thai Labor Law §118 severance tiers & BE-to-AD age / FY boundaries.
   - *(Note: Verify whether `joint_head` alone has enough representational separability for `ห้าโมงเช้า` and §118, or if `ห้าโมงเช้า` requires a light backbone MLP/PLE edit.)*
2. **Wisp v3.7 Dual-Mode Patch on `lm_head.weight` (Shard 32 only):**
   - Apply our verified Rank-5 Wisp v3.7 patch to `lm_head.weight` so a single loaded `Clef-2-TH` checkpoint serves **both** 0.5s `/v1/systemone` multimodal decisions **and** `GOLD ★` leak-free Thai explanations.
3. **Production Hybrid Rule:** Never rely on a single forward pass for multi-digit arithmetic (`subtotal + VAT == total`); pair Clef-2's visual/semantic decision pass with deterministic arithmetic validation.

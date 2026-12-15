# `wisp breed` — Pure-Rust Model Breeding Engine (MERGEvolve + AC/DC)

## 1. Parent Models & Pre-Flight Compatibility (Verified)

| Role | Hugging Face Repo & File | Size | Tensors | Strengths |
|---|---|---:|---:|---|
| **Parent A** | `centillex/Qwen4-35B-A3B-TH-GGUF`<br>`Qwen4-35B-A3B-TH-Q4_K_M.gguf` | 33.65 GiB | 882 | 0% Chinese/glued-token leak (Wisp v3.4/v3.5), strong general Qwen4 reasoning |
| **Parent B** | `centillex/OpenThai2.2-Qwen4-35b-a3b-Wisp`<br>`OpenThai2.2-Qwen4-35b-a3b-Wisp-Q4_K_M.gguf` | 33.72 GiB | 912 (`882` shared + `30` MTP) | Rich OpenThai2.2 Thai knowledge, natural Thai phrasing & local/legal context |

- **Shape compatibility:** `882 / 882` shared tensors have **0 shape mismatches**.
- **Mixed quantizations:** `201` shared tensors have differing quant types (`BF16` in A vs `Q4_K`/`Q6_K` in B). `wisp breed` dequantizes both parents to `f32` via Wisp's native GGML codecs before crossover/diffing and re-quantizes into Parent A's container layout.

---

## 2. Which Tensors to Focus On for Maximum Thai Quality

Rather than perturbing all 35B parameters (28 GiB of routed experts), `wisp breed` splits Qwen4-35B-A3B into **Phase 0 (Static Crossover)** and **Phase 1 (Surgical ES Evolution)**:

| Tier | Tensors | Approx Size | Why It Maximizes Thai Quality |
|---|---|---:|---|
| **Phase 0 (Once)** | All 882 shared tensors (incl. 256 routed experts `ffn_*_exps`) | 33.65 GiB | Per-group crossover $\theta_0 = (1-\alpha_g)W_A + \alpha_g W_B$ (SLERP/TIES) sets the optimal starting point inside the convex hull; routed experts are then **frozen** to prevent STEM/coding forgetting. |
| **ES Tier 1 (Primary)** | `output.weight` (`lm_head`, untied) | ~1.0 GiB | Direct control over Thai word choice, register, fluency, and 0% CJK/glued-token leakage. |
| **ES Tier 1 (Primary)** | `blk.*.ffn_{gate,up,down}_shexp.weight` (40 layers) | ~1.2 GiB | Shared expert fires on **100% of Thai tokens** — primary carrier of Thai grammar, style, and OpenThai2.2 fluency. |
| **ES Tier 1 (Primary)** | `blk.*.ffn_gate_inp.weight` (MoE routers, 40 layers) | ~20 MB | Steers Thai queries to OpenThai2.2's strongest Thai experts while routing Math/Code to Qwen4's strongest STEM experts. |
| **ES Tier 1 (Primary)** | `blk.32..39.{attn_output,ssm_out}.weight` | ~130 MB | Late-layer semantic composition and Thai discourse coherence before `lm_head`. |
| **ES Tier 2 (Optional)** | `blk.1.ple.{key,value}_proj`, `token_embd` (Thai rows) | ~40 MB | Early Thai lexical/n-gram integration. |

---

## 3. Fastest Possible Evaluation: 3-Tier Zero-Reload Cascade

Reloading a 33.7 GiB GGUF and decoding 100 prompts for 40 candidates per generation is infeasible. `wisp breed` uses a **3-tier cascade** that keeps **one** resident `llama-server` in VRAM and never copies the 33.7 GiB base during evolution:

```mermaid
flowchart LR
    P["Parent A + Parent B"] --> M["Phase 0: Per-Group Diff Audit & Crossover θ₀ (1x GGUF write)"]
    M --> T0["Tier 0: Cached-Activation Micro-ES (<10 ms/cand)<br/>Warm-start lm_head + shexp"]
    T0 --> T1["Tier 1: LoRA-GGUF Hot-Swap + Prefill Logprob ES (~1.5 s/cand)<br/>P=32-40 antithetic Philox pairs, 0 reloads"]
    T1 --> T2["Tier 2: Full Decode on Top-3 Elites + AC/DC Task Evolution<br/>(fuzz_suite + Thai Knowledge + STEM)"]
    T2 -->|"Next Generation"| T1
    T2 -->|"Converged"| BAKE["Final In-Place GGUF Bake + certificate.wisp Audit"]
```

### How Each Tier Achieves 100×–500× Speedup
1. **Tier 0 — Cached-Activation Micro-ES (`< 10 ms / candidate`):**
   - Capture pre-`lm_head` hidden states $H \in \mathbb{R}^{N \times 2048}$ once from $\theta_0$ (plus Teacher A & Teacher B target logits).
   - Score `output.weight` perturbations via a single GEMM $H(W + \sigma\epsilon)^T$ directly in Rust — 4,000 candidates in `< 1 min`.
2. **Tier 1 — Zero-Reload LoRA-GGUF Hot-Swap + Prefill-Only Scoring (`~1.5 s / candidate`):**
   - **Low-Rank Philox4x32-10 Perturbation (MERGEvolve / EGGROLL style):** Each candidate $k$ is a deterministic rank-$r$ ($r = 16$) perturbation $\Delta W_k = \frac{\sigma}{\sqrt{r}} B_k A_k$ generated from Wisp's native `philox4x32_10` PRNG, with **antithetic pairs** $(\pm \epsilon_k)$ for 2× variance reduction.
   - `wisp breed` writes a tiny **~10–25 MB GGUF LoRA adapter** in `< 50 ms` and hot-swaps it into the resident `llama-server` via `POST /lora-adapters` (`~20 ms`, **zero 33.7 GiB reload**).
   - Evaluates **prefill-only log-likelihood** (`echo=true, max_tokens=0, logprobs=true`) across all 4 fitness axes at `7,000–15,000 tok/s` (~1.5 s for 100 prompts = **~60 s per full generation of 40 candidates**).
3. **Tier 2 — Elite Full-Decode + AC/DC Task Co-Evolution (Top-3 Elites every $K$ gens):**
   - Runs real autoregressive generation on the Top-3 elites for `fuzz_suite.jsonl`, thinking mode, Thai fluency/knowledge, and coding/math.
   - **AC/DC Co-Evolution:** Maintains a **MAP-Elites Champion Archive** (best model per capability niche) and a **Dynamic Hard-Task Archive** — prompts solved at `> 90%` across the population are retired and replaced by harder mutated/adversarial Thai probes (`fuzzer.wisp` + parent failure cases).

---

## 4. Multi-Axis Fitness Function (4 Axes)

Each candidate receives a composite fitness $F(\theta)$ combining hard guardrails and rank-normalized quality:

1. **Thai Script Purity & Glued-Token Guardrail (`30%` + hard penalty):**
   - Prefill leak-probability margin $P(\text{clean Thai}) - P(\text{CJK / glued token})$ on `suites/thai-script-guard-v1alpha1/fuzz_suite.jsonl` prefixes (Tier 1) + exact leak/entity-copy rate (Tier 2).
2. **Thai Knowledge, Fluency & Local/Legal Context (`35%`):**
   - Teacher-forced log-likelihood & accuracy on curated Thai QA, formal/colloquial register, Thai law/tax/culture, and summarization (anchoring OpenThai2.2's strengths).
3. **Reasoning, Math & Coding Anti-Forgetting Guard (`20%`):**
   - Log-likelihood / exact-match on bilingual math, logic, and code prompts (prevents catastrophic forgetting of Qwen4's STEM core).
4. **AC/DC Dynamic Hard-Task Archive (`15%`):**
   - Rotating pool of hard prompts where Parent A and Parent B disagree or both fail — directly rewards escaping the convex hull!

---

## 5. Pure-Rust Module Architecture inside `centillex-labs/wisp`

New crate module `crates/wisp-runtime/src/breed.rs` + CLI subcommand `wisp breed` in `crates/wisp-cli/src/lib.rs`:

1. **`wisp breed audit --parent-a A.gguf --parent-b B.gguf`**
   - Streams all 882 shared tensors, computes per-tensor L2 diff $\|W_A - W_B\|_F / \|W_A\|_F$, and recommends optimal per-group $\alpha_g$ and ES target tensors.
2. **`wisp breed init --parent-a A.gguf --parent-b B.gguf --out theta0.gguf [--alpha-map ...]`**
   - Performs Phase 0 per-group crossover (linear / SLERP / TIES) across mixed quant types, producing the single `theta0.gguf` base.
3. **`wisp breed evolve --base theta0.gguf --config breed.toml --server http://127.0.0.1:8080`**
   - Runs the full **MERGEvolve + AC/DC** loop in pure Rust:
     - Native GGUF LoRA adapter writer (`write_lora_gguf`, rank-$r$ Philox4x32-10 deltas)
     - Async/parallel HTTP evaluator (`POST /lora-adapters`, `/v1/completions` prefill logprobs + elite decode)
     - Antithetic OpenAI-ES rank-shaped update + MAP-Elites archive + AC/DC task archive rotation
     - Resumable checkpointing (`breed_state.json`, stores only seeds + fitness history — kilobytes!)
4. **`wisp breed bake --base theta0.gguf --state breed_state.json --out evolved.gguf`**
   - Reconstructs the exact evolved tensor deltas from the saved Philox seeds and bakes them in-place into `evolved.gguf` + emits a `certificate.wisp` provenance attestation.

---

## 6. Verification & Rollout Plan

1. **Unit & Synthetic Tests (Local CPU, zero GPU needed):**
   - Verify `write_lora_gguf` round-trip format against `llama.cpp` GGUF LoRA spec (`general.type = "adapter"`, `adapter.type = "lora"`, `*.lora_a` / `*.lora_b`).
   - Verify deterministic Philox4x32-10 antithetic ES converges on a synthetic quadratic/linear-logit task in `< 1 s`.
   - Verify mixed-quant (`BF16` × `Q4_K`/`Q6_K`) dequant → crossover → requant exactness.
2. **Build Evaluation Dataset (`suites/thai-breed-v1/`):**
   - Combine `fuzz_suite.jsonl` + curated Thai Knowledge/Fluency/Legal + STEM anti-forgetting + AC/DC seed pool.
3. **Live Run on Cloud GPU (A100 80GB / H100 / DGX Spark):**
   - Run `wisp breed audit` → `wisp breed init` → `wisp breed evolve` (`P = 32..40`, 20–50 generations) → `wisp breed bake` → full `fuzz_suite` + Thai/STEM verification.

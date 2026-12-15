//! Weight-Space & Checkpoint Forensics for Wisp.
//!
//! Pure-Rust, zero-Python implementations of static model-weight forensics:
//! - `philox4x32_10(seed, offset, n)`       — exact NVIDIA cuRAND Philox4x32-10 normal stream
//! - `philox_gpu_probe(W, row_idx, seeds)`  — detect GPU SM-count initialization stride (A100/H100/B200/GB200/5090)
//! - `mantissa_profile(W)`                  — IEEE-754 mantissa LSB, BF16/FP16/FP8 & rounding forensics
//! - `spectral_alpha(W)`                    — WeightWatcher / HTSR power-law alpha, stable/effective rank, Muon vs AdamW
//! - `subspace_lineage(Wa, Wb, k)`          — COLM spectral biometrics & top-k SVD subspace alignment
//! - `weight_decay_profile(W)`              — AdamW row-norm decay profiler & untouched/shrunk row finder
//! - `diff_rank_audit(W_base, W_mod, tol)`  — low-rank diff SVD (detect Wisp/LoRA/ROME/MEMIT/SFT/backdoor)

use crate::interp::{err, Interp, R};
use crate::tensor::{Tag, Tensor};
use crate::value::Value;
use indexmap::IndexMap;
use rayon::prelude::*;
use std::f64::consts::PI;
use wisp_syntax::Span;

pub const NAMES: &[&str] = &[
    "philox4x32_10",
    "philox_gpu_probe",
    "philox_block_probe",
    "curand_sfu_match",
    "bf16_mantissa_comb",
    "mantissa_profile",
    "spectral_alpha",
    "subspace_lineage",
    "weight_decay_profile",
    "diff_rank_audit",
];

// ===========================================================================
// 1. Exact NVIDIA cuRAND Philox4x32-10 PRNG + GPU SM-Stride Fingerprinting
// ===========================================================================

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Standard 10-round Philox4x32-10 bijection (matches NVIDIA cuRAND & PyTorch CUDA).
#[inline]
pub fn philox4x32_10_block(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut c = ctr;
    let mut k = key;
    for _ in 0..10 {
        let p0 = (PHILOX_M0 as u64) * (c[0] as u64);
        let p1 = (PHILOX_M1 as u64) * (c[2] as u64);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
        k[0] = k[0].wrapping_add(PHILOX_W0);
        k[1] = k[1].wrapping_add(PHILOX_W1);
    }
    c
}

/// Converts a 4-word Philox output into 4 standard-normal floats via Box-Muller (cuRAND convention).
#[inline]
pub fn philox_box_muller_4(words: [u32; 4]) -> [f64; 4] {
    // Map u32 to (0, 1] avoiding log(0)
    const SCALE: f64 = 1.0 / 4294967296.0;
    let u0 = ((words[0] as f64) + 0.5) * SCALE;
    let u1 = ((words[1] as f64) + 0.5) * SCALE;
    let u2 = ((words[2] as f64) + 0.5) * SCALE;
    let u3 = ((words[3] as f64) + 0.5) * SCALE;
    let r0 = (-2.0 * u0.ln()).sqrt();
    let t0 = 2.0 * PI * u1;
    let r1 = (-2.0 * u2.ln()).sqrt();
    let t1 = 2.0 * PI * u3;
    // NVIDIA cuRAND `curand_box_muller` / PyTorch CUDA convention: sin first, cos second.
    [r0 * t0.sin(), r0 * t0.cos(), r1 * t1.sin(), r1 * t1.cos()]
}

/// Generates `n` Box-Muller normal values at linear indices `start_idx..start_idx+n`
/// under a PyTorch CUDA grid of `grid_threads` (`SMs * 2048`) and base `philox_offset`
/// (in element units, matching PyTorch `PhiloxCudaState` where `offset` advances in multiples of 4).
pub fn philox_strided_normals_offset(
    seed: u64,
    start_idx: usize,
    n: usize,
    grid_threads: usize,
    philox_offset: u64,
) -> Vec<f64> {
    let key = [(seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32];
    let g = grid_threads.max(1);
    let base_blk = philox_offset / 4;
    let mut out = vec![0.0f64; n];
    if n >= 512 {
        out.par_iter_mut().enumerate().for_each(|(j, slot)| {
            let idx = start_idx + j;
            let tid = (idx % g) as u32;
            let step = (idx / g) as u64;
            let blk_ctr = base_blk.wrapping_add(step / 4);
            let blk = philox4x32_10_block(
                [blk_ctr as u32, (blk_ctr >> 32) as u32, tid, 0],
                key,
            );
            let z = philox_box_muller_4(blk);
            *slot = z[(step % 4) as usize];
        });
    } else {
        for (j, slot) in out.iter_mut().enumerate() {
            let idx = start_idx + j;
            let tid = (idx % g) as u32;
            let step = (idx / g) as u64;
            let blk_ctr = base_blk.wrapping_add(step / 4);
            let blk = philox4x32_10_block(
                [blk_ctr as u32, (blk_ctr >> 32) as u32, tid, 0],
                key,
            );
            let z = philox_box_muller_4(blk);
            *slot = z[(step % 4) as usize];
        }
    }
    out
}

/// Generates `n` Box-Muller normal values at `philox_offset = 0`.
pub fn philox_strided_normals(seed: u64, start_idx: usize, n: usize, grid_threads: usize) -> Vec<f64> {
    philox_strided_normals_offset(seed, start_idx, n, grid_threads, 0)
}

/// Known NVIDIA GPU SM counts and their PyTorch CUDA initialization thread grid (`SMs * 2048`).
const GPU_SIGNATURES: &[(&str, usize)] = &[
    ("H20 (78 SMs)", 78),
    ("A100/A800 (108 SMs)", 108),
    ("RTX_4090 (128 SMs)", 128),
    ("H100/H800/H200 (132 SMs)", 132),
    ("L40S/RTX_6000Ada (142 SMs)", 142),
    ("B200/B300 (148 SMs)", 148),
    ("GB200/GB300 (152 SMs)", 152),
    ("RTX_5090 (170 SMs)", 170),
];

/// Extended 22-layout GPU table matching Checkpoint Forensics 2 (Dec 2026) multi-layout probes.
const GPU_SIGNATURES_22: &[(&str, usize)] = &[
    ("T4 (40 SMs)", 40),
    ("L4 (58 SMs)", 58),
    ("A10/A10G (72 SMs)", 72),
    ("H20 (78 SMs)", 78),
    ("V100 (80 SMs)", 80),
    ("A30 (56 SMs)", 56),
    ("RTX_3090 (82 SMs)", 82),
    ("RTX_4080 (76 SMs)", 76),
    ("A40/A6000 (84 SMs)", 84),
    ("H100_PCIe (114 SMs)", 114),
    ("A100/A800 (108 SMs)", 108),
    ("RTX_4090 (128 SMs)", 128),
    ("H100/H800/H200 (132 SMs)", 132),
    ("L40S/RTX_6000Ada (142 SMs)", 142),
    ("B200/B300 (148 SMs)", 148),
    ("GB200/GB300 (152 SMs)", 152),
    ("RTX_5090 (170 SMs)", 170),
    ("B100_136 (136 SMs)", 136),
    ("Custom_144 (144 SMs)", 144),
    ("Custom_160 (160 SMs)", 160),
    ("Custom_168 (168 SMs)", 168),
    ("MI300X_304 (304 CUs)", 304),
];

/// Single-precision `f32` Box-Muller (approximating NVIDIA `curand_normal4` SFU path).
#[inline]
pub fn philox_box_muller_4_f32(words: [u32; 4]) -> [f32; 4] {
    const SCALE: f32 = 1.0f32 / 4294967296.0f32;
    const TWO_PI: f32 = std::f32::consts::TAU;
    let u0 = ((words[0] as f32) + 0.5f32) * SCALE;
    let u1 = ((words[1] as f32) + 0.5f32) * SCALE;
    let u2 = ((words[2] as f32) + 0.5f32) * SCALE;
    let u3 = ((words[3] as f32) + 0.5f32) * SCALE;
    let r0 = (-2.0f32 * u0.ln()).sqrt();
    let t0 = TWO_PI * u1;
    let r1 = (-2.0f32 * u2.ln()).sqrt();
    let t1 = TWO_PI * u3;
    // NVIDIA cuRAND `curand_normal4` convention: sin first, cos second.
    [r0 * t0.sin(), r0 * t0.cos(), r1 * t1.sin(), r1 * t1.cos()]
}

#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

/// Streaming zero-allocation Pearson correlation between pre-centered `target` (with precomputed `target_norm`)
/// and a Philox4x32-10 strided normal stream at `(seed, start_idx, grid_threads, philox_offset)`.
fn philox_stream_corr(
    target: &[f64],
    target_norm: f64,
    seed: u64,
    start_idx: usize,
    grid_threads: usize,
    philox_offset: u64,
) -> f64 {
    let n = target.len();
    if n < 2 || target_norm <= 0.0 {
        return 0.0;
    }
    let key = [(seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32];
    let g = grid_threads.max(1);
    let base_blk = philox_offset / 4;
    let chunk = 4096usize;
    let (dot, sum_y, sum_y2) = target
        .par_chunks(chunk)
        .enumerate()
        .map(|(ci, slice)| {
            let base_j = ci * chunk;
            let mut d = 0.0f64;
            let mut sy = 0.0f64;
            let mut sy2 = 0.0f64;
            for (k, &x) in slice.iter().enumerate() {
                let idx = start_idx + base_j + k;
                let tid = (idx % g) as u32;
                let step = (idx / g) as u64;
                let blk_ctr = base_blk.wrapping_add(step / 4);
                let blk = philox4x32_10_block(
                    [blk_ctr as u32, (blk_ctr >> 32) as u32, tid, 0],
                    key,
                );
                let z = philox_box_muller_4(blk)[(step % 4) as usize];
                d += x * z;
                sy += z;
                sy2 += z * z;
            }
            (d, sy, sy2)
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    // target is already zero-mean (or close to zero-mean), so num = dot
    let var_y = (sum_y2 - (sum_y * sum_y) / (n as f64)).max(0.0);
    let den = target_norm * var_y.sqrt();
    if den <= 0.0 {
        0.0
    } else {
        (dot / den).abs()
    }
}

fn pearson_abs(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let ma = a[..n].iter().sum::<f64>() / (n as f64);
    let mb = b[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for i in 0..n {
        let xa = a[i] - ma;
        let xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = (da * db).sqrt();
    if den == 0.0 {
        0.0
    } else {
        (num / den).abs()
    }
}

// ===========================================================================
// 2. Symmetric Jacobi Eigensolver (pure Rust, for Gram matrices)
// ===========================================================================

/// Computes eigenvalues (descending) and eigenvectors of an `m x m` symmetric matrix
/// using cyclic Jacobi rotations.
fn symmetric_eigen(mat: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }
    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut off_max = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                if apq.abs() > off_max {
                    off_max = apq.abs();
                }
                if apq.abs() < 1e-13 {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for r in 0..m {
                    if r != p && r != q {
                        let arp = a[r * m + p];
                        let arq = a[r * m + q];
                        a[r * m + p] = c * arp - s * arq;
                        a[p * m + r] = a[r * m + p];
                        a[r * m + q] = s * arp + c * arq;
                        a[q * m + r] = a[r * m + q];
                    }
                    let vrp = v[r * m + p];
                    let vrq = v[r * m + q];
                    v[r * m + p] = c * vrp - s * vrq;
                    v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
        if off_max < 1e-12 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| {
        a[j * m + j]
            .partial_cmp(&a[i * m + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let evals: Vec<f64> = order.iter().map(|&i| a[i * m + i].max(0.0)).collect();
    let mut evecs = vec![0.0f64; m * m];
    for (col_new, &col_old) in order.iter().enumerate() {
        for r in 0..m {
            evecs[r * m + col_new] = v[r * m + col_old];
        }
    }
    (evals, evecs)
}

/// Computes Gram matrix (`m x m`, where `m = min(rows, cols)`) and its sorted eigenvalues/vectors.
/// Returns `(evals_desc, right_evecs_if_cols_le_rows, is_right_space)`.
fn gram_eigen(t: &Tensor) -> Result<(Vec<f64>, Vec<f64>, usize, usize, bool), String> {
    if t.shape.len() != 2 {
        return Err(format!("expected 2D matrix, got shape {:?}", t.shape));
    }
    let (r, c) = (t.shape[0], t.shape[1]);
    if r == 0 || c == 0 {
        return Err("matrix must be non-empty".into());
    }
    if c <= r {
        // Compute G = W^T W (c x c)
        let mut g = vec![0.0f64; c * c];
        g.par_chunks_mut(c).enumerate().for_each(|(i, row_out)| {
            for j in i..c {
                let mut acc = 0.0;
                for k in 0..r {
                    acc += t.data[k * c + i] * t.data[k * c + j];
                }
                row_out[j] = acc;
            }
        });
        for i in 0..c {
            for j in 0..i {
                g[i * c + j] = g[j * c + i];
            }
        }
        let (ev, vecs) = symmetric_eigen(&g, c);
        Ok((ev, vecs, r, c, true))
    } else {
        // Compute G = W W^T (r x r)
        let mut g = vec![0.0f64; r * r];
        g.par_chunks_mut(r).enumerate().for_each(|(i, row_out)| {
            let ri = &t.data[i * c..(i + 1) * c];
            for j in i..r {
                let rj = &t.data[j * c..(j + 1) * c];
                let mut acc = 0.0;
                for k in 0..c {
                    acc += ri[k] * rj[k];
                }
                row_out[j] = acc;
            }
        });
        for i in 0..r {
            for j in 0..i {
                g[i * r + j] = g[j * r + i];
            }
        }
        let (ev, vecs) = symmetric_eigen(&g, r);
        Ok((ev, vecs, r, c, false))
    }
}

/// Computes Hill / Clauset-Shalizi-Newman MLE power-law exponent `alpha` for positive eigenvalues.
fn hill_powerlaw_alpha(evals_desc: &[f64]) -> (f64, f64) {
    let pos: Vec<f64> = evals_desc.iter().copied().filter(|&x| x > 1e-12).collect();
    if pos.len() < 4 {
        return (f64::NAN, 0.0);
    }
    // Search xmin across the top 15%..80% of eigenvalues minimizing KS distance
    let n = pos.len();
    let min_tail = (n / 5).max(4);
    let max_tail = ((n * 4) / 5).max(min_tail).min(n);
    let mut best_ks = f64::INFINITY;
    let mut best_alpha = 2.0;
    let mut best_xmin = pos[min_tail - 1];

    for k in min_tail..=max_tail {
        let xmin = pos[k - 1];
        if xmin <= 0.0 {
            continue;
        }
        let sum_log: f64 = pos[..k].iter().map(|&x| (x / xmin).ln()).sum();
        if sum_log <= 1e-12 {
            continue;
        }
        let alpha = 1.0 + (k as f64) / sum_log;
        // Compute KS statistic against Pareto(xmin, alpha)
        let mut ks = 0.0f64;
        for (i, &x) in pos[..k].iter().enumerate() {
            let emp_cdf = 1.0 - (i as f64) / (k as f64);
            let theo_cdf = 1.0 - (x / xmin).powf(1.0 - alpha);
            let d = (emp_cdf - theo_cdf).abs();
            if d > ks {
                ks = d;
            }
        }
        if ks < best_ks {
            best_ks = ks;
            best_alpha = alpha;
            best_xmin = xmin;
        }
    }
    (best_alpha, best_xmin)
}

// ===========================================================================
// 3. Builtin Dispatcher
// ===========================================================================

fn expect_tensor<'a>(v: &'a Value, what: &str, span: Span) -> R<&'a Tensor> {
    match v {
        Value::Arr(t) => Ok(t),
        _ => Err(err("E-TYPE", format!("{what} must be a numeric array/matrix"), span)),
    }
}

fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Arr(t) if t.data.len() == 1 => Some(t.data[0]),
        _ => None,
    }
}

fn expect_num(v: &Value, what: &str, span: Span) -> R<f64> {
    as_f64(v).ok_or_else(|| err("E-TYPE", format!("{what} must be a scalar number"), span))
}

pub fn call(_it: &mut Interp, name: &str, a: &[Value], span: Span) -> R<Vec<Value>> {
    match name {
        // philox4x32_10(seed, start_idx, n [, grid_threads [, philox_offset]])
        "philox4x32_10" => {
            if a.len() < 3 || a.len() > 5 {
                return Err(err(
                    "E-ARITY",
                    "philox4x32_10(seed, start_idx, n [, grid_threads [, philox_offset]]) takes 3 to 5 arguments",
                    span,
                ));
            }
            let seed = expect_num(&a[0], "seed", span)? as u64;
            let start = expect_num(&a[1], "start_idx", span)? as usize;
            let n = expect_num(&a[2], "n", span)? as usize;
            let g = if a.len() >= 4 {
                expect_num(&a[3], "grid_threads", span)? as usize
            } else {
                132 * 2048 // default H100 grid
            };
            let philox_offset = if a.len() == 5 {
                expect_num(&a[4], "philox_offset", span)? as u64
            } else {
                0
            };
            let vals = philox_strided_normals_offset(seed, start, n, g, philox_offset);
            Ok(vec![Value::Arr(Tensor::new(vec![1, n], vals, Tag::Lit))])
        }

        // philox_gpu_probe(W, row_idx, seeds [, linear_offset [, extra_sm_counts [, philox_offsets]]])
        "philox_gpu_probe" => {
            if a.len() < 3 || a.len() > 6 {
                return Err(err(
                    "E-ARITY",
                    "philox_gpu_probe(W, row_idx, seeds [, linear_offset [, sm_counts [, philox_offsets]]]) takes 3 to 6 arguments",
                    span,
                ));
            }
            let w = expect_tensor(&a[0], "W", span)?;
            if w.shape.len() != 2 {
                return Err(err("E-SHAPE", "W must be a 2D matrix", span));
            }
            let (rows, cols) = (w.shape[0], w.shape[1]);
            let row_idx = expect_num(&a[1], "row_idx", span)? as usize;
            if row_idx >= rows {
                return Err(err(
                    "E-INDEX",
                    format!("row_idx {row_idx} out of bounds for {rows} rows"),
                    span,
                ));
            }
            let seeds_t = expect_tensor(&a[2], "seeds", span)?;
            let seeds: Vec<u64> = seeds_t.data.iter().map(|&x| x as u64).collect();
            let start_idx = if a.len() >= 4 {
                expect_num(&a[3], "linear_offset", span)? as usize
            } else {
                row_idx * cols
            };

            let mut candidates: Vec<(String, usize)> = GPU_SIGNATURES
                .iter()
                .map(|&(label, sms)| (label.to_string(), sms))
                .collect();
            if a.len() >= 5 {
                let extra = expect_tensor(&a[4], "sm_counts", span)?;
                for &s in &extra.data {
                    let sms = s as usize;
                    if sms > 0 {
                        candidates.push((format!("Custom ({sms} SMs)"), sms));
                    }
                }
            }
            let philox_offsets: Vec<u64> = if a.len() == 6 {
                let off_t = expect_tensor(&a[5], "philox_offsets", span)?;
                if off_t.data.is_empty() {
                    vec![0]
                } else {
                    off_t.data.iter().map(|&x| x as u64).collect()
                }
            } else {
                vec![0]
            };

            let target_row = &w.data[row_idx * cols..(row_idx + 1) * cols];
            let use_screen = philox_offsets.len() > 1 && cols >= 128;
            let screen_n = 32usize.min(cols);

            // Search all (candidate_gpu, seed, philox_offset) triples in parallel
            let mut triples: Vec<(usize, u64, u64)> =
                Vec::with_capacity(candidates.len() * seeds.len() * philox_offsets.len());
            for ci in 0..candidates.len() {
                for &s in &seeds {
                    for &po in &philox_offsets {
                        triples.push((ci, s, po));
                    }
                }
            }

            let results: Vec<(f64, usize, u64, u64)> = triples
                .par_iter()
                .map(|&(ci, seed, po)| {
                    let sms = candidates[ci].1;
                    let g = sms * 2048;
                    if use_screen {
                        let sim_s = philox_strided_normals_offset(seed, start_idx, screen_n, g, po);
                        let sc = pearson_abs(&target_row[..screen_n], &sim_s);
                        if sc < 0.32 {
                            return (0.0, ci, seed, po);
                        }
                    }
                    let sim = philox_strided_normals_offset(seed, start_idx, cols, g, po);
                    let corr = pearson_abs(target_row, &sim);
                    (corr, ci, seed, po)
                })
                .collect();

            let mut best = (0.0f64, 0usize, 0u64, 0u64);
            let mut per_gpu_best: IndexMap<String, Value> = IndexMap::new();
            for &(corr, ci, seed, po) in &results {
                if corr > best.0 {
                    best = (corr, ci, seed, po);
                }
                let label = &candidates[ci].0;
                let prev = per_gpu_best
                    .get(label)
                    .and_then(as_f64)
                    .unwrap_or(-1.0);
                if corr > prev {
                    per_gpu_best.insert(label.clone(), Value::num(corr));
                }
            }

            // Null expectation for random Gaussian correlation of length `cols` is ~sqrt(2/(pi*cols))
            let noise_floor = (2.0 / (PI * (cols as f64))).sqrt();
            let z_score = if noise_floor > 0.0 {
                best.0 * (cols as f64).sqrt()
            } else {
                0.0
            };
            let detected = best.0 > 0.35 && z_score > 6.0;

            let mut m = IndexMap::new();
            m.insert("detected".into(), Value::boolean(detected));
            m.insert("best_gpu".into(), Value::str(&candidates[best.1].0));
            m.insert("best_sm_count".into(), Value::num(candidates[best.1].1 as f64));
            m.insert(
                "best_grid_threads".into(),
                Value::num((candidates[best.1].1 * 2048) as f64),
            );
            m.insert("best_seed".into(), Value::num(best.2 as f64));
            m.insert("best_philox_offset".into(), Value::num(best.3 as f64));
            m.insert("best_corr".into(), Value::num(best.0));
            m.insert("z_score".into(), Value::num(z_score));
            m.insert("scores".into(), Value::strukt(per_gpu_best));
            Ok(vec![Value::strukt(m)])
        }

        // mantissa_profile(W)
        "mantissa_profile" => {
            if a.len() != 1 {
                return Err(err("E-ARITY", "mantissa_profile(W) takes 1 argument", span));
            }
            let w = expect_tensor(&a[0], "W", span)?;
            let n = w.data.len();
            if n == 0 {
                return Err(err("E-SHAPE", "W must be non-empty", span));
            }
            let mut n_zero = 0usize;
            let mut n_subnormal = 0usize;
            let mut n_bf16_exact = 0usize;
            let mut n_fp16_exact = 0usize;
            let mut lsb_ones = 0usize;
            let mut bf16_lsb_ones = 0usize;
            let mut uniq = std::collections::HashSet::with_capacity(n.min(65536));

            for &v in &w.data {
                let f = v as f32;
                let bits = f.to_bits();
                let exp = (bits >> 23) & 0xFF;
                let mant = bits & 0x007F_FFFF;
                if uniq.len() < 65536 {
                    uniq.insert(bits);
                }
                if (bits & 0x7FFF_FFFF) == 0 {
                    n_zero += 1;
                    n_bf16_exact += 1;
                    n_fp16_exact += 1;
                    continue;
                }
                if exp == 0 {
                    n_subnormal += 1;
                }
                if (mant & 0xFFFF) == 0 {
                    n_bf16_exact += 1;
                }
                if (mant & 0x1FFF) == 0 {
                    n_fp16_exact += 1;
                }
                if (bits & 1) != 0 {
                    lsb_ones += 1;
                }
                if ((bits >> 16) & 1) != 0 {
                    bf16_lsb_ones += 1;
                }
            }

            let nf = n as f64;
            let bf16_frac = (n_bf16_exact as f64) / nf;
            let fp16_frac = (n_fp16_exact as f64) / nf;
            let zero_frac = (n_zero as f64) / nf;
            let subnormal_frac = (n_subnormal as f64) / nf;
            let lsb_bias = ((lsb_ones as f64) / nf - 0.5).abs();
            let bf16_lsb_bias = ((bf16_lsb_ones as f64) / nf - 0.5).abs();
            let uniq_ratio = (uniq.len() as f64) / (n.min(65536) as f64);

            let precision_class = if uniq.len() <= 256 && n >= 512 {
                "FP8-or-LowBit-Quantized"
            } else if bf16_frac >= 0.999 {
                "BF16"
            } else if fp16_frac >= 0.999 {
                "FP16"
            } else {
                "FP32-or-Dequantized"
            };

            let mut m = IndexMap::new();
            m.insert("precision_class".into(), Value::str(precision_class));
            m.insert("bf16_exact_frac".into(), Value::num(bf16_frac));
            m.insert("fp16_exact_frac".into(), Value::num(fp16_frac));
            m.insert("zero_frac".into(), Value::num(zero_frac));
            m.insert("subnormal_frac".into(), Value::num(subnormal_frac));
            m.insert("lsb_bias".into(), Value::num(lsb_bias));
            m.insert("bf16_lsb_bias".into(), Value::num(bf16_lsb_bias));
            m.insert("unique_ratio".into(), Value::num(uniq_ratio));
            m.insert("n_elements".into(), Value::num(nf));
            Ok(vec![Value::strukt(m)])
        }

        // spectral_alpha(W)
        "spectral_alpha" => {
            if a.len() != 1 {
                return Err(err("E-ARITY", "spectral_alpha(W) takes 1 argument", span));
            }
            let w = expect_tensor(&a[0], "W", span)?;
            let (evals, _vecs, r, c, _) = gram_eigen(w).map_err(|m| err("E-SHAPE", m, span))?;
            let (alpha, xmin) = hill_powerlaw_alpha(&evals);
            let svals: Vec<f64> = evals.iter().map(|&e| e.sqrt()).collect();
            let s_max = svals.first().copied().unwrap_or(0.0);
            let s_min = svals
                .iter()
                .rev()
                .copied()
                .find(|&s| s > 1e-12)
                .unwrap_or(0.0);
            let energy: f64 = evals.iter().sum();
            let stable_rank = if s_max > 0.0 {
                energy / (s_max * s_max)
            } else {
                0.0
            };
            // Roy-Vetterli effective rank from normalized singular values
            let sum_s: f64 = svals.iter().sum();
            let eff_rank = if sum_s > 0.0 {
                let h: f64 = svals
                    .iter()
                    .filter(|&&s| s > 0.0)
                    .map(|&s| {
                        let p = s / sum_s;
                        -p * p.ln()
                    })
                    .sum();
                h.exp()
            } else {
                0.0
            };
            let cond = if s_min > 0.0 { s_max / s_min } else { f64::INFINITY };
            let q_aspect = (r.max(c) as f64) / (r.min(c) as f64);
            let flat_ratio = eff_rank / (r.min(c) as f64);

            let health = if flat_ratio > 0.85 && cond < 5.0 {
                "flat-isometric (Muon-like or random-init)"
            } else if alpha.is_nan() {
                "degenerate"
            } else if alpha < 2.0 {
                "overtrained-heavy-tail"
            } else if alpha <= 6.0 {
                "well-trained (HTSR)"
            } else {
                "underfit-or-bulk-dominated"
            };

            let mut m = IndexMap::new();
            m.insert("alpha".into(), Value::num(alpha));
            m.insert("xmin".into(), Value::num(xmin));
            m.insert("stable_rank".into(), Value::num(stable_rank));
            m.insert("effective_rank".into(), Value::num(eff_rank));
            m.insert("condition_number".into(), Value::num(cond));
            m.insert("spectral_energy".into(), Value::num(energy));
            m.insert("aspect_ratio".into(), Value::num(q_aspect));
            m.insert("flatness_ratio".into(), Value::num(flat_ratio));
            m.insert("health".into(), Value::str(health));
            m.insert(
                "singular_values".into(),
                Value::Arr(Tensor::new(vec![1, svals.len()], svals, Tag::Lit)),
            );
            Ok(vec![Value::strukt(m)])
        }

        // subspace_lineage(Wa, Wb [, k])
        "subspace_lineage" => {
            if a.len() < 2 || a.len() > 3 {
                return Err(err(
                    "E-ARITY",
                    "subspace_lineage(Wa, Wb [, k]) takes 2 or 3 arguments",
                    span,
                ));
            }
            let wa = expect_tensor(&a[0], "Wa", span)?;
            let wb = expect_tensor(&a[1], "Wb", span)?;
            if wa.shape != wb.shape || wa.shape.len() != 2 {
                return Err(err(
                    "E-SHAPE",
                    format!(
                        "Wa and Wb must be 2D matrices of identical shape (got {:?} vs {:?})",
                        wa.shape, wb.shape
                    ),
                    span,
                ));
            }
            let (eva, veca, r, c, _) = gram_eigen(wa).map_err(|m| err("E-SHAPE", m, span))?;
            let (evb, vecb, _, _, _) = gram_eigen(wb).map_err(|m| err("E-SHAPE", m, span))?;
            let dim = r.min(c);
            let k = if a.len() == 3 {
                (expect_num(&a[2], "k", span)? as usize).clamp(1, dim)
            } else {
                dim.min(16)
            };

            // Subspace overlap: ||Va_k^T Vb_k||_F^2 / k
            let mut overlap = 0.0f64;
            for i in 0..k {
                for j in 0..k {
                    let mut dot = 0.0;
                    for t in 0..dim {
                        dot += veca[t * dim + i] * vecb[t * dim + j];
                    }
                    overlap += dot * dot;
                }
            }
            overlap /= k as f64;

            // Spectral cosine similarity
            let sa: Vec<f64> = eva.iter().map(|&e| e.sqrt()).collect();
            let sb: Vec<f64> = evb.iter().map(|&e| e.sqrt()).collect();
            let dot_s: f64 = sa.iter().zip(sb.iter()).map(|(x, y)| x * y).sum();
            let na: f64 = sa.iter().map(|x| x * x).sum::<f64>().sqrt();
            let nb: f64 = sb.iter().map(|x| x * x).sum::<f64>().sqrt();
            let spec_cos = if na > 0.0 && nb > 0.0 {
                dot_s / (na * nb)
            } else {
                0.0
            };

            // Relative Frobenius diff
            let diff_sq: f64 = wa
                .data
                .par_iter()
                .zip(wb.data.par_iter())
                .map(|(&x, &y)| {
                    let d = y - x;
                    d * d
                })
                .sum();
            let norm_a: f64 = wa.data.par_iter().map(|&x| x * x).sum::<f64>().sqrt();
            let rel_diff = if norm_a > 0.0 {
                diff_sq.sqrt() / norm_a
            } else {
                0.0
            };

            let verdict = if rel_diff < 1e-9 {
                "identical"
            } else if overlap > 0.85 && rel_diff < 0.35 {
                "same-lineage-finetune"
            } else if overlap > 0.50 {
                "related-or-heavy-continual-pretrain"
            } else {
                "independent"
            };

            let mut m = IndexMap::new();
            m.insert("subspace_overlap".into(), Value::num(overlap));
            m.insert("spectral_cosine".into(), Value::num(spec_cos));
            m.insert("relative_diff".into(), Value::num(rel_diff));
            m.insert("k".into(), Value::num(k as f64));
            m.insert("verdict".into(), Value::str(verdict));
            Ok(vec![Value::strukt(m)])
        }

        // weight_decay_profile(W [, top_k_shrunk])
        "weight_decay_profile" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err(
                    "E-ARITY",
                    "weight_decay_profile(W [, k]) takes 1 or 2 arguments",
                    span,
                ));
            }
            let w = expect_tensor(&a[0], "W", span)?;
            if w.shape.len() != 2 {
                return Err(err("E-SHAPE", "W must be a 2D matrix", span));
            }
            let (rows, cols) = (w.shape[0], w.shape[1]);
            let k = if a.len() == 2 {
                (expect_num(&a[1], "k", span)? as usize).min(rows)
            } else {
                rows.min(16)
            };
            let norms: Vec<f64> = (0..rows)
                .into_par_iter()
                .map(|r| {
                    let s = &w.data[r * cols..(r + 1) * cols];
                    s.iter().map(|&x| x * x).sum::<f64>().sqrt()
                })
                .collect();
            let mut order: Vec<usize> = (0..rows).collect();
            order.sort_by(|&i, &j| {
                norms[i]
                    .partial_cmp(&norms[j])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let pct = |p: f64| -> f64 {
                let idx = ((p * ((rows - 1) as f64)).round() as usize).min(rows - 1);
                norms[order[idx]]
            };
            let mean = norms.iter().sum::<f64>() / (rows as f64);
            let var = norms.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (rows as f64);
            let std = var.sqrt();
            let p05 = pct(0.05);
            let med = pct(0.50);
            let p95 = pct(0.95);
            let shrinkage_ratio = if med > 0.0 { p05 / med } else { 0.0 };
            let shrunk_idx: Vec<f64> = order[..k].iter().map(|&i| i as f64).collect();

            let mut m = IndexMap::new();
            m.insert("min".into(), Value::num(norms[order[0]]));
            m.insert("p05".into(), Value::num(p05));
            m.insert("median".into(), Value::num(med));
            m.insert("p95".into(), Value::num(p95));
            m.insert("max".into(), Value::num(norms[order[rows - 1]]));
            m.insert("mean".into(), Value::num(mean));
            m.insert("std".into(), Value::num(std));
            m.insert("shrinkage_ratio".into(), Value::num(shrinkage_ratio));
            m.insert(
                "shrunk_rows".into(),
                Value::Arr(Tensor::new(vec![1, k], shrunk_idx, Tag::Lit)),
            );
            Ok(vec![Value::strukt(m)])
        }

        // diff_rank_audit(W_base, W_mod [, energy_tol])
        "diff_rank_audit" => {
            if a.len() < 2 || a.len() > 3 {
                return Err(err(
                    "E-ARITY",
                    "diff_rank_audit(W_base, W_mod [, energy_tol]) takes 2 or 3 arguments",
                    span,
                ));
            }
            let wb = expect_tensor(&a[0], "W_base", span)?;
            let wm = expect_tensor(&a[1], "W_mod", span)?;
            if wb.shape != wm.shape || wb.shape.len() != 2 {
                return Err(err(
                    "E-SHAPE",
                    "W_base and W_mod must be 2D matrices of identical shape",
                    span,
                ));
            }
            let tol = if a.len() == 3 {
                expect_num(&a[2], "energy_tol", span)?.clamp(0.5, 0.999999)
            } else {
                0.99
            };
            let diff_data: Vec<f64> = wb
                .data
                .par_iter()
                .zip(wm.data.par_iter())
                .map(|(&b, &m)| m - b)
                .collect();
            let diff_t = Tensor::new(wb.shape.clone(), diff_data, Tag::W);
            let diff_frob = diff_t.data.par_iter().map(|&x| x * x).sum::<f64>().sqrt();
            let base_frob = wb.data.par_iter().map(|&x| x * x).sum::<f64>().sqrt();
            let rel_change = if base_frob > 0.0 {
                diff_frob / base_frob
            } else {
                0.0
            };

            let (evals, _, r, c, _) = gram_eigen(&diff_t).map_err(|m| err("E-SHAPE", m, span))?;
            let total_e: f64 = evals.iter().sum();
            let svals: Vec<f64> = evals.iter().map(|&e| e.sqrt()).collect();
            let mut cum = 0.0;
            let mut num_rank = 0usize;
            if total_e > 1e-24 {
                for &e in &evals {
                    cum += e;
                    num_rank += 1;
                    if cum / total_e >= tol {
                        break;
                    }
                }
            }
            let top5_frac = if total_e > 1e-24 {
                evals.iter().take(5).sum::<f64>() / total_e
            } else {
                0.0
            };
            let min_dim = r.min(c);
            let edit_type = if diff_frob < 1e-12 {
                "zero-edit"
            } else if num_rank == 1 {
                "rank-1 (ROME/single-vector)"
            } else if num_rank <= 8 {
                "ultra-low-rank (Wisp/MEMIT)"
            } else if num_rank <= 64 && num_rank < min_dim / 2 {
                "low-rank (LoRA/PEFT)"
            } else {
                "full-rank (SFT/RL)"
            };

            let mut m = IndexMap::new();
            m.insert("diff_frob".into(), Value::num(diff_frob));
            m.insert("relative_change".into(), Value::num(rel_change));
            m.insert("numerical_rank".into(), Value::num(num_rank as f64));
            m.insert("top5_energy_frac".into(), Value::num(top5_frac));
            m.insert("edit_type".into(), Value::str(edit_type));
            m.insert(
                "singular_values".into(),
                Value::Arr(Tensor::new(vec![1, svals.len()], svals, Tag::Lit)),
            );
            Ok(vec![Value::strukt(m)])
        }

        // philox_block_probe(W, row_start, seeds, philox_offsets [, sm_counts [, col_demean]])
        // Checkpoint Forensics 2 (Dec 2026) multi-row block probe:
        // subtracts column means to expose weak surviving initialization traces (0.002..0.055)
        // across millions of elements, tests 22 GPU SM layouts, and runs built-in negative controls.
        "philox_block_probe" => {
            if a.len() < 4 || a.len() > 6 {
                return Err(err(
                    "E-ARITY",
                    "philox_block_probe(W, row_start, seeds, philox_offsets [, sm_counts [, col_demean]]) takes 4 to 6 arguments",
                    span,
                ));
            }
            let w = expect_tensor(&a[0], "W", span)?;
            if w.shape.len() != 2 {
                return Err(err("E-SHAPE", "W must be a 2D matrix [rows, cols]", span));
            }
            let (rows, cols) = (w.shape[0], w.shape[1]);
            let row_start = expect_num(&a[1], "row_start", span)? as usize;
            let seeds_t = expect_tensor(&a[2], "seeds", span)?;
            let seeds: Vec<u64> = seeds_t.data.iter().map(|&x| x as u64).collect();
            let offs_t = expect_tensor(&a[3], "philox_offsets", span)?;
            let philox_offsets: Vec<u64> = if offs_t.data.is_empty() {
                vec![0]
            } else {
                offs_t.data.iter().map(|&x| x as u64).collect()
            };
            let mut candidates: Vec<(String, usize)> = GPU_SIGNATURES_22
                .iter()
                .map(|&(label, sms)| (label.to_string(), sms))
                .collect();
            if a.len() >= 5 {
                let extra = expect_tensor(&a[4], "sm_counts", span)?;
                if !extra.data.is_empty() {
                    candidates.clear();
                    for &s in &extra.data {
                        let sms = s as usize;
                        if sms > 0 {
                            let label = GPU_SIGNATURES_22
                                .iter()
                                .find(|&&(_, m)| m == sms)
                                .map(|&(l, _)| l.to_string())
                                .unwrap_or_else(|| format!("Custom ({sms} SMs)"));
                            candidates.push((label, sms));
                        }
                    }
                }
            }
            let col_demean = if a.len() == 6 {
                expect_num(&a[5], "col_demean", span)? != 0.0
            } else {
                true
            };

            let n_total = rows * cols;
            let linear_start = row_start * cols;

            // Prepare demeaned flattened target vector
            let mut target = w.data.clone();
            if col_demean && rows > 1 {
                let mut col_means = vec![0.0f64; cols];
                for r in 0..rows {
                    let row_slice = &target[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        col_means[c] += row_slice[c];
                    }
                }
                let inv_r = 1.0 / (rows as f64);
                for c in 0..cols {
                    col_means[c] *= inv_r;
                }
                target.par_chunks_mut(cols).for_each(|row_slice| {
                    for c in 0..cols {
                        row_slice[c] -= col_means[c];
                    }
                });
            }
            // Global zero-mean centering
            let g_mean = target.par_iter().sum::<f64>() / (n_total as f64);
            target.par_iter_mut().for_each(|x| *x -= g_mean);
            let target_norm = target.par_iter().map(|&x| x * x).sum::<f64>().sqrt();

            let mut triples: Vec<(usize, u64, u64)> =
                Vec::with_capacity(candidates.len() * seeds.len() * philox_offsets.len());
            for ci in 0..candidates.len() {
                for &s in &seeds {
                    for &po in &philox_offsets {
                        triples.push((ci, s, po));
                    }
                }
            }

            // 2-stage screening when searching many triples on a large block
            let screen_n = (65536usize).min(n_total);
            let use_screen = triples.len() > 32 && n_total > screen_n * 2;
            let screen_slice = &target[..screen_n];
            let screen_norm = screen_slice.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let screen_thresh = 3.2 / (screen_n as f64).sqrt();

            let results: Vec<(f64, usize, u64, u64)> = if use_screen {
                // Parallelize across triples during screening
                let survivors: Vec<(usize, u64, u64)> = triples
                    .par_iter()
                    .filter_map(|&(ci, seed, po)| {
                        let g = candidates[ci].1 * 2048;
                        let key = [(seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32];
                        let base_blk = po / 4;
                        let mut dot = 0.0f64;
                        let mut sy = 0.0f64;
                        let mut sy2 = 0.0f64;
                        for (j, &x) in screen_slice.iter().enumerate() {
                            let idx = linear_start + j;
                            let tid = (idx % g) as u32;
                            let step = (idx / g) as u64;
                            let blk_ctr = base_blk.wrapping_add(step / 4);
                            let blk = philox4x32_10_block(
                                [blk_ctr as u32, (blk_ctr >> 32) as u32, tid, 0],
                                key,
                            );
                            let z = philox_box_muller_4(blk)[(step % 4) as usize];
                            dot += x * z;
                            sy += z;
                            sy2 += z * z;
                        }
                        let vy = (sy2 - sy * sy / (screen_n as f64)).max(0.0);
                        let den = screen_norm * vy.sqrt();
                        let sc = if den > 0.0 { (dot / den).abs() } else { 0.0 };
                        if sc >= screen_thresh {
                            Some((ci, seed, po))
                        } else {
                            None
                        }
                    })
                    .collect();
                survivors
                    .into_iter()
                    .map(|(ci, seed, po)| {
                        let g = candidates[ci].1 * 2048;
                        let c = philox_stream_corr(&target, target_norm, seed, linear_start, g, po);
                        (c, ci, seed, po)
                    })
                    .collect()
            } else {
                triples
                    .into_iter()
                    .map(|(ci, seed, po)| {
                        let g = candidates[ci].1 * 2048;
                        let c = philox_stream_corr(&target, target_norm, seed, linear_start, g, po);
                        (c, ci, seed, po)
                    })
                    .collect()
            };

            let mut best = (0.0f64, 0usize, seeds.first().copied().unwrap_or(0), philox_offsets[0]);
            let mut per_gpu_best: IndexMap<String, Value> = IndexMap::new();
            for &(corr, ci, seed, po) in &results {
                if corr > best.0 {
                    best = (corr, ci, seed, po);
                }
                let label = &candidates[ci].0;
                let prev = per_gpu_best
                    .get(label)
                    .and_then(as_f64)
                    .unwrap_or(-1.0);
                if corr > prev {
                    per_gpu_best.insert(label.clone(), Value::num(corr));
                }
            }

            // Built-in negative controls (Checkpoint Forensics 2 protocol)
            let best_g = candidates[best.1].1 * 2048;
            let ctrl_seed_m1 = philox_stream_corr(
                &target,
                target_norm,
                best.2.wrapping_sub(1),
                linear_start,
                best_g,
                best.3,
            );
            let ctrl_off_p4 = philox_stream_corr(
                &target,
                target_norm,
                best.2,
                linear_start,
                best_g,
                best.3.wrapping_add(4),
            );
            let z_score = best.0 * (n_total as f64).sqrt();
            let ctrl_max = ctrl_seed_m1.max(ctrl_off_p4);
            let detected = z_score > 6.0 && best.0 > 3.0 * ctrl_max.max(1e-6);

            let mut m = IndexMap::new();
            m.insert("detected".into(), Value::boolean(detected));
            m.insert("best_gpu".into(), Value::str(&candidates[best.1].0));
            m.insert("best_sm_count".into(), Value::num(candidates[best.1].1 as f64));
            m.insert("best_seed".into(), Value::num(best.2 as f64));
            m.insert("best_philox_offset".into(), Value::num(best.3 as f64));
            m.insert("best_corr".into(), Value::num(best.0));
            m.insert("z_score".into(), Value::num(z_score));
            m.insert("n_elements".into(), Value::num(n_total as f64));
            m.insert("ctrl_seed_minus1_corr".into(), Value::num(ctrl_seed_m1));
            m.insert("ctrl_offset_plus4_corr".into(), Value::num(ctrl_off_p4));
            m.insert("scores".into(), Value::strukt(per_gpu_best));
            Ok(vec![Value::strukt(m)])
        }

        // curand_sfu_match(W, seed, start_idx [, grid_threads [, philox_offset [, scale]]])
        // DeepSeek-V4.1-Flash NVIDIA curand_normal4 f32 vs IEEE f64 BF16 tie-breaker test.
        // Set grid_threads = 0 for linear (non-SM-strided) Philox stream.
        "curand_sfu_match" => {
            if a.len() < 3 || a.len() > 6 {
                return Err(err(
                    "E-ARITY",
                    "curand_sfu_match(W, seed, start_idx [, grid_threads [, philox_offset [, scale]]]) takes 3 to 6 arguments",
                    span,
                ));
            }
            let w = expect_tensor(&a[0], "W", span)?;
            let seed = expect_num(&a[1], "seed", span)? as u64;
            let start_idx = expect_num(&a[2], "start_idx", span)? as usize;
            let grid_threads = if a.len() >= 4 {
                expect_num(&a[3], "grid_threads", span)? as usize
            } else {
                0 // linear stream by default
            };
            let philox_offset = if a.len() >= 5 {
                expect_num(&a[4], "philox_offset", span)? as u64
            } else {
                0
            };
            let scale = if a.len() == 6 {
                expect_num(&a[5], "scale", span)?
            } else {
                // Estimate scale from target std
                let n = w.data.len() as f64;
                let mean = w.data.iter().sum::<f64>() / n;
                (w.data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n).sqrt()
            };

            let key = [(seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32];
            let base_blk = philox_offset / 4;
            let n = w.data.len();

            let (f32_hits, f64_hits, tb_total, tb_f32_wins, tb_f64_wins) = (0..n)
                .into_par_iter()
                .map(|j| {
                    let idx = start_idx + j;
                    let (blk, lane) = if grid_threads == 0 {
                        // Linear sequence: 4 consecutive values per Philox block
                        let blk_ctr = base_blk.wrapping_add((idx / 4) as u64);
                        (
                            philox4x32_10_block([blk_ctr as u32, (blk_ctr >> 32) as u32, 0, 0], key),
                            idx % 4,
                        )
                    } else {
                        let tid = (idx % grid_threads) as u32;
                        let step = (idx / grid_threads) as u64;
                        let blk_ctr = base_blk.wrapping_add(step / 4);
                        (
                            philox4x32_10_block([blk_ctr as u32, (blk_ctr >> 32) as u32, tid, 0], key),
                            (step % 4) as usize,
                        )
                    };
                    let z32 = philox_box_muller_4_f32(blk)[lane] * (scale as f32);
                    let z64 = (philox_box_muller_4(blk)[lane] * scale) as f32;
                    let b_obs = f32_to_bf16_rne(w.data[j] as f32);
                    let b32 = f32_to_bf16_rne(z32);
                    let b64 = f32_to_bf16_rne(z64);
                    let h32 = usize::from(b_obs == b32);
                    let h64 = usize::from(b_obs == b64);
                    if b32 != b64 {
                        (h32, h64, 1usize, h32, h64)
                    } else {
                        (h32, h64, 0usize, 0usize, 0usize)
                    }
                })
                .reduce(
                    || (0, 0, 0, 0, 0),
                    |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4),
                );

            let mut m = IndexMap::new();
            m.insert("n_elements".into(), Value::num(n as f64));
            m.insert("scale_used".into(), Value::num(scale));
            m.insert("f32_match_rate".into(), Value::num(f32_hits as f64 / n.max(1) as f64));
            m.insert("f64_match_rate".into(), Value::num(f64_hits as f64 / n.max(1) as f64));
            m.insert("tie_breaker_total".into(), Value::num(tb_total as f64));
            m.insert("tie_breaker_f32_wins".into(), Value::num(tb_f32_wins as f64));
            m.insert("tie_breaker_f64_wins".into(), Value::num(tb_f64_wins as f64));
            Ok(vec![Value::strukt(m)])
        }

        // bf16_mantissa_comb(W [, target_exp])
        // Detects missing BF16 mantissa bins (comb artifacts) caused by BF16 checkpoint reload
        // followed by post-training weight decay vs continuous FP32 master weights.
        "bf16_mantissa_comb" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err(
                    "E-ARITY",
                    "bf16_mantissa_comb(W [, target_exp]) takes 1 or 2 arguments",
                    span,
                ));
            }
            let w = expect_tensor(&a[0], "W", span)?;
            if w.data.is_empty() {
                return Err(err("E-SHAPE", "W must be non-empty", span));
            }
            let mut exp_counts = [0usize; 256];
            for &v in &w.data {
                let u16_bits = f32_to_bf16_rne(v as f32);
                let exp = ((u16_bits >> 7) & 0xFF) as usize;
                if exp > 0 && exp < 255 {
                    exp_counts[exp] += 1;
                }
            }
            let chosen_exp = if a.len() == 2 {
                (expect_num(&a[1], "target_exp", span)? as usize).clamp(1, 254)
            } else {
                // Auto-select peak populated exponent band
                (1..255).max_by_key(|&e| exp_counts[e]).unwrap_or(120)
            };

            let mut bins = [0usize; 128];
            let mut n_band = 0usize;
            let mut even_cnt = 0usize;
            for &v in &w.data {
                let u16_bits = f32_to_bf16_rne(v as f32);
                let exp = ((u16_bits >> 7) & 0xFF) as usize;
                if exp == chosen_exp {
                    let mant = (u16_bits & 0x7F) as usize;
                    bins[mant] += 1;
                    n_band += 1;
                    if mant % 2 == 0 {
                        even_cnt += 1;
                    }
                }
            }
            let missing_bins = bins.iter().filter(|&&c| c == 0).count();
            // Linear trend removal across mantissa 0..127 for residual chi2/dof
            let mean_b = (n_band as f64) / 128.0;
            let mut num_s = 0.0f64;
            let mut den_s = 0.0f64;
            for i in 0..128 {
                let di = (i as f64) - 63.5;
                num_s += di * ((bins[i] as f64) - mean_b);
                den_s += di * di;
            }
            let slope = if den_s > 0.0 { num_s / den_s } else { 0.0 };
            let mut chi2 = 0.0f64;
            for i in 0..128 {
                let pred = (mean_b + slope * ((i as f64) - 63.5)).max(1.0);
                let diff = (bins[i] as f64) - pred;
                chi2 += (diff * diff) / pred;
            }
            let resid_chi2_dof = chi2 / 126.0;
            let even_lsb = if n_band > 0 {
                (even_cnt as f64) / (n_band as f64)
            } else {
                0.5
            };
            let verdict = if missing_bins >= 3 && n_band >= 5000 || resid_chi2_dof > 8.0 {
                "bf16-reload-or-bf16-decay"
            } else {
                "fp32-master-single-export"
            };

            let mut m = IndexMap::new();
            m.insert("exponent".into(), Value::num(chosen_exp as f64));
            m.insert("n_in_band".into(), Value::num(n_band as f64));
            m.insert("missing_bins".into(), Value::num(missing_bins as f64));
            m.insert("resid_chi2_dof".into(), Value::num(resid_chi2_dof));
            m.insert("even_lsb".into(), Value::num(even_lsb));
            m.insert("verdict".into(), Value::str(verdict));
            Ok(vec![Value::strukt(m)])
        }

        _ => Err(err(
            "E-UNDEF",
            format!("unknown checkpoint_forensics builtin '{name}'"),
            span,
        )),
    }
}

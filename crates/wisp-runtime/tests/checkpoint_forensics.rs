use wisp_runtime::Interp;

fn run_wisp(code: &str) -> String {
    let program = wisp_syntax::parse(code).unwrap_or_else(|e| panic!("Parse error: {e:?}"));
    let mut it = Interp::new("forensics_test.wisp", code);
    it.echo = false;
    it.run(&program).unwrap_or_else(|e| panic!("Wisp error: {e:?}"));
    it.out
}

#[test]
fn detects_b200_sm148_gpu_from_decayed_untouched_row() {
    // Simulate an untouched vocab row at linear offset 1,024,000 (row 500 of 2048-dim embedding),
    // initialized on NVIDIA B200 (148 SMs -> 303,104 threads), seed 42,
    // then decayed by uniform AdamW weight decay (* 0.65).
    let code = r#"
        W = zeros(8, 256);
        lin_off = 1024000;
        b200_grid = 148 * 2048;
        init_row = philox4x32_10(42, lin_off, 256, b200_grid);
        decayed = init_row * 0.65;
        for c = 0..255
            W[5, c] = decayed[0, c];
        end

        res = philox_gpu_probe(W, 5, [0, 7, 42, 123], lin_off);
        assert(res.detected == 1, 'should detect B200 GPU fingerprint');
        assert(res.best_sm_count == 148, 'expected 148 SMs (B200)');
        assert(res.best_seed == 42, 'expected seed 42');
        assert(res.best_corr > 0.999, 'scale-invariant correlation should be ~1.0');
        fprintf('GPU=%s corr=%.4f\n', res.best_gpu, res.best_corr);
    "#;
    let out = run_wisp(code);
    assert!(out.contains("B200/B300 (148 SMs)"), "got: {out}");
}

#[test]
fn mantissa_spectral_lineage_decay_and_diff_rank() {
    let code = r#"
        // 1. Mantissa precision detection (BF16 exact powers of 2 / halves vs FP32)
        W_bf = ones(32, 32) * 0.5;
        mp_bf = mantissa_profile(W_bf);
        assert(mp_bf.bf16_exact_frac >= 0.999, 'exact bf16');

        // 2. Weight decay profile: shrink rows 0, 1, 2 (>5% of 40 rows)
        W = randn(40, 16);
        for c = 0..15
            W[0, c] = W[0, c] * 0.1;
            W[1, c] = W[1, c] * 0.12;
            W[2, c] = W[2, c] * 0.14;
        end
        wd = weight_decay_profile(W, 4);
        assert(wd.shrinkage_ratio < 0.5, 'detects row norm shrinkage');
        assert(wd.min < wd.median * 0.3, 'min row norm much smaller than median');

        // 3. Spectral alpha / HTSR
        sa = spectral_alpha(W);
        assert(sa.stable_rank > 1.0, 'positive stable rank');
        assert(sa.effective_rank > 1.0, 'positive effective rank');
        assert(sa.condition_number >= 1.0, 'valid condition number');

        // 4. Diff rank audit: Rank-3 Wisp edit
        B = randn(40, 3);
        A = randn(3, 16);
        W_mod = W + (B * A) * 0.2;
        dr = diff_rank_audit(W, W_mod, 0.99);
        assert(dr.numerical_rank == 3, 'exact rank-3 Wisp edit detected');
        assert(dr.top5_energy_frac > 0.999, 'all energy in top 5');
        assert(contains(dr.edit_type, 'Wisp'), 'classified as ultra-low-rank Wisp');

        // 5. Subspace lineage: structured base + small finetune vs independent
        U_sig = randn(40, 4);
        V_sig = randn(4, 16);
        W_base = U_sig * V_sig * 2.0 + randn(40, 16) * 0.2;
        W_ft = W_base + randn(40, 16) * 0.05;
        W_ind = randn(40, 16);
        lin_same = subspace_lineage(W_base, W_ft, 4);
        lin_ind = subspace_lineage(W_base, W_ind, 4);
        assert(lin_same.subspace_overlap > 0.95, 'high overlap for same lineage');
        assert(strcmp(lin_same.verdict, 'same-lineage-finetune') == 1, 'same-lineage verdict');
        assert(lin_ind.subspace_overlap < 0.55, 'low overlap for independent model');
        fprintf('ALL_FORENSICS_OK\n');
    "#;
    let out = run_wisp(code);
    assert!(out.contains("ALL_FORENSICS_OK"), "got: {out}");
}

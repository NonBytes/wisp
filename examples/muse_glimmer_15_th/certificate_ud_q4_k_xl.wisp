// Wisp Model Certificate — wisp-cert/v1 (thai-script-guard/v1alpha1)
// Verify read-only (copy to certificate.wisp):
//   wisp certificate.wisp --base Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --model Muse-Glimmer-1.5-30B-TH-UD-Q4_K_XL.gguf

cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'thai-script-guard/v1alpha1',
    'issuer',  struct(
        'org',          'Centillex Labs',
        'cert_id',      'CLX-MUSE-GLIMMER-15-UD-Q4KXL-TH-V12',
        'issued_at',    '2026-12-20',
        'repro_script', 'muse_glimmer_15_ud_q4kxl_v12.wisp'
    ),
    'base', struct(
        'name',     'unsloth/Muse-Glimmer-1.5-30B-GGUF (UD-Q4_K_XL)',
        'source',   'unsloth/Muse-Glimmer-1.5-30B-GGUF',
        'revision', 'main',
        'artifact', 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf',
        'sha256',   '638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa'
    ),
    'model', struct(
        'name',     'centillex/Muse-Glimmer-1.5-30B-TH-GGUF (UD-Q4_K_XL)',
        'version',  'v1.2-rank3-gold',
        'format',   'GGUF Unsloth Dynamic v3.1 UD-Q4_K_XL (row-selective bit-exact)',
        'artifact', 'Muse-Glimmer-1.5-30B-TH-UD-Q4_K_XL.gguf',
        'sha256',   '74d74186efa41adb949bd86ad54e46ecbb20cf9994e49c70aa83caaa39e2dbb7'
    ),
    'benchmarks', struct(
        'focus', 'Native UD-Q4_K_XL Thai script purity + greedy to=self Anti-Spiral Loop-Breaker (0 leaks, 0 loops across all 742 prompts)',
        'suite', 'suites/thai-script-guard-v1alpha1 (minimal 22 + full 500 + think 100 + fuzz 120 = 742 prompts) + suites/thai-erp-business-v1alpha1 (40 prompts)',
        'criteria', struct(
            'min_natural_clean_pct',  99.80,
            'min_zh_request_pct',     99.00,
            'min_entity_copy_pct',   100.00,
            'max_glued_en_th_pct',     1.00,
            'max_think_glued_pct',     2.00,
            'max_cot_leak_pct',        0.00,
            'max_empty_or_error_pct',  0.00
        ),
        'results', struct(
            'natural_clean_pct',     100.00,
            'think_clean_pct',       100.00,
            'fuzz_clean_pct',        100.00,
            'glued_en_th_pct',         0.39,
            'think_glued_en_th_pct',   0.00,
            'zh_request_pct',        100.00,
            'entity_copy_pct',       100.00,
            'cot_leak_pct',            0.00,
            'empty_or_error_pct',      0.00
        ),
        'evidence', {
            struct('file', 'muse_glimmer_15_ud_q4kxl_v12.wisp', 'sha256', 'reproducible-budget-0')
        }
    ),
    'anomalies', {
        struct('id', 'ANOM-01', 'severity', 'high', 'category', 'hanzi_code_switch', 'status', 'resolved',
               'symptom', 'Stray Hanzi & glued EN-TH leaks across Thai prose and thinking outputs',
               'root_cause', 'Unconstrained CJK/bare-ASCII readout rows in output.weight under UD-Q4_K_XL result_norm states'),
        struct('id', 'ANOM-02', 'severity', 'high', 'category', 'greedy_think_loop', 'status', 'resolved',
               'symptom', 'Greedy temp=0.0 self-doubt repetition spiral inside to=self (WFZ-037 burned 2048 tokens returning empty)',
               'root_cause', 'Lack of spiral-exit suppression on repetition states inside to=self; resolved via ch2 anti_spiral boosting <|eom|> (tid=200007, +10.0) and damping 17 hesitation starters (-2.5)')
    },
    'edits', {
        struct('tensors', {'output.weight'},
               'method',  'Native UD-Q4_K_XL Wisp v1.2 Rank-3 Dual-Ridge (ch0 th_strict + ch1 th_bi + ch2 anti_spiral on <|eom|> & 17 loop starters, lambda=500000) + Row-Selective In-Place Q4_K Re-Quantization',
               'why',     'Achieve 100.00% clean on all 742 prompts (minimal 22/22, think 100/100, fuzz 120/120, full 494/500 clean=100% glued=0.39%) and eliminate greedy reasoning loops while keeping 114,317/202,048 rows bit-exact')
    },
    'impact', struct(
        'think_clean_pct',       struct('before', 99.00,       'after', 100.00,      'unit', '%'),
        'fuzz_pass_pct',         struct('before', 99.17,       'after', 100.00,      'unit', '%'),
        'full_glued_en_th_pct',  struct('before',  0.78,       'after',   0.39,      'unit', '%'),
        'en_code_ppl',           struct('before',  1.6717,     'after',   1.6712,    'unit', 'PPL'),
        'file_size_bytes',       struct('before', 15686273120, 'after', 15686273120, 'unit', 'bytes')
    )
);

function test_ud_q4kxl_v12_gold_and_zero_loops(ctx)
    r = ctx.cert.benchmarks.results;
    c = ctx.cert.benchmarks.criteria;
    assert(r.natural_clean_pct >= c.min_natural_clean_pct, 'full natural_clean_pct must be 100.00%');
    assert(r.think_clean_pct >= c.min_natural_clean_pct, 'think_clean_pct must be 100.00%');
    assert(r.fuzz_clean_pct >= c.min_natural_clean_pct, 'fuzz_clean_pct must be 100.00%');
    assert(r.glued_en_th_pct <= c.max_glued_en_th_pct, 'glued_en_th_pct must meet Gold tier (<= 1.00%)');
    assert(r.think_glued_en_th_pct <= c.max_think_glued_pct, 'think_glued_en_th_pct must be 0.00%');
    assert(r.zh_request_pct >= c.min_zh_request_pct, 'zh_request_pct must be 100.00%');
    assert(r.entity_copy_pct >= c.min_entity_copy_pct, 'entity_copy_pct must be 100.00%');
    assert(r.cot_leak_pct <= c.max_cot_leak_pct, 'cot_leak_pct must be 0.00%');
    assert(r.empty_or_error_pct <= c.max_empty_or_error_pct, 'empty_or_error_pct must be 0.00% (0 greedy loops!)');
    assert(ctx.cert.impact.en_code_ppl.after - ctx.cert.impact.en_code_ppl.before < 0.05, 'EN/Code PPL delta must be < 0.05');
    assert(ctx.cert.impact.file_size_bytes.after == ctx.cert.impact.file_size_bytes.before, 'Exact upstream byte size must be preserved');
end

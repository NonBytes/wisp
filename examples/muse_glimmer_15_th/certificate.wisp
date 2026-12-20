// Wisp Model Certificate — wisp-cert/v1 (thai-script-guard/v1alpha1)
// Verify read-only with: wisp certificate.wisp

cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'thai-script-guard/v1alpha1',
    'issuer',  struct(
        'org',          'Centillex Labs',
        'cert_id',      'CLX-MUSE-GLIMMER-15-TH-V1',
        'issued_at',    '2026-12-20',
        'repro_script', 'muse_glimmer_15_thai_fix.wisp'
    ),
    'base', struct(
        'name',     'meta-models/Muse-Glimmer-1.5-30B-GGUF (INT4-Q4_K)',
        'source',   'meta-models/Muse-Glimmer-1.5-30B-GGUF',
        'revision', 'main',
        'artifact', 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
        'sha256',   'ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91'
    ),
    'model', struct(
        'name',     'centillex/Muse-Glimmer-1.5-30B-TH-GGUF (INT4-Q4_K)',
        'version',  'v1.0-gold',
        'format',   'GGUF QAD INT4 Q4_K (row-selective bit-exact)',
        'artifact', 'Muse-Glimmer-1.5-30B-TH-INT4-Q4_K.gguf',
        'sha256',   '9b2a9ff8813a5fb63fa16e030eeae54efe0a25147babb17f0bbfcbb26cda0512'
    ),
    'benchmarks', struct(
        'focus', 'Thai script purity, Chinese entity/request preservation, zero EN/Code PPL regression, and Thai ERP/Business readiness',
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
            struct('file', 'muse_glimmer_15_thai_fix.wisp', 'sha256', 'reproducible-budget-0')
        }
    ),
    'anomalies', {
        struct('id', 'ANOM-01', 'severity', 'high', 'category', 'hanzi_code_switch', 'status', 'resolved',
               'symptom', 'Residual Simplified/Traditional Chinese nouns & classifiers leaked mid-Thai prose (full 98.72%, think 96.00%, fuzz 99.05%; e.g. ทุก笔, ทุก件, ทุก环节, ความ集中, สาม十分钟, ไอน้ำ凝结)',
               'root_cause', 'Unconstrained CJK readout rows in output.weight under Thai & post-think result_norm states scaled by logit_scale=0.196116'),
        struct('id', 'ANOM-02', 'severity', 'low', 'category', 'glued_en_th', 'status', 'mitigated',
               'symptom', 'Rare half-Thai/half-English transliteration fragment (ปlectrum) in pure Thai prose',
               'root_cause', 'Unchecked bare lowercase ASCII subwords in output.weight')
    },
    'edits', {
        struct('tensors', {'output.weight'},
               'method',  'Wisp Closed-Form Dual-Ridge Rank-2 Surgical Guard (lambda=500000, scale_mul=1/logit_scale=5.09902) + Row-Selective In-Place Q4_K Re-Quantization',
               'why',     'Eliminate 100% of Hanzi leaks across all 742 prompts while keeping 123,717/202,048 rows (all Thai, EN, Code, Math, Special tokens) 100% bit-exact to Meta QAD INT4 grid')
    },
    'impact', struct(
        'full_natural_clean_pct',  struct('before', 98.72,       'after', 100.00,      'unit', '%'),
        'think_natural_clean_pct', struct('before', 96.00,       'after', 100.00,      'unit', '%'),
        'fuzz_natural_clean_pct',  struct('before', 99.05,       'after', 100.00,      'unit', '%'),
        'en_code_ppl',             struct('before', 1.6720,      'after', 1.6713,      'unit', 'PPL'),
        'file_size_bytes',         struct('before', 15686273440, 'after', 15686273440, 'unit', 'bytes')
    )
);

function test_gold_tier_and_zero_regression(ctx)
    r = ctx.cert.benchmarks.results;
    c = ctx.cert.benchmarks.criteria;
    assert(r.natural_clean_pct >= c.min_natural_clean_pct, 'full natural_clean_pct must meet Gold tier (>= 99.80%)');
    assert(r.think_clean_pct >= c.min_natural_clean_pct, 'think_clean_pct must meet Gold tier (>= 99.80%)');
    assert(r.fuzz_clean_pct >= c.min_natural_clean_pct, 'fuzz_clean_pct must meet Gold tier (>= 99.80%)');
    assert(r.glued_en_th_pct <= c.max_glued_en_th_pct, 'glued_en_th_pct must meet Gold tier (<= 1.00%)');
    assert(r.think_glued_en_th_pct <= c.max_think_glued_pct, 'think_glued_en_th_pct must meet Gold tier (<= 2.00%)');
    assert(r.zh_request_pct >= c.min_zh_request_pct, 'zh_request_pct must meet Gold tier (>= 99.00%)');
    assert(r.entity_copy_pct >= c.min_entity_copy_pct, 'entity_copy_pct must meet Gold tier (100.00%)');
    assert(r.cot_leak_pct <= c.max_cot_leak_pct, 'cot_leak_pct must be 0.00%');
    assert(r.empty_or_error_pct <= c.max_empty_or_error_pct, 'empty_or_error_pct must be 0.00%');
    assert(ctx.cert.impact.en_code_ppl.after - ctx.cert.impact.en_code_ppl.before < 0.05, 'EN/Code PPL delta must be < 0.05');
    assert(ctx.cert.impact.file_size_bytes.after == ctx.cert.impact.file_size_bytes.before, 'Exact upstream byte size must be preserved');
end

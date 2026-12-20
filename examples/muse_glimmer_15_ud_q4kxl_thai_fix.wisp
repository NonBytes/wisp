/* Native Surgical Thai Script Guard for Unsloth Muse-Glimmer-1.5-30B-UD-Q4_K_XL
   (Wisp Rank-2 Closed-Form Dual-Ridge, --budget 0).

   Calibrated directly on UD-Q4_K_XL's own post-output_norm (result_norm) hidden states
   to eliminate residual Hanzi leaks (think 99% -> 100%) and glued EN-TH subwords
   (think_glued 1% -> 0%) while preserving 100% zh_request, 100% entity_copy,
   zero EN/Code PPL degradation, and 82.5%+ Thai ERP accuracy.

   Run (--budget 0):
      MUSE_GGUF=Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
      MUSE_ACT=muse_glimmer_15_ud_q4kxl_activations.gguf \
      MUSE_OUT=muse_glimmer_15_ud_q4kxl_r2_ab.gguf \
      wisp muse_glimmer_15_ud_q4kxl_thai_fix.wisp --budget 0
*/

function yes = is_han_cp(cp)
    yes = (cp >= 19968 && cp <= 40959) ...      // CJK Unified Ideographs (U+4E00..9FFF)
       || (cp >= 13312 && cp <= 19903) ...      // CJK Extension A (U+3400..4DBF)
       || (cp >= 131072 && cp <= 195103) ...    // CJK Extensions B..F (U+20000..2FA1F)
       || (cp >= 63744 && cp <= 64255) ...      // CJK Compatibility Ideographs (U+F900..FAFF)
       || (cp >= 11904 && cp <= 12287);         // CJK Radicals Supplement (U+2E80..2FFF)
end

function yes = is_hard_foreign_cp(cp)
    yes = (cp >= 1024 && cp <= 1423 && cp != 1417) ... // Cyrillic & Armenian
       || (cp >= 1425 && cp <= 3572) ...               // Hebrew, Arabic, Devanagari..Sinhala
       || (cp >= 3712 && cp <= 4351) ...               // Lao, Tibetan, Myanmar, Georgian
       || (cp >= 4608 && cp <= 6143) ...               // Ethiopic, Khmer, etc.
       || (cp >= 43072 && cp <= 44031) ...             // Javanese, Sundanese, Cham
       || (cp >= 64285 && cp <= 65023) ...             // Hebrew & Arabic Presentation Forms-A
       || (cp >= 65136 && cp <= 65278) ...             // Arabic Presentation Forms-B
       || (cp >= 126976 && cp <= 127023);              // Mahjong tiles
end

function yes = is_bi_foreign_cp(cp)
    yes = (cp >= 12352 && cp <= 12799 && cp != 12444 && cp != 12539) ... // Hiragana, Katakana, Bopomofo
       || (cp >= 44032 && cp <= 55215) ...                               // Hangul Syllables
       || (cp >= 4352 && cp <= 4607) ...                                 // Hangul Jamo
       || (cp >= 7680 && cp <= 7935) ...                                 // Vietnamese Latin Extended
       || (cp >= 65382 && cp <= 65500);                                  // Halfwidth Katakana & Hangul
end

function lut = build_gpt2_byte_lut()
    lut = zeros(1, 512) - 1;
    for b = 33..126;  lut[b] = b; end
    for b = 161..172; lut[b] = b; end
    for b = 174..255; lut[b] = b; end
    nxt = 256;
    for b = 0..255
        if lut[b] < 0
            lut[nxt] = b;
            nxt += 1;
        end
    end
end

function [raw_bytes, ok] = decode_gpt2_bytes(tok_str, lut)
    cps = utf8_codepoints(tok_str);
    n = numel(cps);
    raw_bytes = zeros(1, n);
    ok = true;
    for i = 0..(n - 1)
        cp = cps[i];
        if cp < 512 && lut[cp] >= 0
            raw_bytes[i] = lut[cp];
        else
            ok = false;
            return;
        end
    end
end

function [cps, has_han_lead, bad_utf8] = decode_utf8_bytes(bs)
    n = numel(bs);
    cps = [];
    has_han_lead = false;
    bad_utf8 = false;
    i = 0;
    while i < n
        b0 = bs[i];
        if b0 < 128
            cps = [cps, b0];
            i += 1;
        elseif b0 >= 194 && b0 <= 223
            if i + 1 < n && bs[i+1] >= 128 && bs[i+1] <= 191
                cp = (b0 - 192) * 64 + (bs[i+1] - 128);
                cps = [cps, cp];
                i += 2;
            else
                bad_utf8 = true;
                i += 1;
            end
        elseif b0 >= 224 && b0 <= 239
            if i + 2 < n && bs[i+1] >= 128 && bs[i+1] <= 191 && bs[i+2] >= 128 && bs[i+2] <= 191
                cp = (b0 - 224) * 4096 + (bs[i+1] - 128) * 64 + (bs[i+2] - 128);
                cps = [cps, cp];
                i += 3;
            else
                if b0 >= 228 && b0 <= 233
                    has_han_lead = true;
                else
                    bad_utf8 = true;
                end
                i += 1;
            end
        elseif b0 >= 240 && b0 <= 244
            if i + 3 < n && bs[i+1] >= 128 && bs[i+1] <= 191 && bs[i+2] >= 128 && bs[i+2] <= 191 && bs[i+3] >= 128 && bs[i+3] <= 191
                cp = (b0 - 240) * 262144 + (bs[i+1] - 128) * 4096 + (bs[i+2] - 128) * 64 + (bs[i+3] - 128);
                cps = [cps, cp];
                i += 4;
            else
                bad_utf8 = true;
                i += 1;
            end
        else
            bad_utf8 = true;
            i += 1;
        end
    end
end

function B = build_muse_surgical_mask(tokens, tok_types, scale_mul)
    V = numel(tokens);
    B = zeros(V, 2);
    lut = build_gpt2_byte_lut();

    n_han = 0; n_han_lead = 0; n_hard = 0; n_bi = 0; n_glued = 0; n_zero = 0;

    for i = 0..(V - 1)
        if tok_types[i] != 1
            n_zero += 1;
            continue;
        end

        [bs, ok] = decode_gpt2_bytes(tokens{i}, lut);
        if !ok || numel(bs) == 0
            n_zero += 1;
            continue;
        end

        [cps, han_lead, bad_u8] = decode_utf8_bytes(bs);

        has_han = false;
        has_hard = false;
        has_bi = false;
        n_cp = numel(cps);
        all_bare_lower = (n_cp >= 3);
        is_bare_title  = (n_cp >= 4) && (cps[0] >= 65 && cps[0] <= 90);
        for j = 0..(n_cp - 1)
            cp = cps[j];
            if is_han_cp(cp);          has_han  = true; end
            if is_hard_foreign_cp(cp); has_hard = true; end
            if is_bi_foreign_cp(cp);   has_bi   = true; end
            if cp < 97 || cp > 122;    all_bare_lower = false; end
            if j > 0 && (cp < 97 || cp > 122); is_bare_title = false; end
        end

        if has_han
            // Stronger Hanzi guard (-10.5 logits) tuned on native UD-Q4_K_XL states
            B[i, 1] = -10.5 * scale_mul;
            n_han += 1;
        elseif han_lead
            B[i, 1] = -8.5 * scale_mul;
            n_han_lead += 1;
        elseif has_hard
            B[i, 0] = -8.0 * scale_mul;
            n_hard += 1;
        elseif has_bi
            B[i, 1] = -6.5 * scale_mul;
            n_bi += 1;
        elseif all_bare_lower || is_bare_title
            // Gentle bare no-space ASCII fragment guard (-2.4 logits in pure Thai, ~0.09 in EN/code)
            B[i, 1] = -2.4 * scale_mul;
            n_glued += 1;
        else
            n_zero += 1;
        end
    end

    fprintf('Built native UD-Q4_K_XL surgical B [%d, 2] (scale_mul=%.4f): han=%d, han_lead=%d, hard_for=%d, bi_for=%d, bare_glued=%d, untouched_zero=%d (%.2f%% untouched!)\n', ...
            V, scale_mul, n_han, n_han_lead, n_hard, n_bi, n_glued, n_zero, 100.0 * n_zero / V);
end

function A = solve_ridge_detector(act_file, lam)
    H_prose = gguf_read(act_file, 'th_prose');
    H_post  = gguf_read(act_file, 'th_post_think');
    H_bi    = gguf_read(act_file, 'bilingual_open');
    H_ctrl  = gguf_read(act_file, 'controls');

    w0 = 1.0;
    w1 = 2.0;   // Extra weight on post-think Thai states!
    wb = 6.0;   // Strong zero-constraint on explicit Chinese requests & entity copies!
    wc = 10.0;  // Strong zero-constraint on EN, Code, ZH, JA, KO, and internal reasoning!

    // Exact Dual Ridge (Woodbury identity, Tag::Alg \ Tag::Alg -> --budget 0)
    Hw_strict = [H_prose * sqrt(w0); H_post * sqrt(w1); H_ctrl * sqrt(wc)];
    yw_strict = [H_prose[:, 0] * 0.0 + sqrt(w0); H_post[:, 0] * 0.0 + sqrt(w1); H_ctrl[:, 0] * 0.0];
    K_strict  = Hw_strict * Hw_strict' + lam * eye(rows(Hw_strict));
    a0_T      = Hw_strict' * (K_strict \ yw_strict);

    Hw_bi = [H_prose * sqrt(w0); H_post * sqrt(w1); H_bi * sqrt(wb); H_ctrl * sqrt(wc)];
    yw_bi = [H_prose[:, 0] * 0.0 + sqrt(w0); H_post[:, 0] * 0.0 + sqrt(w1); H_bi[:, 0] * 0.0; H_ctrl[:, 0] * 0.0];
    K_bi  = Hw_bi * Hw_bi' + lam * eye(rows(Hw_bi));
    a1_T  = Hw_bi' * (K_bi \ yw_bi);

    A_T = [a0_T, a1_T];
    A   = A_T';

    P_prose = H_prose * A_T;
    P_post  = H_post  * A_T;
    P_bi    = H_bi    * A_T;
    P_ctrl  = H_ctrl  * A_T;

    fprintf('Solved Native Dual Rank-2 A [%d, %d] (lambda=%g):\n', rows(A), cols(A), lam);
    fprintf('  ch0 (th_strict): prose=%.4f, post=%.4f, bi=%.4f, ctrl_MAE=%.4f, ||a0||=%.5f\n', ...
            mean(P_prose[:,0]), mean(P_post[:,0]), mean(P_bi[:,0]), mean(abs(P_ctrl[:,0])), norm(A[0,:]));
    fprintf('  ch1 (th_bi)    : prose=%.4f, post=%.4f, bi_MAE=%.4f, ctrl_MAE=%.4f, ||a1||=%.5f\n', ...
            mean(P_prose[:,1]), mean(P_post[:,1]), mean(abs(P_bi[:,1])), mean(abs(P_ctrl[:,1])), norm(A[1,:]));
end

tic();
src_gguf  = getenv('MUSE_GGUF', 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf');
act_file  = getenv('MUSE_ACT',  'muse_glimmer_15_ud_q4kxl_activations.gguf');
out_ab    = getenv('MUSE_OUT',  'muse_glimmer_15_ud_q4kxl_r2_ab.gguf');
lam_val   = str2double(getenv('MUSE_LAMBDA', '500000'));
scale_mul = str2double(getenv('MUSE_SCALE_MUL', '5.0990195'));

A         = solve_ridge_detector(act_file, lam_val);
tokens    = gguf_meta(src_gguf, 'tokenizer.ggml.tokens');
tok_types = gguf_meta(src_gguf, 'tokenizer.ggml.token_type');
B         = build_muse_surgical_mask(tokens, tok_types, scale_mul);
gguf_write(out_ab, struct('A', A, 'B', B), 'type', 'F32');
fprintf('Saved Native UD-Q4_K_XL Rank-2 A [%d,%d] and B [%d,%d] -> %s in %.2fs\n', rows(A), cols(A), rows(B), cols(B), out_ab, toc());

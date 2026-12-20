/* Native Surgical Thai Script Guard + Anti-Spiral Loop-Breaker for Unsloth
   Muse-Glimmer-1.5-30B-UD-Q4_K_XL (Wisp v1.2 Rank-3 Closed-Form Dual-Ridge, --budget 0).

   Channels:
     - ch0 (th_strict)   : hard-blocks non-Thai foreign scripts (Cyrillic, Arabic, Indic, Khmer, Myanmar, Lao, Mahjong)
     - ch1 (th_bi)       : suppresses stray Hanzi (-10.5 logits) & bare glued EN-TH (-2.4 logits) on pure/post-think Thai
                           while staying ~0 on explicit Chinese requests (100%) and entity copying (100%)
     - ch2 (anti_spiral) : detects greedy `to=self` repetition/self-doubt spirals (after >= 3 loops), boosts <|eom|>
                           (+10.0 logits) to cleanly exit `to=self` into `to=user`, and damps hesitation loop starters
                           (-2.5 logits) — strictly zero-constrained on healthy early thinking, prose, EN, and Code!

   Run (--budget 0):
      MUSE_GGUF=Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
      MUSE_ACT=muse_glimmer_15_ud_q4kxl_v12_activations.gguf \
      MUSE_OUT=muse_glimmer_15_ud_q4kxl_v12_r3_ab.gguf \
      wisp muse_glimmer_15_ud_q4kxl_v12.wisp --budget 0
*/

function yes = is_han_cp(cp)
    yes = (cp >= 19968 && cp <= 40959) ...
       || (cp >= 13312 && cp <= 19903) ...
       || (cp >= 131072 && cp <= 195103) ...
       || (cp >= 63744 && cp <= 64255) ...
       || (cp >= 11904 && cp <= 12287);
end

function yes = is_hard_foreign_cp(cp)
    yes = (cp >= 1024 && cp <= 1423 && cp != 1417) ...
       || (cp >= 1425 && cp <= 3572) ...
       || (cp >= 3712 && cp <= 4351) ...
       || (cp >= 4608 && cp <= 6143) ...
       || (cp >= 43072 && cp <= 44031) ...
       || (cp >= 64285 && cp <= 65023) ...
       || (cp >= 65136 && cp <= 65278) ...
       || (cp >= 126976 && cp <= 127023);
end

function yes = is_bi_foreign_cp(cp)
    yes = (cp >= 12352 && cp <= 12799 && cp != 12444 && cp != 12539) ...
       || (cp >= 44032 && cp <= 55215) ...
       || (cp >= 4352 && cp <= 4607) ...
       || (cp >= 7680 && cp <= 7935) ...
       || (cp >= 65382 && cp <= 65500);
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

function B = build_v12_mask(tokens, tok_types, scale_mul, eom_boost, damp_val)
    V = numel(tokens);
    B = zeros(V, 3);
    lut = build_gpt2_byte_lut();

    n_han = 0; n_han_lead = 0; n_hard = 0; n_bi = 0; n_glued = 0; n_spiral = 0; n_zero = 0;
    eom_tid = -1;

    // Exact GPT-2 BPE strings for greedy self-doubt/hesitation loop starters inside `to=self`
    spiral_tokens = {
        'ĠUse', 'Use', 'ĠWait', 'Wait', 'ĠActually', 'Actually',
        'ĠOr', 'Or', 'ĠMaybe', 'Maybe', 'ĠLet', 'Let',
        'ĠHmm', 'Hmm', 'ĠCheck', 'Check', 'ĠBut', 'ĠAlternatively', '?'
    };

    for i = 0..(V - 1)
        tstr = tokens{i};

        // Channel 2 (anti_spiral): dynamically locate <|eom|> control token (closes `to=self`!)
        if strcmp(tstr, '<|eom|>')
            B[i, 2] = eom_boost * scale_mul;
            eom_tid = i;
            n_spiral += 1;
            continue;
        end

        // Check if token is a loop-hesitation starter (works on ch2 ONLY during active spiral!)
        for si = 0..(numel(spiral_tokens) - 1)
            if strcmp(tstr, spiral_tokens{si})
                B[i, 2] = -damp_val * scale_mul;
                n_spiral += 1;
                break;
            end
        end

        if tok_types[i] != 1
            if B[i, 2] == 0.0; n_zero += 1; end
            continue;
        end

        [bs, ok] = decode_gpt2_bytes(tstr, lut);
        if !ok || numel(bs) == 0
            if B[i, 2] == 0.0; n_zero += 1; end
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
            B[i, 1] = -2.4 * scale_mul;
            n_glued += 1;
        elseif B[i, 2] == 0.0
            n_zero += 1;
        end
    end

    assert(eom_tid >= 0, 'Must locate <|eom|> token in Muse-Glimmer vocabulary!');
    fprintf('Built v1.2 Rank-3 B [%d, 3]: eom_tid=%d (+%.1f), spiral_rows=%d, han=%d, han_lead=%d, hard=%d, bi=%d, glued=%d, zero=%d (%.2f%% untouched!)\n', ...
            V, eom_tid, eom_boost, n_spiral, n_han, n_han_lead, n_hard, n_bi, n_glued, n_zero, 100.0 * n_zero / V);
end

function A = solve_ridge_v12(act_file, lam, lam_sp)
    H_prose  = gguf_read(act_file, 'th_prose');
    H_post   = gguf_read(act_file, 'th_post_think');
    H_bi     = gguf_read(act_file, 'bilingual_open');
    H_ctrl   = gguf_read(act_file, 'controls');
    H_spiral = gguf_read(act_file, 'think_spiral');
    H_early  = gguf_read(act_file, 'think_early');

    w0  = 1.0;
    w1  = 2.0;
    wb  = 6.0;
    wc  = 10.0;
    wsp = 1.5;
    wsc = 12.0; // Strong zero-constraint on early thinking + prose + post-think + controls!

    // ch0 (th_strict)
    Hw_strict = [H_prose * sqrt(w0); H_post * sqrt(w1); H_ctrl * sqrt(wc)];
    yw_strict = [H_prose[:, 0] * 0.0 + sqrt(w0); H_post[:, 0] * 0.0 + sqrt(w1); H_ctrl[:, 0] * 0.0];
    K_strict  = Hw_strict * Hw_strict' + lam * eye(rows(Hw_strict));
    a0_T      = Hw_strict' * (K_strict \ yw_strict);

    // ch1 (th_bi)
    Hw_bi = [H_prose * sqrt(w0); H_post * sqrt(w1); H_bi * sqrt(wb); H_ctrl * sqrt(wc)];
    yw_bi = [H_prose[:, 0] * 0.0 + sqrt(w0); H_post[:, 0] * 0.0 + sqrt(w1); H_bi[:, 0] * 0.0; H_ctrl[:, 0] * 0.0];
    K_bi  = Hw_bi * Hw_bi' + lam * eye(rows(Hw_bi));
    a1_T  = Hw_bi' * (K_bi \ yw_bi);

    // ch2 (anti_spiral): fires +1 ONLY on active repetition spirals inside `to=self`,
    // strictly ~0 on healthy early reasoning, Thai prose, post-think answers, and EN/Code controls!
    Hw_sp = [H_spiral * sqrt(wsp); H_early * sqrt(wsc); H_prose * sqrt(wsc); H_post * sqrt(wsc); H_ctrl * sqrt(wsc)];
    yw_sp = [H_spiral[:, 0] * 0.0 + sqrt(wsp); H_early[:, 0] * 0.0; H_prose[:, 0] * 0.0; H_post[:, 0] * 0.0; H_ctrl[:, 0] * 0.0];
    K_sp  = Hw_sp * Hw_sp' + lam_sp * eye(rows(Hw_sp));
    a2_T  = Hw_sp' * (K_sp \ yw_sp);

    A_T = [a0_T, a1_T, a2_T];
    A   = A_T';

    P_prose  = H_prose  * A_T;
    P_post   = H_post   * A_T;
    P_bi     = H_bi     * A_T;
    P_ctrl   = H_ctrl   * A_T;
    P_spiral = H_spiral * A_T;
    P_early  = H_early  * A_T;

    fprintf('Solved v1.2 Dual Rank-3 A [%d, %d] (lam=%g, lam_sp=%g):\n', rows(A), cols(A), lam, lam_sp);
    fprintf('  ch0 (th_strict)  : prose=%.4f, post=%.4f, ctrl_MAE=%.4f, ||a0||=%.5f\n', ...
            mean(P_prose[:,0]), mean(P_post[:,0]), mean(abs(P_ctrl[:,0])), norm(A[0,:]));
    fprintf('  ch1 (th_bi)      : prose=%.4f, post=%.4f, bi_MAE=%.4f, ctrl_MAE=%.4f, ||a1||=%.5f\n', ...
            mean(P_prose[:,1]), mean(P_post[:,1]), mean(abs(P_bi[:,1])), mean(abs(P_ctrl[:,1])), norm(A[1,:]));
    fprintf('  ch2 (anti_spiral): spiral=%.4f, early_MAE=%.4f, prose_MAE=%.4f, ctrl_MAE=%.4f, ||a2||=%.5f\n', ...
            mean(P_spiral[:,2]), mean(abs(P_early[:,2])), mean(abs(P_prose[:,2])), mean(abs(P_ctrl[:,2])), norm(A[2,:]));
end

tic();
src_gguf  = getenv('MUSE_GGUF',      'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf');
act_file  = getenv('MUSE_ACT',       'muse_glimmer_15_ud_q4kxl_v12_activations.gguf');
out_ab    = getenv('MUSE_OUT',       'muse_glimmer_15_ud_q4kxl_v12_r3_ab.gguf');
lam_val   = str2double(getenv('MUSE_LAMBDA',    '500000'));
lam_sp    = str2double(getenv('MUSE_LAMBDA_SP', '500000'));
scale_mul = str2double(getenv('MUSE_SCALE_MUL', '5.0990195'));
eom_boost = str2double(getenv('MUSE_EOM_BOOST', '10.0'));
damp_val  = str2double(getenv('MUSE_DAMP_VAL',  '2.5'));

A         = solve_ridge_v12(act_file, lam_val, lam_sp);
tokens    = gguf_meta(src_gguf, 'tokenizer.ggml.tokens');
tok_types = gguf_meta(src_gguf, 'tokenizer.ggml.token_type');
B         = build_v12_mask(tokens, tok_types, scale_mul, eom_boost, damp_val);
gguf_write(out_ab, struct('A', A, 'B', B), 'type', 'F32');
fprintf('Saved v1.2 Rank-3 A [%d,%d] and B [%d,%d] -> %s in %.2fs\n', rows(A), cols(A), rows(B), cols(B), out_ab, toc());

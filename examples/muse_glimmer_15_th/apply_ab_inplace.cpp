#include "gguf.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <omp.h>

// Exact row-selective Wisp Rank-K surgical patcher for Q4_K/Q6_K/Q8_0 GGUF tensors.
// Reads A [rank, hidden] and B [vocab, rank] (F32) produced by pure Wisp (--budget 0),
// modifies ONLY rows where any |B[r, k]| > 0, re-quantizes ONLY those rows back to
// orig_ty (e.g. Q4_K), and leaves all untouched rows 100% BIT-EXACT to Meta's QAT grid!
int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <orig.gguf> <ab_f32.gguf> <tensor_name> <out.gguf>\n", argv[0]);
        return 1;
    }
    const char* orig_path = argv[1];
    const char* ab_path   = argv[2];
    const char* tname     = argv[3];
    const char* out_path  = argv[4];

    ggml_context* mctx_o = nullptr;
    gguf_init_params po = { /*no_alloc=*/true, &mctx_o };
    gguf_context* g_orig = gguf_init_from_file(orig_path, po);
    if (!g_orig) { fprintf(stderr, "failed to open orig %s\n", orig_path); return 1; }

    ggml_context* mctx_ab = nullptr;
    gguf_init_params pab = { /*no_alloc=*/true, &mctx_ab };
    gguf_context* g_ab = gguf_init_from_file(ab_path, pab);
    if (!g_ab) { fprintf(stderr, "failed to open ab %s\n", ab_path); return 1; }

    int64_t tid_o = gguf_find_tensor(g_orig, tname);
    int64_t tid_a = gguf_find_tensor(g_ab, "A");
    int64_t tid_b = gguf_find_tensor(g_ab, "B");
    if (tid_o < 0 || tid_a < 0 || tid_b < 0) {
        fprintf(stderr, "missing tensor: %s=%lld A=%lld B=%lld\n", tname, (long long)tid_o, (long long)tid_a, (long long)tid_b);
        return 1;
    }

    ggml_tensor* to = ggml_get_tensor(mctx_o, tname);
    ggml_tensor* ta = ggml_get_tensor(mctx_ab, "A");
    ggml_tensor* tb = ggml_get_tensor(mctx_ab, "B");

    const int64_t ncols = to->ne[0]; // hidden_size (6656)
    const int64_t nrows = to->ne[1]; // vocab_size (202048)
    // Wisp gguf_write writes row-major [rows, cols] as ggml ne[0]=cols, ne[1]=rows!
    const int64_t a_cols = ta->ne[0]; // hidden_size (6656)
    const int64_t rank   = ta->ne[1]; // K (2 or 3)
    const int64_t b_cols = tb->ne[0]; // K
    const int64_t b_rows = tb->ne[1]; // vocab_size (202048)

    printf("Orig %s: [%lld x %lld] (%s) | A: [%lld x %lld] | B: [%lld x %lld]\n",
           tname, (long long)nrows, (long long)ncols, ggml_type_name(gguf_get_tensor_type(g_orig, tid_o)),
           (long long)rank, (long long)a_cols, (long long)b_rows, (long long)b_cols);

    if (a_cols != ncols || b_rows != nrows || b_cols != rank) {
        fprintf(stderr, "SHAPE MISMATCH!\n");
        return 1;
    }

    std::vector<float> A((size_t)rank * ncols);
    std::vector<float> B((size_t)nrows * rank);
    {
        std::ifstream f(ab_path, std::ios::binary);
        f.seekg(gguf_get_data_offset(g_ab) + gguf_get_tensor_offset(g_ab, tid_a));
        f.read(reinterpret_cast<char*>(A.data()), A.size() * sizeof(float));
        f.seekg(gguf_get_data_offset(g_ab) + gguf_get_tensor_offset(g_ab, tid_b));
        f.read(reinterpret_cast<char*>(B.data()), B.size() * sizeof(float));
        if (!f) { fprintf(stderr, "failed reading A/B\n"); return 1; }
    }

    enum ggml_type orig_ty = gguf_get_tensor_type(g_orig, tid_o);
    size_t orig_off = gguf_get_data_offset(g_orig) + gguf_get_tensor_offset(g_orig, tid_o);
    size_t orig_sz  = gguf_get_tensor_size(g_orig, tid_o);

    std::vector<uint8_t> raw(orig_sz);
    {
        std::ifstream f(orig_path, std::ios::binary);
        f.seekg(orig_off);
        f.read(reinterpret_cast<char*>(raw.data()), orig_sz);
        if (!f) { fprintf(stderr, "failed reading orig tensor\n"); return 1; }
    }

    const auto* traits = ggml_get_type_traits(orig_ty);
    const auto* cpu    = ggml_get_type_traits_cpu(orig_ty);
    const size_t row_bytes = ggml_row_size(orig_ty, ncols);

    int64_t n_mod = 0;
    double sq_w = 0.0, sq_dw = 0.0;

    #pragma omp parallel reduction(+:n_mod, sq_w, sq_dw)
    {
        std::vector<float> row(ncols);
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < nrows; ++r) {
            bool active = false;
            for (int64_t k = 0; k < rank; ++k) {
                if (fabsf(B[(size_t)r * rank + k]) > 1e-9f) { active = true; break; }
            }
            if (!active) continue;

            uint8_t* ptr = raw.data() + (size_t)r * row_bytes;
            traits->to_float(ptr, row.data(), ncols);
            for (int64_t c = 0; c < ncols; ++c) {
                float delta = 0.0f;
                for (int64_t k = 0; k < rank; ++k) {
                    delta += B[(size_t)r * rank + k] * A[(size_t)k * ncols + c];
                }
                sq_w  += (double)row[c] * row[c];
                sq_dw += (double)delta * delta;
                row[c] += delta;
            }
            cpu->from_float(row.data(), ptr, ncols);
            n_mod += 1;
        }
    }

    printf("Patched %lld / %lld rows in %s (untouched BIT-EXACT: %lld) | ||dW_mod||/||W_mod|| = %.5f\n",
           (long long)n_mod, (long long)nrows, ggml_type_name(orig_ty), (long long)(nrows - n_mod),
           sqrt(sq_dw / (sq_w + 1e-12)));

    std::ifstream src(orig_path, std::ios::binary);
    std::ofstream dst(out_path, std::ios::binary);
    if (!src || !dst) { fprintf(stderr, "open copy failed\n"); return 1; }

    src.seekg(0, std::ios::end);
    size_t total_sz = (size_t)src.tellg();
    src.seekg(0, std::ios::beg);

    const size_t BUF = 64 * 1024 * 1024;
    std::vector<char> buf(BUF);
    size_t pos = 0;
    while (pos < orig_off) {
        size_t chunk = std::min(BUF, orig_off - pos);
        src.read(buf.data(), chunk);
        dst.write(buf.data(), chunk);
        pos += chunk;
    }
    dst.write(reinterpret_cast<const char*>(raw.data()), orig_sz);
    src.seekg(orig_off + orig_sz, std::ios::beg);
    pos = orig_off + orig_sz;
    while (pos < total_sz) {
        size_t chunk = std::min(BUF, total_sz - pos);
        src.read(buf.data(), chunk);
        dst.write(buf.data(), chunk);
        pos += chunk;
    }
    dst.flush();
    printf("Wrote %s (%zu bytes, exact_size_match=%d)\n", out_path, total_sz, (int)(dst.tellp() == (std::streamoff)total_sz));

    ggml_free(mctx_o);  gguf_free(g_orig);
    ggml_free(mctx_ab); gguf_free(g_ab);
    return 0;
}

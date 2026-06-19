// =============================================================================
// Gateway Demo — Unified Input Layer
//   Token Embedding (HFAQE)  +  Positional Encoding (HDPE)
// =============================================================================
#include "../src/gateway.cpp"

#include <cstdio>
#include <cmath>
#include <chrono>

using Clock = std::chrono::high_resolution_clock;

static const char* SEP =
    "================================================================\n";

int main() {
    std::printf("%s", SEP);
    std::printf("  Nexus Unified Input Layer — Gateway Demo\n");
    std::printf("  Embedding (HFAQE) + Positional Encoding (HDPE)\n");
    std::printf("%s\n", SEP);

    // ---- Config ----
    InputLayerConfig cfg;
    cfg.V  = 16000;
    cfg.d  = 512;
    cfg.r  = 64;
    cfg.K  = 1024;
    cfg.B  = 64;
    cfg.L  = 4;
    cfg.h  = 8;
    cfg.base = 10000.0f;

    int d   = cfg.d;
    int n   = 8;  // 8 tokens in the prompt

    std::printf("  Config: V=%d  d=%d  r=%d  K=%d  B=%d  L=%d  h=%d  base=%.0f\n",
                cfg.V, cfg.d, cfg.r, cfg.K, cfg.B, cfg.L, cfg.h, cfg.base);
    std::printf("  d_k=%d  pairs=%d  range=%lld\n",
                cfg.d_k(), cfg.pairs(),
                static_cast<long long>(cfg.range()));

    // ---- Init input layer ----
    auto t0 = Clock::now();
    InputLayer layer;
    layer.init(cfg);
    auto t1 = Clock::now();
    double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("\n[Init] %.3f ms\n", init_ms);

    // ---- Forward: embed + position-encode ----
    std::vector<int> token_ids = {101, 2056, 789, 42, 999, 333, 777, 1};
    std::vector<fp32> output(static_cast<size_t>(n) * d);

    auto t2 = Clock::now();
    layer.forward(token_ids.data(), n, output.data());
    auto t3 = Clock::now();
    double fwd_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("[Forward %d tokens] %.3f ms (%.1f tok/s)\n", n, fwd_ms, n / (fwd_ms / 1000.0));

    // ---- Sample output (first 8 dims of each token) ----
    std::printf("\n--- Sample: first 8 dimensions of each position-encoded token ---\n");
    for (int i = 0; i < n; ++i) {
        std::printf("  tok[%d] (id=%d):", i, token_ids[i]);
        for (int j = 0; j < 8 && j < d; ++j)
            std::printf(" %+.4f", output[i * d + j]);
        std::printf("\n");
    }

    // ---- Norm check: position encoding preserves norm ----
    std::printf("\n--- Norm preservation (‖encoded‖ == ‖raw‖) ---\n");
    std::vector<fp32> raw(static_cast<size_t>(n) * d);
    layer.embed_raw(token_ids.data(), n, raw.data());

    bool norm_ok = true;
    for (int i = 0; i < n; ++i) {
        fp32 norm_raw = 0.0f, norm_enc = 0.0f;
        for (int j = 0; j < d; ++j) {
            norm_raw += raw[i * d + j] * raw[i * d + j];
            norm_enc += output[i * d + j] * output[i * d + j];
        }
        norm_raw = std::sqrt(norm_raw);
        norm_enc = std::sqrt(norm_enc);
        fp32 diff = std::abs(norm_raw - norm_enc);
        bool ok = diff < 1e-4f;
        if (!ok) norm_ok = false;
        if (i < 4 || !ok)
            std::printf("  pos %d: raw=%.6f  encoded=%.6f  diff=%.2e  %s\n",
                        i, norm_raw, norm_enc, diff, ok ? "OK" : "FAIL");
    }
    std::printf("  Norm preservation: %s\n", norm_ok ? "ALL OK" : "FAIL");

    // ---- Explicit positions ----
    std::printf("\n--- Explicit positions (non-contiguous) ---\n");
    // Duplicate token IDs for same-position identity check
    std::vector<int> dup_ids  = {101, 2056, 789, 42, 101, 2056};
    std::vector<int> positions = {0, 10, 100, 1000, 0, 10};
    int m = 6;
    std::vector<fp32> output2(static_cast<size_t>(m) * d);
    layer.forward(dup_ids.data(), positions.data(), m, output2.data());

    // Same token at same position → must be bit-identical
    fp32 diff_same = 0.0f;
    for (int j = 0; j < d; ++j)
        diff_same += std::abs(output2[0 * d + j] - output2[4 * d + j]);
    std::printf("  Token 101 @ pos 0 (idx 0 vs 4): diff = %.6f  %s\n",
                diff_same, diff_same < 1e-6f ? "IDENTICAL" : "DIFF");

    fp32 diff_same2 = 0.0f;
    for (int j = 0; j < d; ++j)
        diff_same2 += std::abs(output2[1 * d + j] - output2[5 * d + j]);
    std::printf("  Token 2056 @ pos 10 (idx 1 vs 5): diff = %.6f  %s\n",
                diff_same2, diff_same2 < 1e-6f ? "IDENTICAL" : "DIFF");

    // Different token at same position → must differ (content dominates)
    fp32 diff_diff_tok = 0.0f;
    for (int j = 0; j < d; ++j)
        diff_diff_tok += std::abs(output2[3 * d + j] - output2[0 * d + j]);
    std::printf("  Token 42 vs 101 @ pos 0: diff = %.6f  (different tokens → OK to differ)\n",
                diff_diff_tok);

    // ---- Verdict ----
    std::printf("\n%s", SEP);
    bool all_ok = norm_ok && diff_same < 1e-6f && diff_same2 < 1e-6f;
    std::printf("  VERDICT: %s\n", all_ok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED");
    std::printf("%s", SEP);

    return all_ok ? 0 : 1;
}

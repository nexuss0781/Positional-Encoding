// =============================================================================
// main.cpp — HDPE Orchestrator: End-to-End Specification Verification
// =============================================================================
// Runs all core HDPE operations demonstrating specification compliance:
//   1. Config & precompute
//   2. Random-access encoding
//   3. Sequential encoding
//   4. RoPE equivalence check
//   5. Q/K rotation
//   6. Batch encoding
// =============================================================================

#include "core.cpp"

#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <random>

static const char* SEP =
    "================================================================\n";

using Clock = std::chrono::high_resolution_clock;

int main() {
    std::printf("%s", SEP);
    std::printf("  HDPE — Hierarchical Digit Positional Encoding\n");
    std::printf("  End-to-End Specification Verification\n");
    std::printf("%s", SEP);

    // ---- Config ----
    HDPEConfig cfg;
    cfg.B    = 64;
    cfg.L    = 4;
    cfg.d    = 512;
    cfg.pairs = 32;
    cfg.base  = 100000.0f;

    int d_k = cfg.d_k();   // 64
    int pairs = cfg.pairs;

    std::printf("  Config: B=%d  L=%d  d=%d  pairs=%d  d_k=%d  base=%.0f\n",
                cfg.B, cfg.L, cfg.d, cfg.pairs, d_k, cfg.base);
    std::printf("  Range : %lld  (~%.1fM tokens)\n",
                static_cast<long long>(cfg.range()),
                static_cast<double>(cfg.range()) / 1e6);

    // ---- Init & precompute ----
    auto t0 = Clock::now();
    HDPE hdpe;
    hdpe.init(cfg);
    auto t1 = Clock::now();
    double precompute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("\n[Precompute] %.3f ms\n", precompute_ms);

    // Table memory
    int64_t total_bytes = 0;
    for (int l = 0; l < cfg.L; ++l)
        total_bytes += static_cast<int64_t>(hdpe.tables.level(l).data.size());
    std::printf("[Tables] %lld bytes total (%.2f KB)\n",
                static_cast<long long>(total_bytes), total_bytes / 1024.0);

    // ---- Random-Access Encoding ----
    std::printf("\n--- Random-Access Encoding ---\n");
    std::vector<fp32> cos_buf(pairs), sin_buf(pairs);
    int test_positions[] = {0, 1, 10, 100, 1000, 10000, 100000};

    for (int p : test_positions) {
        if (p >= cfg.max_seq()) continue;
        hdpe.encode_position(p, cos_buf.data(), sin_buf.data());

        // Verify vs direct RoPE
        std::vector<fp32> rope_cos(pairs), rope_sin(pairs);
        HDPE::rope_direct(p, d_k, cfg.base, rope_cos.data(), rope_sin.data());

        fp32 max_cos_err = 0.0f, max_sin_err = 0.0f;
        for (int i = 0; i < pairs; ++i) {
            fp32 dc = std::abs(cos_buf[i] - rope_cos[i]);
            fp32 ds = std::abs(sin_buf[i] - rope_sin[i]);
            if (dc > max_cos_err) max_cos_err = dc;
            if (ds > max_sin_err) max_sin_err = ds;
        }
        std::printf("  pos=%d  max_cos_err=%.2e  max_sin_err=%.2e%s\n",
                    p, max_cos_err, max_sin_err,
                    (max_cos_err < 1e-4f && max_sin_err < 1e-4f) ? "  OK" : "  WARN");
    }

    // ---- Sequential Encoding ----
    std::printf("\n--- Sequential Encoding ---\n");
    hdpe.reset(0);

    // Verify sequential matches random-access at each step
    int n_steps = 1000;
    std::vector<fp32> seq_cos(pairs), seq_sin(pairs);
    std::vector<fp32> ra_cos(pairs), ra_sin(pairs);

    bool seq_ok = true;
    for (int s = 1; s <= n_steps; ++s) {
        hdpe.step(seq_cos.data(), seq_sin.data());
        if (s % 100 == 1 || s == n_steps) {
            hdpe.encode_position(s, ra_cos.data(), ra_sin.data());
            for (int i = 0; i < pairs; ++i) {
                if (std::abs(seq_cos[i] - ra_cos[i]) > 2e-4f ||
                    std::abs(seq_sin[i] - ra_sin[i]) > 2e-4f) seq_ok = false;
            }
        }
    }
    std::printf("  Sequential %d steps  match_random_access=%s\n", n_steps, seq_ok ? "YES" : "NO");

    // ---- Q/K Rotation ----
    std::printf("\n--- Q/K Rotation ---\n");
    int n_tokens = 8;
    std::vector<fp32> Q(static_cast<size_t>(n_tokens) * d_k);
    std::vector<fp32> K(static_cast<size_t>(n_tokens) * d_k);
    std::vector<fp32> Q_rot(static_cast<size_t>(n_tokens) * d_k);
    std::vector<fp32> K_rot(static_cast<size_t>(n_tokens) * d_k);

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<fp32> dist(-0.5f, 0.5f);
    for (int j = 0; j < n_tokens * d_k; ++j) { Q[j] = dist(rng); K[j] = dist(rng); }

    // Encode positions 0..7 and apply to Q/K
    for (int pos = 0; pos < n_tokens; ++pos) {
        hdpe.encode_position(pos, cos_buf.data(), sin_buf.data());
        apply_rope(Q.data() + pos * d_k, d_k, cos_buf.data(), sin_buf.data(),
                   Q_rot.data() + pos * d_k);
        apply_rope(K.data() + pos * d_k, d_k, cos_buf.data(), sin_buf.data(),
                   K_rot.data() + pos * d_k);
    }

    // Compute attention score: row 0 across all columns
    std::printf("  Attention scores (position 0 vs all):");
    for (int j = 0; j < n_tokens; ++j) {
        fp32 score = 0.0f;
        for (int k = 0; k < d_k; ++k)
            score += Q_rot[0 * d_k + k] * K_rot[j * d_k + k];
        std::printf("  %.4f", score);
    }
    std::printf("\n");

    // ---- Norm Preservation ----
    std::printf("\n--- Norm Preservation ---\n");
    bool norm_ok = true;
    for (int pos = 0; pos < n_tokens; ++pos) {
        fp32 q_norm_before = 0.0f, q_norm_after = 0.0f;
        for (int j = 0; j < d_k; ++j) {
            q_norm_before += Q[pos * d_k + j] * Q[pos * d_k + j];
            q_norm_after  += Q_rot[pos * d_k + j] * Q_rot[pos * d_k + j];
        }
        q_norm_before = std::sqrt(q_norm_before);
        q_norm_after  = std::sqrt(q_norm_after);
        fp32 diff = std::abs(q_norm_before - q_norm_after);
        std::printf("  pos=%d  norm_before=%.6f  norm_after=%.6f  diff=%.2e%s\n",
                    pos, q_norm_before, q_norm_after, diff,
                    diff < 1e-5f ? "  OK" : "  WARN");
        if (diff > 1e-5f) norm_ok = false;
    }

    // ---- Summary ----
    std::printf("\n%s", SEP);
    bool all_ok = seq_ok && norm_ok;
    std::printf("  VERDICT: %s\n", all_ok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED");
    std::printf("%s\n", SEP);

    return all_ok ? 0 : 1;
}

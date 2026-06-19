// =============================================================================
// Gateway.cpp — Nexus Unified Input Layer
//   Token Embedding (HFAQE)  +  Positional Encoding (HDPE)
//   Single TU — include once, get a complete input layer.
// =============================================================================
#ifndef NEXUS_INPUT_LAYER_CPP
#define NEXUS_INPUT_LAYER_CPP

// ---------------------------------------------------------------------------
// 1. Token embedding — HFAQE (hierarchical frequency-adaptive quantized)
// ---------------------------------------------------------------------------
#include "../../Component-1.2_Token-Embedding/src/Output.cpp"

// ---------------------------------------------------------------------------
// 2. Positional encoding — HDPE (hierarchical digit positional encoding)
//    Types already defined by HFAQE — skip redefinition.
// ---------------------------------------------------------------------------
#define NEXUS_TYPES
#include "core.cpp"

// =============================================================================
// §1 — Input Layer Configuration
// =============================================================================

struct InputLayerConfig {
    // Embedding (HFAQE)
    int V  = 16000;   // vocabulary size
    int d  = 512;     // model dimension
    int r  = 64;      // cold-tier rank
    int K  = 1024;    // number of hot tokens

    // Positional encoding (HDPE)
    int B    = 64;      // hierarchical base
    int L    = 4;       // number of levels
    int h    = 8;       // heads  (d_k = d / h)
    fp32 base = 10000.0f;

    // Derived
    int d_k()   const { return d / h; }
    int pairs() const { return d_k() / 2; }
    int64_t range() const {
        int64_t r = 1;
        for (int i = 0; i < L; ++i) r *= B;
        return r;
    }
};

// =============================================================================
// §2 — Input Layer
// =============================================================================

class InputLayer {
public:
    InputLayer() = default;
    ~InputLayer() = default;

    // ---- Init ----
    bool init(const InputLayerConfig& cfg) {
        cfg_ = cfg;

        // 2a. Init token embedder
        embedder_ = HFAQEOutput::from_config(cfg.V, cfg.d, cfg.r, cfg.K);

        // 2b. Init HDPE tables + state
        hdpe_cfg_.B    = cfg.B;
        hdpe_cfg_.L    = cfg.L;
        hdpe_cfg_.d    = cfg.d;
        hdpe_cfg_.pairs = cfg.pairs();
        hdpe_cfg_.base = cfg.base;
        hdpe_.init(hdpe_cfg_);

        return true;
    }

    // ---- Forward: token IDs (positions 0..n-1) → position-encoded embeddings ----
    //   out : fp32[n × d] row-major
    void forward(const int* token_ids, int n, fp32* out) {
        // 4a. Embed tokens → raw content [n × d]
        embedder_->embed_tokens(token_ids, n, out);

        // 4b. Apply HDPE position encoding in-place
        int pairs_ = cfg_.pairs();
        int d_k_   = cfg_.d_k();
        int h_     = cfg_.h;
        std::vector<fp32> cos_buf(pairs_), sin_buf(pairs_);

        for (int i = 0; i < n; ++i) {
            hdpe_.encode_position(i, cos_buf.data(), sin_buf.data());

            // Rotate each head's d_k dimensions independently
            fp32* row = out + i * cfg_.d;
            for (int head = 0; head < h_; ++head) {
                apply_rope_inplace(row + head * d_k_, d_k_,
                                   cos_buf.data(), sin_buf.data());
            }
        }
    }

    // ---- Forward: explicit positions ----
    void forward(const int* token_ids, const int* positions, int n, fp32* out) {
        embedder_->embed_tokens(token_ids, n, out);

        int pairs_ = cfg_.pairs();
        int d_k_   = cfg_.d_k();
        int h_     = cfg_.h;
        std::vector<fp32> cos_buf(pairs_), sin_buf(pairs_);

        for (int i = 0; i < n; ++i) {
            hdpe_.encode_position(positions[i], cos_buf.data(), sin_buf.data());

            fp32* row = out + i * cfg_.d;
            for (int head = 0; head < h_; ++head) {
                apply_rope_inplace(row + head * d_k_, d_k_,
                                   cos_buf.data(), sin_buf.data());
            }
        }
    }

    // ---- Accessors ----
    const InputLayerConfig& config() const { return cfg_; }
    const HDPE& hdpe() const { return hdpe_; }

    // ---- Embedding only (no position encoding) ----
    void embed_raw(const int* token_ids, int n, fp32* out) {
        embedder_->embed_tokens(token_ids, n, out);
    }

private:
    InputLayerConfig cfg_;
    std::unique_ptr<HFAQEOutput> embedder_;
    HDPEConfig hdpe_cfg_;
    HDPE hdpe_;
};

#endif // NEXUS_INPUT_LAYER_CPP

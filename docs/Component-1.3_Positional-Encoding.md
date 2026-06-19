# Component 1.3 — Positional Encoding

## Executive Summary

The Transformer's attention mechanism is inherently permutation-invariant — if you shuffle the token sequence, the attention output is the same set of vectors in shuffled order. It has no built-in sense of which token came first. Positional encoding solves this by injecting order information into the representation.

Four major schemes exist. The modern standard for autoregressive LLMs is RoPE (Rotary Positional Embedding), which encodes position as a rotation applied to Query and Key vectors inside each attention layer rather than modifying the embedding directly. This specification covers all four with full mathematical detail, but treats RoPE as the primary reference.

ALiBi is flagged as architecturally problematic: its distance matrix is O(n²) space.

---

## Mathematical Breakdown & Specification

### Definitions

| Symbol | Meaning |
|---|---|
| `pos` | Token position index, `pos ∈ {0, 1, ..., n-1}` |
| `d` | Model dimension |
| `d_k` | Head dimension, `d_k = d / h` |
| `i` | Dimension index, `i ∈ {0, ..., d/2 - 1}` |
| `θᵢ` | Base frequency for dimension pair `i` |
| `m` | Token position (used interchangeably with `pos`) |

---

### Scheme A — Sinusoidal Absolute (Original Transformer, 2017)

Applied once, directly to the embedding matrix before the first layer.

```
PE(pos, 2i)   = sin( pos / 10000^(2i / d) )
PE(pos, 2i+1) = cos( pos / 10000^(2i / d) )

X_input = X_embed + PE[0:n]     X_input ∈ ℝ^{n × d}
```

Properties:
- Fixed, not learned
- Each dimension oscillates at a different frequency
- `PE[pos] · PE[pos+k]` depends only on `k` (relative offset) — theoretically allows relative position inference
- Hard cap at `n_max` (must precompute PE table up to max length)
- Cannot extrapolate cleanly beyond training length

---

### Scheme B — Learned Absolute (GPT-2, early GPT-3)

```
P ∈ ℝ^{n_max × d}     (learned parameter matrix)
X_input = X_embed + P[0:n]
```

- Trained end-to-end
- Strictly bounded to `n_max` — no mechanism for extrapolation
- Each position learns an independent vector with no structural relationship between positions
- GPT-2: `n_max = 1024`, GPT-3: `n_max = 2048`

---

### Scheme C — RoPE: Rotary Positional Embedding (LLaMA, Mistral, Gemma, GPT-NeoX, Falcon)

RoPE does **not** modify the token embedding. It is applied inside each attention layer to the Query and Key vectors only.

#### Core Idea

For a vector `x ∈ ℝ^{d_k}` at position `m`, RoPE rotates each consecutive pair of dimensions `(x_{2i}, x_{2i+1})` by angle `m · θᵢ` in 2D space:

```
θᵢ = 1 / 10000^(2i / d_k)     i ∈ {0, 1, ..., d_k/2 - 1}
```

Rotation for a single pair at position `m`:
```
[x'_{2i}  ]   [ cos(mθᵢ)  -sin(mθᵢ) ] [x_{2i}  ]
[x'_{2i+1}] = [ sin(mθᵢ)   cos(mθᵢ) ] [x_{2i+1}]
```

Full vector form using complex notation:
```
q̃ₘ = qₘ ⊗ eⁱᵐᶿ

where qₘ ∈ ℂ^{d_k/2} pairs consecutive real dimensions as complex numbers
eⁱᵐᶿ = [e^{im·θ₀}, e^{im·θ₁}, ..., e^{im·θ_{d_k/2-1}}]
```

#### Attention Score with RoPE

The key property: dot product of rotated Q and K depends only on their relative position `(m - n)`:

```
q̃ₘ · k̃ₙ = (qₘ ⊗ eⁱᵐᶿ) · (kₙ ⊗ eⁱⁿᶿ)
          = qₘ · kₙ · eⁱ⁽ᵐ⁻ⁿ⁾ᶿ
          = f(qₘ, kₙ, m-n)
```

Relative position `(m - n)` is encoded implicitly in every attention score without a separate relative bias term.

#### Practical Implementation

```
# Precompute (done once, cached)
freqs = 1.0 / (base ** (torch.arange(0, d_k, 2) / d_k))   # shape: d_k/2
positions = torch.arange(n)                                  # shape: n
freqs_matrix = torch.outer(positions, freqs)                 # shape: n × d_k/2
cos_table = torch.cos(freqs_matrix)                          # shape: n × d_k/2
sin_table = torch.sin(freqs_matrix)                          # shape: n × d_k/2

# Apply to Q (same applied to K)
# q: shape (n, d_k)
q_even = q[:, 0::2]   # shape: n × d_k/2
q_odd  = q[:, 1::2]   # shape: n × d_k/2

q_rotated_even = q_even * cos_table - q_odd  * sin_table
q_rotated_odd  = q_even * sin_table + q_odd  * cos_table

q_out = interleave(q_rotated_even, q_rotated_odd)   # shape: n × d_k
```

#### RoPE Variants for Long Context

**YaRN (Yet another RoPE extensioN):**
Scales different frequency groups differently to reduce perplexity degradation when extending beyond training length.

**LongRoPE:**
Searches for non-uniform position interpolation factors to maximize extrapolation range.

**RoPE base scaling:**
Simply increasing `base` from 10,000 to 500,000 (LLaMA-3) extends effective context.

```
LLaMA-1/2: base = 10,000    effective context ≈ 4k–8k
LLaMA-3:   base = 500,000   effective context ≈ 128k
```

---

### Scheme D — ALiBi: Attention with Linear Biases (MPT, BLOOM)

Does not modify embeddings or Q/K vectors. Adds a position-dependent bias directly to attention scores before softmax.

```
Attention(Q, K, V) = softmax( QKᵀ/√d_k + m · M ) · V

M ∈ ℝ^{n × n}     M_{ij} = -(i - j)   for i ≥ j  (causal),  -∞ for i < j
m = head-specific slope scalar
```

Slope values per head (h heads):
```
mₕ = 2^{-8h/H}     H = total heads
```

Closer tokens (small `|i - j|`) receive less negative bias → more attended.
Farther tokens receive more negative bias → decay with distance.

**Critical flaw:**
```
M ∈ ℝ^{n × n}   →   O(n²) space
```
The bias matrix must be constructed and added to the score matrix, both of which are n×n.

> 🔴 **ALiBi is O(n²) space. It is architecturally disqualified under project rules.**

---

## Complexity Analysis

| Scheme | Time | Space | Notes |
|---|---|---|---|
| Sinusoidal | O(n · d) precompute, O(n · d) add | O(n · d) | Applied once at input |
| Learned Absolute | O(n · d) lookup + add | O(n_max · d) params + O(n · d) activation | Hard length cap |
| RoPE | O(n · d_k) per layer (apply to Q, K) | O(n · d_k) sin/cos table | Applied per-layer to Q,K only |
| ALiBi | O(n²) construct + O(n²) add per layer | **O(n²) per layer** | 🔴 Quadratic — disqualified |

**RoPE detailed:**
- Precompute sin/cos: `O(n · d_k)` — done once and cached across layers
- Apply to Q: `O(n · d_k)` per layer
- Apply to K: `O(n · d_k)` per layer
- Per-layer overhead: `O(n · d_k)` — linear, negligible vs attention
- Space: sin/cos table `O(n · d_k)` — does not grow with depth

---

## Detailed Test Specification

### Correctness Tests (RoPE)

- [ ] **Shape preservation:** `RoPE(q).shape == q.shape` for `q ∈ ℝ^{n × d_k}`
- [ ] **Norm preservation:** `‖RoPE(q)[i]‖₂ == ‖q[i]‖₂` for all `i` — rotation is isometric, no magnitude change
- [ ] **Relative position property:** For any `q` at position `m`, `k` at position `n`:
  `dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m-n), RoPE(k, 0))` — depends only on offset
- [ ] **Position 0 identity:** `RoPE(x, 0)` returns `x` unchanged (cos(0)=1, sin(0)=0)
- [ ] **Periodicity:** sin/cos values are computed correctly for positions beyond training length (no clipping)
- [ ] **Causal consistency:** Applying RoPE then computing attention scores respects causal masking

### Sinusoidal Tests

- [ ] **Determinism:** `PE(pos, i)` is exactly `sin(pos / 10000^(2i/d))` or `cos(...)` — no learned parameters
- [ ] **Uniqueness:** No two distinct positions `p ≠ q` produce identical PE vectors: `PE[p] ≠ PE[q]`
- [ ] **Smoothness:** Adjacent positions produce small PE differences: `‖PE[pos+1] - PE[pos]‖₂` is bounded and decreasing with depth

### Extrapolation Tests

- [ ] **Beyond training length:** Model with RoPE (base=500k) maintains stable perplexity at 2× training context length
- [ ] **Learned absolute hard cap:** Attempting to encode position ≥ n_max raises explicit error

### Integration Tests

- [ ] **Attention score sanity:** After applying RoPE to Q and K, attention scores between a token and itself (autoregressive position) are the highest in its row (for a freshly initialized model with no other signal)
- [ ] **No gradient through sin/cos table:** The precomputed frequency table has `requires_grad=False`

### Numerical Tests

- [ ] **No NaN:** RoPE computation produces no NaN for positions up to 1M with base=10,000
- [ ] **dtype consistency:** Output dtype matches input dtype (fp32 in, fp32 out; bf16 in, bf16 out)

---

## Checklist

- [ ] Executive summary written and reviewed
- [ ] Sinusoidal scheme fully documented
- [ ] Learned absolute scheme documented
- [ ] RoPE mathematical derivation complete (rotation form + complex form)
- [ ] RoPE practical implementation documented
- [ ] RoPE long-context variants documented (YaRN, LongRoPE, base scaling)
- [ ] ALiBi documented and flagged as O(n²)
- [ ] Complexity table complete for all four schemes
- [ ] All correctness tests written
- [ ] All extrapolation tests written
- [ ] All integration tests written
- [ ] All numerical tests written
- [ ] Document reviewed against Transformer.md for consistency

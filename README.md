# README.md

# CAR-Muon: Certified Adaptive-Rank Muon Optimizer

CAR-Muon (**Certified Adaptive-Rank Muon**) is an advanced second-order optimization framework designed to achieve the training efficiency of low-rank manifold-subspace optimization (such as sMuon) while mathematically certifying convergence back to full-rank **Standard Muon** steepest-descent trajectories.

---

## 1. Project Overview

Standard Muon operates on the full parameter matrix rank, leveraging 5-step Newton-Schulz iterations to compute the polar decomposition of the updated gradient. Although highly effective, full-rank Newton-Schulz scales poorly on very large matrices ($O(d^3)$ complexity). Low-rank alternatives (like sMuon) restrict operations to rank-$r$ subspaces but often suffer from tracking delays, rank mismatch, and late-stage training plateaus.

**CAR-Muon** bridges this gap by introducing a **computable nuclear-norm descent certificate**. It dynamically scales the active projection rank $k_t$ to guarantee that the low-rank update captures at least $(1 - \varepsilon_{\text{eff}})$ of the true full-rank steepest-descent mass—bypassing high-dimensional Singular Value Decomposition (SVD) or QR decompositions on the GPU.

---

## 2. Architecture & Mathematical Formulation

```
                    +------------------------------+
                    |    Gradient Momentum M_t     |
                    +--------------+---------------+
                                   |
               +-------------------+-------------------+
               | Matmul-Only Subspace Projection       | (Zero-Ambient SVD/QR)
               |  - polar_ns: Y_t = M_t^T (M_t Q_t-1)  |
               |  - chol_invroot: G_t = Y_t^T Y_t      |
               +-------------------+-------------------+
                                   |
                                   v
               +---------------------------------------+
               | Nuclear-Norm Descent Certificate      | 
               |  ||M_t||_* <= sum(sigma_i) + delta_R  |
               +-------------------+-------------------+
                                   |
               +-------------------+-------------------+
               | AROSB (Cosine-Annealed Noise Blend)   | 
               | ETFRS (Terminal Switch to Full-Rank)  |
               +-------------------+-------------------+
                                   |
                                   v
                    +------------------------------+
                    |    Certified Weight Update   |
                    +------------------------------+
```

### 2.1 Matmul-Only Subspace Tracking
To avoid expensive host-device synchronizations caused by standard `torch.linalg.qr` on high-dimensional parameter spaces, CAR-Muon tracks the right-singular subspace using two pure matrix multiplication modes:
* **`polar_ns`**: Performs warm-started subspace iterations $Y_t = M_t^\top (M_t Q_{t-1})$ and applies 1 to 2 quintic Newton-Schulz iterations to maintain column orthonormality.
* **`chol_invroot`**: Computes the Gram matrix on the low-rank sketch $G_t = Y_t^\top Y_t + \epsilon I_r$ followed by a Newton-Schulz coupled inverse matrix square root $(G_t)^{-1/2}$ to reconstruct the orthonormal matrix $Q_t = Y_t G_t^{-1/2}$.

### 2.2 Computable Nuclear-Norm Descent Certificate
We derive an upper bound on the total nuclear norm using only thin projections onto our $r_t$-dimensional tracked subspace:
$$\|M_t\|_* \le \widehat{U}_{\text{cert}} = \sum_{i=1}^{r_t} \sigma_i(T_t) + \sqrt{\min(m,n)-r_t}\,\|R_t\|_F$$
Where:
* $T_t = M_t Q_t$ is the thin projection matrix ($m \times r_t$).
* $\|R_t\|_F^2 = \max(0, \|M_t\|_F^2 - \|T_t\|_F^2)$ represents the residual projection energy.
* $\sigma_i(T_t)$ are computed via standard SVD performed only on the tiny $r_t \times r_t$ core matrix $T_t^\top T_t$.

At each step, CAR-Muon selects the minimal active rank $k_t \in [k_{\min}, r_t]$ satisfying:
$$\sum_{i=1}^{k_t} \sigma_i(T_t) \ge (1 - \varepsilon_{\text{eff}}(t)) \widehat{U}_{\text{cert}}$$

### 2.3 Curvature-Aware Residual Injection (AROSB & ETFRS)
* **AROSB (Adaptive Residual Orthogonalization & Smooth Blending)**: Dynamically cosine-anneals the certificate tolerance $\varepsilon_{\text{eff}}(t) = \varepsilon_{\text{cert}} \cdot \frac{1}{2}(1 + \cos(\pi p_t))$. It then injects a damped, normalized orthogonal residual tail to guarantee non-zero gradient flow in forgotten directions.
* **ETFRS (Exact Terminal Full-Rank Switch)**: At a designated threshold (e.g., $p_t \ge 0.8$), CAR-Muon releases low-rank tracking structures and switches directly to standard 5-step Newton-Schulz Muon, recycling pre-allocated momentum buffers to eliminate peak memory overhead during the convergence phase.

---

## 3. Benchmarks & Experimental Setup

The implementation includes a complete validation framework across three distinct stages:

1. **Stage 0: Mathematical Audit**: Validates the upper-bound certificate $\widehat{U}_{\text{cert}} \ge \|M\|_*$ on synthetic matrices configured with extreme singular-value power-law decays.
2. **Stage 1: Systems Performance**: Profiles wall-clock latency (ms/step) and peak GPU VRAM (MB) for transformer dimension sizes ($d \in \{1024, 2048, 4096\}$).
3. **Stage 2: End-to-End Tasks**:
   * **Causal LM (NanoGPT)**: 6-layer, 6-head Causal Transformer ($d=384$) trained on the TinyShakespeare text corpus.
   * **Vision Classification (CifarResNet-9)**: Standard ResNet-9 trained on CIFAR-10 classification with 2D weight parameters updated via standard/low-rank optimizers and 1D layers updated with AdamW/SGD.
4. **Stage 3: Component Ablations**: Isolates the performance contributions of ETFRS, AROSB, and fixed-rank baselines ($r=32$).

---

## 4. Methodological Diagnostic & Experimental Results

Our experimental evaluations yielded several **negative results** that highlight fundamental challenges in implementing dynamic, certified low-rank updates under high-performance Deep Learning runtimes:

### 4.1 SVD Non-Convergence & CUDA Fallbacks
During training, PyTorch threw multiple runtime warnings:
```
UserWarning: torch.linalg.svd: During SVD computation with the selected cusolver driver, batches 0 failed to converge. A more accurate method will be used to compute the SVD as a fallback.
```
* **Root Cause**: The projected gradient matrix $T_t = M_t Q_t$ frequently contains highly degenerate or sparse spectrum states. Under half-precision runtimes (BF16), the standard `cusolver` Jacobi SVD algorithm failed to converge on these ill-conditioned matrices, prompting slow CPU/GPU fallbacks.

### 4.2 Divergence on Downstream Tasks
In end-to-end evaluations, CAR-Muon experienced high final loss values:
* **NanoGPT Val Loss**: CAR-Muon achieved a validation loss of **2.59 - 2.81**, significantly underperforming **Standard Muon (1.67)** and **sMuon (2.08)**.
* **CIFAR-10 Accuracy**: CAR-Muon reached **70.30%** test accuracy compared to **90.52%** for Standard Muon.
* **Reason for Failure**: Estimating rank metrics on rapidly fluctuating, noisy batch gradients introduced extreme instability in the tracked subspace. The resulting rank updates fluctuated wildly, creating high-frequency noise in weight directions that damaged the alignment of second-order preconditioners.

---

## 5. Future Directions

To overcome the current performance bottlenecks, future work on CAR-Muon will focus on:
1. **Spectral-Free Bounds**: Replace SVD-based singular value summation with cheap, matmul-friendly bounds (e.g., using low-order polynomial approximations of spectral projections).
2. **Looser Rank Targets**: Modify the hysteresis and rank controllers to accept looser, smoother rank targets. Preventing rapid, step-by-step changes in rank will stabilize learning trajectories.
3. **Newton-Schulz Subspace Projections**: Implement pure Newton-Schulz iterations on the projection operations. This will eliminate SVD/eigenvalue solver dependencies entirely and avoid CPU/GPU synchronizations, ensuring optimal GPU kernel utilization.

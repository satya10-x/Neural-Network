# Section 4: Investigating the Computational Complexity of Self-Attention

**Course:** Neural Processing & Systems (B.Tech)  
**Benchmark Artifact:** `section4_attention/` (Seed = `42`, PyTorch `2.15.0`)

---

## 1. Mathematical Formulation & Theoretical Derivations

### 1.1 Scaled Dot-Product Self-Attention

Given an input sequence $X \in \mathbb{R}^{n \times d}$ of $n$ tokens with embedding dimension $d$ (or per-head projections $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{n \times d_k}$, $V \in \mathbb{R}^{n \times d_v}$ with $d_k = d_v = d / h$ for $h$ heads), standard full self-attention computes:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

where the row-wise softmax for query $i \in \{1, \dots, n\}$ and key $j \in \{1, \dots, n\}$ is:

$$A_{ij} = \frac{\exp(S_{ij})}{\sum_{m=1}^{n} \exp(S_{im})}, \qquad S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{n \times n}.$$

### 1.2 Why Divide by $\sqrt{d_k}$? (Variance & Softmax Saturation Proof)

Suppose the components of query vector $q \in \mathbb{R}^{d_k}$ and key vector $k \in \mathbb{R}^{d_k}$ are independent zero-mean, unit-variance random variables:

$$\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0, \qquad \mathrm{Var}(q_r) = \mathrm{Var}(k_r) = 1 \quad (r = 1, \dots, d_k).$$

Because $q_r$ and $k_r$ are independent, $\mathbb{E}[q_r k_r] = 0$ and:

$$\mathrm{Var}(q_r k_r) = \mathbb{E}[q_r^2 k_r^2] - (\mathbb{E}[q_r k_r])^2 = \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = 1.$$

Summing over all $d_k$ independent terms gives the dot product $q \cdot k = \sum_{r=1}^{d_k} q_r k_r$:

$$\mathbb{E}[q \cdot k] = 0, \qquad \mathrm{Var}(q \cdot k) = \sum_{r=1}^{d_k} \mathrm{Var}(q_r k_r) = d_k.$$

Thus the standard deviation of raw attention logits grows as $\sqrt{d_k}$. Without scaling, large $d_k$ pushes the largest logit far above the others, driving softmax toward a one-hot vector ($A_{i, j^*} \to 1$, others $\to 0$). Since the softmax Jacobian is:

$$\frac{\partial A_{ij}}{\partial S_{im}} = A_{ij}(\delta_{jm} - A_{im}),$$

when $A_{i, j^*} \to 1$, both $1 - A_{i, j^*} \to 0$ and $A_{im} \to 0$ ($m \neq j^*$), causing gradients through softmax to vanish on saturated rows. Dividing $Q K^\top$ by $\sqrt{d_k}$ rescales variance back to $\mathrm{Var}((q \cdot k)/\sqrt{d_k}) = d_k / (\sqrt{d_k})^2 = 1$, independent of $d_k$.

### 1.3 Time & Memory Complexity Derivations

Let batch size be $B$, sequence length $n$, total embedding dimension $d$, and number of heads $h$ ($d_k = d/h$). Ignoring input/output projection layers $O(B n d^2)$ (which are identical across attention kernels), the kernel costs are:

1. **Full Self-Attention:**
   - $S = Q K^\top / \sqrt{d_k}$: per head, multiplies $(n \times d_k)$ by $(d_k \times n)$, costing $2 B h n^2 d_k = 2 B n^2 d$ FLOPs.
   - Row-wise $\text{softmax}(S)$: ~5 ops/element across $(B, h, n, n)$ $\implies 5 B h n^2$ FLOPs.
   - $A V$: multiplies $(n \times n)$ by $(n \times d_k)$ per head $\implies 2 B h n^2 d_k = 2 B n^2 d$ FLOPs.
   - **Total Time:** $\mathcal{O}(B n^2 d + B h n^2) = \mathcal{O}(n^2 d)$.
   - **Peak Memory:** Materializing the score matrix $S$ and attention weight matrix $A$ requires storing $2 B h n^2$ floats, i.e., **$\mathcal{O}(n^2)$** memory (in addition to $\mathcal{O}(n d)$ activations).

2. **Sparse Local Sliding-Window Attention (Chunked Banded):**
   - Each query $i$ attends only to keys $j$ with $|i - j| \le \lfloor w/2 \rfloor$ (local span $\approx w$).
   - Processing queries in chunks of size $L$ slices key blocks of size at most $L + 2\lfloor w/2 \rfloor$.
   - Across $n / L$ chunks, total $(q, k)$ pairs evaluated are $\approx n (L + w)$, giving **Time $\mathcal{O}(n w d)$** (linear in $n$ for fixed $w$).
   - Because each chunk's score tensor has size $B h \times L \times (L + w)$, intermediate score memory is **$\mathcal{O}(w^2)$** (constant in $n$!), while total activation memory (input/output tensors) is **$\mathcal{O}(n d)$**.

3. **Kernel Linear Attention ($\phi(x) = \text{elu}(x) + 1$):**
   - Using associativity of matrix multiplication, $\text{LinAttn}(Q, K, V) = \frac{\phi(Q)(\phi(K)^\top V)}{\phi(Q)\sum_j \phi(k_j)}$.
   - Computing $M = \phi(K)^\top V \in \mathbb{R}^{d_k \times d_k}$ per head takes $2 B h n d_k^2 = 2 B n d^2 / h$ FLOPs; multiplying $\phi(Q) M$ takes another $2 B n d^2 / h$ FLOPs.
   - **Total Time:** **$\mathcal{O}(n d^2 / h)$** (linear in $n$, quadratic in $d$).
   - **Memory:** Compact state $M$ uses $\mathcal{O}(d^2 / h)$ bytes plus $\mathcal{O}(n d)$ activations $\implies$ **$\mathcal{O}(n d + d^2 / h)$** (linear in $n$).

4. **Simple Elman RNN & Token-Wise Linear Baselines:**
   - **Simple RNN:** $h_t = \tanh(x_t W_{ih}^\top + h_{t-1} W_{hh}^\top)$ requires $4 B n d^2$ FLOPs (**Time $\mathcal{O}(n d^2)$**, **Memory $\mathcal{O}(n d)$**), matching linear attention asymptotically, *but* has a sequential dependency across $t = 1 \dots n$ that blocks parallelism.
   - **Linear Layer:** $Y = X W^\top$ requires $2 B n d^2$ FLOPs (**Time $\mathcal{O}(n d^2)$**, **Memory $\mathcal{O}(n d)$**) with full parallelism across $n$.

| Mechanism | Time Complexity (Kernel) | Intermediate Score / State Memory | Total Peak Activation Memory | Parallel Across $n$? |
| :--- | :---: | :---: | :---: | :---: |
| Full Attention | $\mathcal{O}(n^2 d)$ | $\mathcal{O}(h n^2)$ | $\mathcal{O}(n^2 + n d)$ | Yes |
| Sparse Window ($w$) | $\mathcal{O}(n w d)$ | $\mathcal{O}(h w^2)$ | $\mathcal{O}(n d + w^2)$ | Yes |
| Linear Attention | $\mathcal{O}(n d^2 / h)$ | $\mathcal{O}(d^2 / h)$ | $\mathcal{O}(n d + d^2 / h)$ | Yes |
| Simple RNN Baseline | $\mathcal{O}(n d^2)$ | $\mathcal{O}(1)$ | $\mathcal{O}(n d)$ | No (Sequential) |
| Linear Layer Baseline | $\mathcal{O}(n d^2)$ | $\mathcal{O}(1)$ | $\mathcal{O}(n d)$ | Yes |

---

## 2. Experimental Setup

All experiments were executed reproducibly using `python3 main.py --full` (`SEED = 42`) on the hardware/software configuration logged in `results/hardware_info.json`:

- **OS / Architecture:** Darwin 24.6.0 (`arm64`)
- **CPU:** Apple M1 (8 logical cores; `torch.get_num_threads() = 4`)
- **GPU:** None (`cuda_available = False`, active device = `cpu`)
- **Python / PyTorch:** Python `3.13.4`, PyTorch `2.15.0`
- **Correctness Verification:** All 8 unit tests in `test_attention.py` passed (`full_attention` matches `torch.nn.functional.scaled_dot_product_attention` to $< 10^{-5}$ on 3D, 4D, and causal-masked inputs; chunked `sparse_attention` matches an explicit banded mask to $< 10^{-5}$; associative `linear_attention` matches the explicit $n \times n$ kernel matrix to $< 10^{-5}$).
- **Timing, Memory & Completion Scope:** Median and IQR of `time.perf_counter()` over **10 repeats** after **2 warm-up runs** (`--full` mode). The sequence-length sweep ran across **$n \in \{128, 256, 512, 1024, 2048, 4096\}$** (`d = 128, h = 4, w = 32, B = 1`), and the dimension, head, window, precision, batch, and input-structure sweeps used **$n = 1024$**. All **99 benchmark rows** completed with `status = ok` up to the largest length **$n = 4096$**; **no configurations were skipped due to OOM** on this machine (peak tensor memory at $n = 4096$ for `full` was `258.00 MB`, well within system RAM). Because Python's `tracemalloc` only captures Python heap objects (`392 B – 328.9 KB`) and misses C++ ATen tensor buffers on CPU, empirical peak tensor memory was recorded via `torch.profiler(..., profile_memory=True)` alongside exact analytical `score_matrix_bytes`.

---

## 3. Results & Empirical Complexity Fitting

### 3.1 Sequence Length Scaling ($d=128, h=4, w=32, B=1$)

| $n$ | Full Time (ms) | Sparse Time (ms) | Linear Time (ms) | RNN Time (ms) | Linear Layer (ms) | Full Mem (MB) | Sparse Mem (MB) | Linear Mem (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.0974 | 0.2987 | 0.1570 | 0.7600 | 0.0147 | 0.3125 | 0.2344 | 0.1270 |
| 256 | 0.4203 | 0.6379 | 0.3101 | 1.4662 | 0.0188 | 1.1250 | 0.4844 | 0.2539 |
| 512 | 1.4033 | 1.2463 | 0.4540 | 3.1602 | 0.0318 | 4.2500 | 0.9844 | 0.5078 |
| 1024 | 6.2230 | 2.4547 | 0.5403 | 6.0134 | 0.0542 | 16.5000 | 1.9844 | 1.0156 |
| 2048 | 24.4049 | 4.8936 | 0.9815 | 12.0280 | 0.0675 | 65.0000 | 3.9844 | 2.0312 |
| 4096 | 112.1251 | 10.2182 | 2.1298 | 24.5185 | 0.2111 | 258.0000 | 7.9844 | 4.0625 |

At the largest sequence length **$n = 4096$**:
- **Sparse vs Full:** `10.97×` faster (`10.2182 ms` vs `112.1251 ms`), `32.31×` lower empirical peak tensor memory (`7.9844 MB` vs `258.0000 MB`), and `8192×` smaller intermediate score matrix (`32 KB` vs `256 MB`).
- **Linear vs Full:** `52.65×` faster (`2.1298 ms` vs `112.1251 ms`) and `63.51×` lower empirical peak tensor memory (`4.0625 MB` vs `258.0000 MB`).
- **Linear vs RNN:** `11.51×` faster (`2.1298 ms` vs `24.5185 ms`) despite identical $\mathcal{O}(n d^2)$ asymptotic scaling.

### 3.2 Log-Log Linear Regression ($\log_{10} y = \alpha \log_{10} n + \beta$)

| Method | Time Slope (All $n$) | $R^2$ (All) | Time Slope ($n \ge 256$) | $R^2$ (Tail) | Theory Time Slope | Empirical Mem Slope | Mem $R^2$ | Score Bytes Slope | Theory Mem Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` | **2.0163** | 0.9992 | **2.0239** | 0.9986 | 2.0 | **1.9417** | 0.9998 | 2.0000 | 2.0 |
| `sparse` | **1.0079** | 0.9997 | **0.9977** | 0.9997 | 1.0 | **1.0167** | 0.9999 | 0.0000 | 1.0 (act) / 0.0 (chunk) |
| `linear` | **0.6871** | 0.9672 | **0.6672** | 0.9426 | 1.0 | **1.0000** | 1.0000 | 0.0000 | 1.0 |
| `rnn` | **1.0027** | 0.9996 | **1.0056** | 0.9994 | 1.0 | **1.0000** | 1.0000 | — | 1.0 |
| `linear_layer` | **0.7292** | 0.9481 | **0.8064** | 0.9461 | 1.0 | **1.0000** | 1.0000 | — | 1.0 |

![Log-log execution time scaling vs sequence length n](results/plot_loglog_time_vs_n.png)
*Figure 1: Log-log wall-clock execution time vs sequence length $n \in [128, 4096]$ ($d=128, h=4, w=32$). Full attention achieves slope `2.02` ($R^2 = 0.999$), Sparse achieves `1.01` ($R^2 = 1.000$), crossing over Full at $n=512$, and Simple RNN achieves `1.00` ($R^2 = 1.000$), crossing below Full at $n=1024$.*

![Log-log memory scaling vs sequence length n](results/plot_loglog_memory_vs_n.png)
*Figure 2: Left: Empirical peak CPU tensor memory (via `torch.profiler`) confirms quadratic growth for Full (slope `1.94`, reaching `258.0 MB` at $n=4096$) vs linear growth for Sparse (`1.02`, `7.98 MB`) and Linear (`1.00`, `4.06 MB`). Right: Intermediate score/state matrix bytes stay constant for chunked Sparse (`32 KB`, slope `0.00`) and Linear (`16 KB`, slope `0.00`), while Full grows quadratically (`0.25 MB` $\to$ `256.0 MB`, slope `2.00`).*

![Theory vs empirical overlay](results/plot_theory_vs_empirical.png)
*Figure 3: Normalized theoretical FLOP growth (dashed) vs empirical wall-clock growth relative to $n=128$ (left), and wall-clock time against analytical MFLOPs (right). Full and Sparse track their theoretical FLOP slopes tightly up to $n=4096$, whereas Linear sits below its theoretical growth line due to fixed dispatch overhead at sub-millisecond runtimes.*

![Sparse speedup and memory reduction](results/plot_sparse_speedup.png)
*Figure 4: Speedup over full attention ($T_{\text{full}} / T_{\text{method}}$, left) and memory reduction factor (right). At $n=4096$, Sparse reaches a `10.97×` wall-clock speedup and `8192×` score-matrix byte reduction (`32.31×` empirical tensor memory reduction); Linear reaches a `52.65×` speedup.*

### 3.3 Embedding Dimension ($d$) and Head Count ($h$) Sweeps ($n=1024$)

At fixed $n=1024, h=4$, sweeping $d \in \{64, 128, 256, 512\}$ showed:
- **`rnn`:** `4.5130 ms` ($d=64$) $\to$ `5.8117 ms` ($d=128$) $\to$ `7.5831 ms` ($d=256$) $\to$ `14.8390 ms` ($d=512$), reflecting $\mathcal{O}(n d^2)$ scaling.
- **`linear`:** `0.4764 ms` $\to$ `0.5578 ms` $\to$ `0.9460 ms` $\to$ `2.3430 ms` (`4.92×` increase from $d=64$ to $d=512$).
- **`full`:** `5.7646 ms` ($d=64$) $\to$ `5.7231 ms` ($d=128$) $\to$ `6.4835 ms` ($d=256$) $\to$ `7.7149 ms` ($d=512$). Notice that between $d=64$ and $d=128$, runtime is essentially flat (`5.76 ms` vs `5.72 ms`) because the $16\text{ MB}$ $n \times n$ score matrix and softmax are memory-bandwidth bound at small $d$.
- **`sparse`:** `2.3877 ms` $\to$ `2.4591 ms` $\to$ `2.5657 ms` $\to$ `3.0317 ms` (gentle growth).

At fixed $n=1024, d=256$, sweeping $h \in \{1, 2, 4, 8, 16\}$ revealed a sharp divergence between FLOPs and wall-clock time:
- **Full Attention:** Analytical FLOPs increase by only **7.3%** (`1079.0 MFLOPs` at $h=1$ to `1157.6 MFLOPs` at $h=16$), yet median runtime **jumps $9.51\times$** (`2.4230 ms` $\to$ `23.0474 ms`) as score-matrix bytes scale $16\times$ (`4.00 MB` $\to$ `64.00 MB`).
- **Sparse Attention:** Runtime rises $2.19\times$ (`2.0610 ms` $\to$ `4.5045 ms`; FLOPs `66.4` $\to$ `71.2 MFLOPs`).
- **Linear Attention:** Analytical FLOPs **drop $14.9\times$** (`269.7` $\to$ `18.1 MFLOPs`) because $d_k = d/h$ shrinks the $(d_k \times d_k)$ state (`0.25 MB` $\to$ `0.02 MB`), keeping runtime flat/slightly lower (`1.0213 ms` at $h=1$, peaking slightly at `1.4627 ms` at $h=2$, then `0.8977 ms` at $h=16$).

![Time vs embedding dimension d](results/plot_time_vs_d.png)
*Figure 5: Execution time vs embedding dimension $d$ ($n=1024, h=4$). Sequential RNN grows steeply with $d^2$ and crosses above Full Attention for $d \ge 128$.*

![Time vs number of heads h](results/plot_time_vs_heads.png)
*Figure 6: Execution time (left) and analytical FLOPs (right) vs head count $h$ at fixed $n=1024, d=256$. Full attention runtime climbs $9.51\times$ despite nearly flat FLOPs because $h$ multiplies the $n \times n$ score tensor size by $h$ (`4 MB` $\to$ `64 MB`) and shrinks $d_k$.*

### 3.4 Approximation Error vs Window Size ($n=1024, d=128, h=4$)

| Window $w$ | Random Input Rel. Error | Structured Input Rel. Error | Sparse Time (ms, Random) | Sparse Time (ms, Structured) |
| ---: | :---: | :---: | :---: | :---: |
| 16 | 6.7250 | 1.3492 | 2.4769 | 2.3924 |
| 32 | 4.9000 | 1.1634 | 2.4944 | 2.4228 |
| 64 | 3.7058 | 0.9637 | 2.5001 | 1.9588 |
| 128 | 2.6507 | 0.8216 | 2.8528 | 2.8381 |

Full attention reference runtimes at $n=1024$ were `6.2036 ms` (random) and `5.9913 ms` (structured), averaging `6.10 ms`.

![Approximation error vs window size](results/plot_error_vs_window.png)
*Figure 7: Relative error $\|O_{\text{full}} - O_{\text{sparse}}\|_F / \|O_{\text{full}}\|_F$ vs window $w$ at $n=1024$ (left) and runtime vs $w$ (right, full baseline $= 6.10\text{ ms}$).*

### 3.5 Ablations: Removing $1/\sqrt{d_k}$ Scaling & Synthetic Long-Range Retrieval

| $d_k$ | Scaled Var | Unscaled Var | Scaled Entropy | Unscaled Entropy | Unscaled Sat. Rows ($p_{\max}>0.99$) | Scaled Med. $\|\nabla_S L\|_2$ | Unscaled Med. $\|\nabla_S L\|_2$ |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 1.0464 | 7.9709 | 4.3469 | 2.4833 | 0.39% | $2.43 \times 10^{-5}$ | $1.98 \times 10^{-4}$ |
| 16 | 1.0135 | 15.7449 | 4.3425 | 1.6933 | 0.78% | $2.09 \times 10^{-5}$ | $2.91 \times 10^{-4}$ |
| 32 | 0.9962 | 31.9094 | 4.3703 | 1.0216 | 5.86% | $1.62 \times 10^{-5}$ | $3.09 \times 10^{-4}$ |
| 64 | 1.0109 | 63.9276 | 4.3602 | 0.6859 | 17.19% | $1.51 \times 10^{-5}$ | $2.75 \times 10^{-4}$ |
| 128 | 1.0344 | 128.8469 | 4.3498 | 0.4484 | 25.39% | $1.46 \times 10^{-5}$ | $2.30 \times 10^{-4}$ |
| 256 | 0.9994 | 258.1651 | 4.3662 | 0.2943 | 43.95% | $1.30 \times 10^{-5}$ | $8.89 \times 10^{-5}$ |
| 512 | 1.0093 | 516.7407 | 4.3649 | 0.2104 | 56.25% | $1.30 \times 10^{-5}$ | $1.68 \times 10^{-5}$ |
| 1024 | 1.0104 | 1031.9816 | 4.3633 | 0.1440 | **68.16%** | $1.28 \times 10^{-5}$ | **$2.29 \times 10^{-6}$** |

In the synthetic 4-class first-token retrieval task (`w = 64`, half-window $= 32$), test accuracy across $n \in \{16, 32, 64, 128, 256, 512\}$ was:
- $n=16$ (dist 15): Full `100.00%`, Sparse `100.00%`, Linear `99.61%`
- $n=32$ (dist 31): Full `100.00%`, Sparse `100.00%`, Linear `99.61%`
- $n=64$ (dist 63 > 32): Full `100.00%`, **Sparse `29.69%`** (random chance), Linear `96.48%`
- $n=128$ (dist 127 > 32): Full `100.00%`, **Sparse `23.83%`**, Linear `92.19%`
- $n=256$ (dist 255 > 32): Full `100.00%`, **Sparse `25.00%`**, Linear `78.52%`
- $n=512$ (dist 511 > 32): Full `100.00%`, **Sparse `25.39%`**, Linear `55.47%`

![Ablations and retrieval task](results/plot_ablations.png)
*Figure 8: (a) Empirical $\mathrm{Var}(q \cdot k) \approx d_k$ without scaling; (b) Softmax entropy collapses without scaling; (c) Median per-row score gradient drops $135\times$ from $d_k=32$ (`3.09e-4`) to $1024$ (`2.29e-6`) as `68.16%` of rows saturate; (d) Long-range retrieval accuracy up to $n=512$ collapses sharply at $n > w/2$ for 1-layer sparse attention and decays steadily to `55.47%` for linear attention.*

### 3.6 Generalization Tests ($n=1024, d=128, h=4, w=32$)

- **Precision (`dtype_sweep`):**
  - `float32`: Full `5.9095 ms` (`16.50 MB`), Sparse `2.4265 ms` (`1.98 MB`), Linear `0.5362 ms` (`1.02 MB`).
  - `bfloat16`: Full `93.0319 ms` (`8.25 MB`, **15.74× slower**), Sparse `7.3691 ms` (`0.99 MB`, `3.04×` slower), Linear `1.8900 ms` (`0.51 MB`, `3.52×` slower). Relative errors vs `float32` full attention (`5.0017` sparse, `0.7770` linear) match `float32` (`5.0173` sparse, `0.7763` linear).
  - `float16`: Full `93.3302 ms` (`8.25 MB`, **15.79× slower**), Sparse `7.2945 ms` (`0.99 MB`, `3.01×` slower), Linear `2.2242 ms` (`0.51 MB`, `4.15×` slower).
- **Batch Size (`batch_sweep`, $B \in \{1, 4, 8\}$):**
  - `full`: `5.8801 ms` (`16.50 MB`) $\to$ `24.3682 ms` (`66.00 MB`) $\to$ `52.6366 ms` (`132.00 MB`).
  - `sparse`: `2.4285 ms` (`1.98 MB`) $\to$ `6.5735 ms` (`17.81 MB`) $\to$ `11.3344 ms` (`35.63 MB`).
  - `linear`: `0.6215 ms` (`1.02 MB`) $\to$ `3.0234 ms` (`10.00 MB`) $\to$ `6.1373 ms` (`20.00 MB`).
- **Input Structure (`device_input_sweep`, CPU only):** Runtime is virtually invariant to input structure (`full`: `6.0756 ms` random vs `6.1034 ms` structured; `sparse`: `2.4435 ms` vs `2.4257 ms`; `linear`: `0.5272 ms` vs `0.4993 ms`), while Sparse approximation error drops `4.48×` on structured inputs (`5.2006` $\to$ `1.1621`), whereas Linear error increases slightly (`0.7636` $\to$ `0.9177`).

![Precision and batch size generalization](results/plot_generalization.png)
*Figure 9: Left: Precision sweep on Apple M1 CPU (`n=1024, d=128, h=4`) shows `bfloat16` and `float16` are ~15.8× slower for full attention despite halving memory. Right: Batch size scaling ($B \in \{1, 4, 8\}$) scales runtime roughly linearly (`8.95×` for Full, `4.67×` for Sparse, `9.87×` for Linear from $B=1$ to $B=8$).*

---

## 4. Critical Analysis

1. **Asymptotic Slopes vs Small-$n$ Dispatch Overhead:**  
   Extending $n$ to `4096` puts `full` (`2.0163`, $R^2 = 0.9992$; tail `2.0239`) and `sparse` (`1.0079`, $R^2 = 0.9997$; tail `0.9977`) directly onto their theoretical exponents of `2.0` and `1.0`. At $n = 2048$ and $4096$, quadratic compute (`24.4 ms` and `112.1 ms`) completely swamps sub-millisecond PyTorch dispatch overhead. By contrast, **`linear` attention** still yields a sub-linear log-log slope of **`0.6871`** ($R^2 = 0.9672$; tail `0.6672`) even up to $n = 4096$, because its total FLOP count is so low that runtime remains under `1 ms` through $n = 2048$ (`0.157 ms` $\to$ `0.982 ms`) and only enters true $2\times$ linear doubling between $n = 2048 \to 4096$ (`0.982 ms` $\to$ `2.130 ms`, `2.17×`). Similarly, `linear_layer` stays under `0.22 ms` at $n = 4096$ (slope `0.7292`). Meanwhile, empirical peak tensor memory matches theory cleanly across all methods (`1.94` full, `1.02` sparse, `1.00` linear/RNN/linear_layer).

2. **Cache, Bandwidth, and Parallelism Effects:**  
   - **RNN vs Linear Attention:** Both are $\mathcal{O}(n d^2)$, yet at $n=4096$ `simple_rnn_baseline` takes `24.52 ms` vs `2.13 ms` for `linear_attention` (**$11.51\times$ slower**), because RNN's $t$-loop cannot parallelize across sequence tokens and incurs 4096 Python loop iterations.
   - **Head Count Explosion in Full Attention:** Splitting $d=256$ into $h=16$ heads ($d_k=16$) at $n=1024$ increases score-matrix memory $16\times$ (`4.0 MB` $\to$ `64.0 MB`), overflowing CPU L1/L2 caches and making row-wise `softmax` memory-bandwidth bound, causing a **$9.51\times$ slowdown** despite only `+7.3%` more FLOPs.
   - **Crossover Point of Chunked Sparse Attention:** For $n \le 256$, chunked `sparse_attention` is *slower* than `full_attention` (`0.299 ms` vs `0.097 ms` at $n=128$; `0.638 ms` vs `0.420 ms` at $n=256$) due to Python chunk-loop overhead (`n / chunk_size` iterations + mask creation). It crosses over at $n = 512$ (`1.246 ms` vs `1.403 ms`) and achieves a `10.97×` speedup by $n = 4096$.

3. **Memory Limits & OOM Behavior:**  
   Full attention allocates $4 B h n^2$ bytes in `fp32` for scores alone (plus $4 B h n^2$ for softmax weights). In this run (`B = 1, h = 4, n = 4096`), `full` used `256 MB` for scores and `258 MB` empirical peak tensor memory, so zero configurations hit OOM. However, scaling to a realistic training batch (`B = 8, h = 8, n = 4096`) requires `4.3 GB` just for forward scores+weights (exceeding 8 GB once backward activations/gradients are stored), whereas chunked `sparse_attention` ($w=32$) holds intermediate score memory constant at `32 KB` (for `B=1, h=4`) regardless of $n$. Our benchmark handles `RuntimeError`/`MemoryError` cleanly by logging `status="OOM"`.

4. **Where Sparse and Linear Attention Lose Accuracy:**  
   - On random i.i.d. inputs at $n=1024$, attention weights are diffuse across all 1024 tokens, so truncating to a local window yields large approximation error (`2.65–6.73`); on locally structured inputs, error drops `3.2×–5.0×` (`0.82–1.35`).
   - In the 1-layer retrieval task, local sparse attention has a **hard receptive-field horizon** of $\lfloor w/2 \rfloor = 32$: any dependency farther than 32 tokens collapses to chance (`23.8%–29.7%` for $n \ge 64$), requiring $L$ stacked layers to reach distance $L \cdot \lfloor w/2 \rfloor$. Linear attention reaches globally, but its compressed $(d_k \times d_k)$ state suffers worsening distractor interference as $n$ increases, dropping from `99.61%` ($n=16, 32$) to `78.52%` ($n=256$) and `55.47%` ($n=512$).

---

## 5. Honest Limitations & Unexpected Results

1. **Reduced Precision (`fp16` / `bf16`) Was Nearly 16× Slower on CPU:**  
   Although `bfloat16` and `float16` halved empirical peak tensor memory at $n=1024$ (`16.50 MB` $\to$ `8.25 MB` for full attention), wall-clock time *increased* from `5.91 ms` (`fp32`) to `93.03 ms` (`bf16`) and `93.33 ms` (`fp16`) on Apple M1 CPU. Unlike NVIDIA Tensor Cores, CPU PyTorch lacks native half-precision GEMM/softmax acceleration here and falls back to slow software emulation.
2. **Sparse Runtime Dip at $w=64$ on Structured Inputs:**  
   In the window sweep ($n=1024$), structured `w=64` (`1.9588 ms`) ran faster than `w=16` (`2.3924 ms`) and `w=32` (`2.4228 ms`), while random `w=64` (`2.5001 ms`) stayed flat relative to `w=32` (`2.4944 ms`). This occurs because `chunk_size = max(32, min(N, w))` halves Python chunk-loop iterations from 32 (`w=16, 32`) to 16 (`w=64`), offsetting the wider local matmul (plus minor CPU measurement variance on the single structured `w=64` sweep).
3. **`tracemalloc` Blind Spot & CPU-Only Run:**  
   Standard Python `tracemalloc` reported `392 B – 2.2 KB` for attention kernels (`11–329 KB` for the Python-loop RNN) because PyTorch allocates C++ tensor buffers outside Python's allocator; `torch.profiler` was needed to capture real tensor scaling. Additionally, no CUDA GPU was available (`cuda_available = False`), so CPU-vs-GPU device comparisons and GPU `fp16` speedups remain untested on this machine.
4. **Unscaled $\|\nabla_Q L\|_F$ vs $\|\nabla_S L\|_2$ in Scaling Ablation:**  
   While median per-row score gradient $\|\nabla_S L\|_2$ dropped **$135\times$** from $d_k=32$ (`3.09e-4`) to $d_k=1024$ (`2.29e-6`) as `68.16%` of rows saturated, aggregate $\|\nabla_Q L\|_F$ *increased* (`0.0225` $\to$ `0.1518`) because the remaining ~32% unsaturated rows lacked $1/\sqrt{d_k}$ attenuation and scaled with $\|K\|_F \propto \sqrt{d_k}$ — showing that unscaled attention suffers simultaneously from **vanishing gradients on saturated rows and large spiky gradients on unsaturated rows**.

---

## 6. Conclusion

Full-scale benchmarking up to $n=4096$ confirms the theoretical complexity hierarchy of self-attention: standard full attention exhibits $\mathcal{O}(n^2 d)$ time (empirical slope `2.02`, $R^2 = 0.999$) and $\mathcal{O}(n^2)$ memory (slope `1.94`), reaching `112.1 ms` and `258.0 MB` at $n=4096$ and slowing `9.51×` when split across 16 heads due to cache/bandwidth pressure. Chunked sliding-window sparse attention genuinely eliminates the $n \times n$ matrix, scaling linearly in time (slope `1.01`, $R^2 = 1.000$) with constant `32 KB` chunk-score memory to deliver a `10.97×` speedup and `32.31×` tensor memory reduction at $n=4096$, while sacrificing single-layer retrieval beyond $w/2$. Kernel linear attention achieves `52.65×` speedup over full attention and `11.51×` over an $\mathcal{O}(n d^2)$ sequential RNN at $n=4096$, though finite-state interference degrades retrieval accuracy to `55.47%` at $n=512$. Finally, the $1/\sqrt{d_k}$ scaling factor is empirically confirmed to keep logit variance at $\approx 1.0$, prevent softmax saturation, and stabilize attention gradients.

---

## 7. Quick vs Full Run Comparison

| Metric | `--quick` Run ($n \le 1024$, 3 repeats) | `--full` Run ($n \le 4096$, 10 repeats) |
| :--- | :---: | :---: |
| Full Attention Time Slope ($R^2$) | `1.6107` (`0.9533`) | **`2.0163`** (`0.9992`) |
| Full Attention Tail Time Slope ($n \ge 256$) | `2.0473` (`1.0000`) | **`2.0239`** (`0.9986`) |
| Full Attention Empirical Mem Slope | `1.9085` (`0.9998`) | **`1.9417`** (`0.9998`) |
| Sparse Attention Time Slope ($R^2$) | `0.9154` (`0.9997`) | **`1.0079`** (`0.9997`) |
| Sparse Attention Empirical Mem Slope | `1.0268` (`0.9999`) | **`1.0167`** (`0.9999`) |
| Linear Attention Time Slope ($R^2$) | `0.6123` (`0.9434`) | **`0.6871`** (`0.9672`) |
| Simple RNN Time Slope ($R^2$) | `0.9983` (`0.9999`) | **`1.0027`** (`0.9996`) |
| Sparse Speedup over Full (at max $n$) | `2.57×` ($n = 1024$) | **`10.97×`** ($n = 4096$) |
| Linear Speedup over Full (at max $n$) | `10.52×` ($n = 1024$) | **`52.65×`** ($n = 4096$) |

**Why they differ:** In `--quick` mode ($n \in [128, 1024]$), the smallest point ($n=128$, ~0.1–0.24 ms) carries heavy fixed PyTorch dispatcher and thread-pool overhead relative to compute, pulling the 4-point `full` slope down to `1.61` and `sparse` to `0.92`, and limiting `sparse` speedup to `2.57×` at $n=1024$. Adding $n=2048$ and $n=4096$ with 10 repeats in `--full` mode pushes full and sparse well into their asymptotic regimes (tens to hundreds of milliseconds), lifting `full` to `2.02` and `sparse` to `1.01`, expanding speedups to `10.97×` (`sparse`) and `52.65×` (`linear`), and also tightening median timings (`full` at $n=128$ dropped from `0.2375 ms` in `--quick` to `0.0974 ms` in `--full` due to 2 warm-ups + 10 repeats smoothing cold-start jitter).

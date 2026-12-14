# TEC-323 Term Assignment — Submission Package (`NPS_Assignment`)

**Course:** Neural Processing & Systems (B.Tech), Term Assignment **TEC-323**  
**Assigned Problem Track:** **Problem 4 of each of Sections I – VI** (Student ID ends in `4`)  
**Submission Deadline:** 20 December 2026

---

## 1. Problem Map (Sections I.4 – VI.4)

| Section | Title | Directory | Executed Scope in `results/` | `--full` Run? |
| :---: | :--- | :--- | :--- | :---: |
| **I.4** | Can a Smaller Neural Network Learn as Effectively as a Larger Network? | [section1_compression/](section1_compression/) | `--medium` (`3` seeds, 54k/6k/10k) + `--controls-only` + `--followup` | No (`medium`) |
| **II.4** | Investigating Residual Connections and Their Effect on Deep Network Performance | [section2_residual/](section2_residual/) | `--medium` (`3` seeds, depth `5, 10, 20, 50`, 5k/1.5k FMNIST) | No (`medium`) |
| **III.4** | Reinforcement Learning under Changing Environmental Conditions | [section3_rl/](section3_rl/) | `--medium` (`20` tabular / `20` DQN main seeds) + `controls.py` + `controls_phase2.py` | No (`medium`) |
| **IV.4** | Investigating the Computational Complexity of Self-Attention | [section4_attention/](section4_attention/) | **`--full`** (`n` up to `4096`, `10` repeats, `seed=42`) | **Yes (`full`)** |
| **V.4** | Can a Neural Network Explain Its Own Predictions? | [section5_explainability/](section5_explainability/) | `--medium` (`3` seeds, `N=200` eval) + `--controls-only` + control plots | No (`medium`) |
| **VI.4** | Intelligent Agriculture: Can Multiple Sensor Measurements Predict Crop Growth Deficit and Biomass Yield? | [section6_agriculture/](section6_agriculture/) | `--medium` (`5` splits) + `--controls` + `--loco-sweeps` (`7` LOCO chambers) | No (`medium` + LOCO) |

Additional package deliverables:
- Consolidated report: [report/NPS_Term_Assignment.md](report/NPS_Term_Assignment.md) and [report/NPS_Term_Assignment.pdf](report/NPS_Term_Assignment.pdf)
- Multi-section verifier: [verify_all.py](verify_all.py) (outputs [verification_log.txt](verification_log.txt))
- Viva preparation guide: [VIVA_CHEATSHEET.md](VIVA_CHEATSHEET.md)
- Data & licence audit: [LICENSES_AND_DATA.md](LICENSES_AND_DATA.md)

---

## 2. Environment & Installation

Tested on **Apple M1 CPU** (`Darwin 24.6.0 arm64`, macOS `15.6.1`, 8 logical cores, `active_device = cpu`, `cuda_available = False`, `torch_num_threads = 4`). Exact Python and package versions verified from `hardware_info.json` and the active environment:

- **Python:** `3.13.4`
- **Packages:** `torch==2.15.0`, `torchvision==0.29.2`, `numpy==2.5.1`, `pandas==3.0.5`, `matplotlib==3.11.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`, `pillow==13.0.0`, `captum==0.9.0`, `shap==0.54.1`, `lime==0.2.0.1`

Install all merged dependencies (plain `pip` may not be on `PATH`; use `python3 -m pip`):

```bash
python3 -m pip install -r requirements.txt
```

Verify all six sections (`unit tests` + `--quick --out-dir results_quick` without overwriting `results/`):

```bash
python3 -u verify_all.py
```

*(On an empty cache, internet is needed once for Sections 1, 2, 5 `--quick` Fashion-MNIST download and Section 6 `4TU` archive download; Sections 3 and 4 run 100% offline. No GPU is required.)*

---

## 3. Commands, Seeds, and Run Times (Apple M1 CPU)

All sections fix the global seed in one place (`SEED = 42`). Multi-seed sweeps use consecutive seeds (`42, 43, 44` for 3-seed runs; `42–46` for 5-seed runs; `0..19` offsets in Section 3 RL).

| Section | Unit Tests Command & Time | `--quick` Command & Time | `--medium` / Main Run Command & Time | Extra / Control / Demo Commands & Time | `--full` Estimate / Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **I.4** | `python3 -m unittest test_compression.py -v` (`5` tests, **0.13 s** / `2.24 s` venv) | `python3 -u main.py --quick --out-dir results_quick` (**17.51 s** warm / **191.17 s** cold w/ FMNIST) | `python3 -u main.py --medium` (**1055.59 s** / 17m 36s measured) | `--controls-only`: **164.20 s**; `--followup`: **433.27 s** (measured) | `python3 -u main.py --full` (~25–35 min est.; **not run**) |
| **II.4** | `python3 -m unittest test_residual.py -v` (`6` tests, **0.08 s** / `0.96 s` venv) | `python3 -u main.py --quick --out-dir results_quick` (**92.41 s** cold w/ FMNIST measured) | `python3 -u main.py --medium` (**302.81 s** / 5m 03s reported; `265.59 s` CSV train sum) | Included inside `--medium` (`dead_relu_diagnostics`, `alpha_usage`, `lr=0.01` check) | `python3 -u main.py --full` (~20–30 min est.; **not run**) |
| **III.4** | `python3 -m unittest test_rl.py -v` (`7` tests, **0.68 s** / `1.60 s` venv) | `python3 -u main.py --quick --out-dir results_quick` (**230.69 s** / `249.95 s` measured) | `python3 -u main.py --medium` (**1242.48 s** / 20m 42s measured) | `controls.py`: **3752.60 s**; `controls_phase2.py`: **2434.71 s**; `--demo`: ~5 s est. | `python3 -u main.py --full` (~45–60 min est.; **not run**) |
| **IV.4** | `python3 -m unittest test_attention.py -v` (`8` tests, **0.04 s** / `0.92 s` venv) | `python3 -u main.py --quick --out-dir results_quick` (**35.65 s** measured) | *(Section IV uses `--quick` / `--full`)* | `python3 -u main.py --full` (**~101 s** inferred from `results/` file mtimes) | **`--full` WAS RUN** (`n` up to `4096`, `10` repeats) |
| **V.4** | `python3 -m unittest test_explainability.py -v` (`5` tests, **0.11 s** / `2.86 s` venv) | `python3 -u main.py --quick --out-dir results_quick` (**38.06 s** warm / **102.11 s** cold w/ FMNIST) | `python3 -u main.py --medium` (**1221.88 s** / 20m 22s measured) | `--medium --controls-only`: **290.80 s**; `--control-plots-only`: ~3 s est. | `python3 -u main.py --full` (~35–45 min est.; **not run**) |
| **VI.4** | `python3 -m unittest test_agri.py -v` (`6` tests, **0.91 s** / `5.50 s` cold venv) | `python3 -u main.py --quick --out-dir results_quick` (**40.57 s** measured) | `python3 -u main.py --medium` (**105.81 s** measured in `hardware_info.json`) | `--controls`: **136.08 s**; `--loco-sweeps`: **123.56 s** (measured); `--demo`: ~3–5 s est. | `python3 -u main.py --full` (~4–7 min est.; **not run**) |

*(Measured fresh-venv `verify_all.py` total across all `12/12` steps including empty-cache downloads: **`706.70 s`** in [verification_log.txt](verification_log.txt).)*

---

## 4. Own Implementation vs. Library Functionality

| Section | Implemented From Scratch (`[MY IMPLEMENTATION]`) | Library / Framework Primitives (`[PYTORCH PRIMITIVE]` / `[LIBRARY]`) |
| :--- | :--- | :--- |
| **I.4** Compression | `ConfigurableMLP`, `build_student_by_width`, `analytical_param_count`; `compute_neuron_keep_indices`, `build_physically_pruned_mlp` (physical tensor slicing), `unstructured_prune_mlp`, `distillation_loss`; `serialized_size_mb`, `compute_analytic_macs_flops`, `measure_memory_breakdown`, `measure_inference_latency_ms`, `compute_ece` | `nn.Linear`, `nn.ReLU`, `F.cross_entropy`, `F.kl_div`, `torch.optim.Adam`, `torch.profiler`, `torchvision.datasets.FashionMNIST`, `TF.rotate`, `sklearn.metrics.f1_score` |
| **II.4** Residual | `PlainBlock`, `ResBlock` ($h + \alpha F(h)$), `DeepMLP` (`residual_zeroinit`, `residual_scaled`), `count_parameters`; `GradientRecorder`, `classify_gradient_health`, `measure_residual_branch_usage`, `measure_dead_relu_fraction`; `make_two_spirals` | `nn.Linear`, `nn.BatchNorm1d`, `nn.ReLU`, `nn.Tanh`, `nn.init.*`, `torch.optim.SGD`, tensor `.register_hook()`, `FashionMNIST`, `StandardScaler`, `train_test_split` |
| **III.4** RL | `GridWorld`, `ChangeEvent`, 5 change schedules + 3 generalization layouts, exact transition kernel, `solve_value_iteration`, `exact_finite_horizon_optimal_return`; `ExplorationPlugin` (`ε-greedy`, Boltzmann, UCB, `adaptive_epsilon`), `TabularQLearning`, `TabularSARSA`, `ReplayBuffer`, `QNetwork`, `DQNAgent`, Double DQN; regret, adaptation time, forgetting & stability metrics | `torch.nn.Linear`, `F.relu`, `F.smooth_l1_loss`, `torch.optim.Adam`, `clip_grad_norm_`, `numpy`, `pandas`, `matplotlib`, `Pillow` *(zero external RL/Gym agents)* |
| **IV.4** Attention | `full_attention`, chunked banded `sparse_attention` (avoids $N \times N$ allocation), associative `linear_attention`, `split_heads`/`merge_heads`/`MultiHeadAttentionLayer`, `simple_rnn_baseline`, `linear_layer_baseline`; FLOP/byte estimators, log-log regression, scaling ablation, retrieval task | `torch.matmul`, `torch.softmax`, `F.elu`, `torch.tanh`, `nn.Linear`, `torch.profiler`, `tracemalloc`, `numpy.polyfit`; `F.scaled_dot_product_attention` used **only** as unit-test oracle |
| **V.4** Explainability | `SmallCNN`, `DeeperCNN`, `TabularMLP`; custom hook-based `grad_cam`, `vanilla_gradient_saliency`, `random_attribution_baseline`; Gaussian-blur/mean deletion & insertion AUCs, tie-aware masked Spearman $\rho$, top-$k$ overlap, Adebayo weight cascade, Clever Hans `spurious_patch_mass`, tabular top-$k$ deletion | `captum.attr.IntegratedGradients`, `shap.GradientExplainer`, `shap.KernelExplainer`, `lime.lime_tabular.LimeTabularExplainer`, `sklearn.linear_model.LogisticRegression`, `permutation_importance`, `scipy.stats.rankdata` |
| **VI.4** Agriculture | 4TU auto-downloader & causal 7-day climate alignment (`_compute_vpd_kpa`, `load_tomato_sensor_dataset`), stage-residual label derivation (`derive_growth_alert_labels`), `TrainOnlyPreprocessor`, `CropSensorMLPNet` + training loop, 5 missingness mechanisms & faults, `expected_calibration_error`, `bootstrap_ci`, `SensorQualityGate`, `optimize_cost_threshold`, 7-chamber LOCO & cluster bootstrap | `LogisticRegression`, `RandomForestClassifier`/`Regressor`, `HistGradientBoostingClassifier`/`Regressor`, `Ridge`, `GradientBoostingRegressor`, `KNeighborsClassifier`/`Regressor`, `SimpleImputer`, `KNNImputer`, `IterativeImputer`, `StandardScaler`, `GroupKFold`, `IsotonicRegression`, `permutation_importance` |

---

## 5. Datasets Summary

- **Fashion-MNIST (Sec I.4, II.4, V.4):** Zalando Research (Xiao et al., 2017), MIT License, auto-downloaded via `torchvision.datasets.FashionMNIST(..., download=True)`.
- **Two-Spirals (Sec II.4), Non-Stationary 8×8 GridWorld (Sec III.4), Synthetic Attention & Retrieval (Sec IV.4):** Procedurally generated in memory (offline, seeded).
- **UCI Breast Cancer Wisconsin (Sec V.4):** `sklearn.datasets.load_breast_cancer()` (569 samples, 30 features, CC BY 4.0 / BSD-3-Clause, offline).
- **Wageningen Dwarf Tomato Vertical Farm Trials (Sec VI.4):** Righini, Karpe, & Marcelis (WUR), 4TU.ResearchData (`DOI: 10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1`, CC BY 4.0), auto-downloaded via `data.py::ensure_dataset_extracted()` (`urllib.request` + `tar -xf`).
- See [LICENSES_AND_DATA.md](LICENSES_AND_DATA.md) for URLs, checksums/counts, and rejected dataset audits.

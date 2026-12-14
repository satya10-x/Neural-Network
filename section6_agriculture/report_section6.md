# Section 6: Intelligent Agriculture — Can Multiple Sensor Measurements Predict Crop Growth Deficit and Biomass Yield?

## 1. Problem Formulation and Mathematical Framework

Consider an agricultural monitoring problem where each sample $i \in \{1, \dots, N\}$ is described by an $F$-dimensional sensor and crop-state feature vector $\mathbf{x}_i \in \mathbb{R}^F$ partitioned into three semantic groups:
1. **Microclimate telemetry** (`climate`, 10 features): 7-day rolling mean, standard deviation, and range of air temperature ($T_{\text{air}}$), relative humidity ($\text{RH}$), computed Vapor Pressure Deficit ($\text{VPD}$), ambient $\text{CO}_2$, and reported 24 h mean air temperature.
2. **Radiative / light energy** (`radiation`, 3 features): 7-day mean indoor radiation ($\text{Rad}_{\text{in}}$), cumulative chamber radiation ($\sum \text{Rad}_{\text{in}}$), and cumulative Photosynthetically Active Radiation per plant ($\text{Cum PAR}$).
3. **Crop stage & canopy state** (`canopy`, 5 features): Days After Sowing ($\text{DAS}$), planting density ($\text{p/m}^2$), cultivar indicator (`cultivar_red`), plant height ($\text{cm}$), and leaf count ($n_{\text{leaves}}$).

We formulate two complementary prediction tasks over these measurements:

### 1.1 Regression and Derived Growth-Deficit Classification
- **Continuous Biomass Regression:** Directly predicts $\log(1 + \text{FW}_i)$ and back-transformed fresh whole-plant biomass $\widehat{\text{FW}}_i = \exp(\hat{z}_i) - 1$ ($\text{g/plant}$), evaluated via RMSE, MAE, and $R^2$.
- **Derived Growth-Deficit Alert ($y_i \in \{0, 1\}$):** Importantly, **`low_growth_alert` is a derived operational growth-deficit alert, not an externally annotated field or physiological crop-stress label**. Because the authentic WUR dataset records continuous harvested biomass (`FW Whole plants calc (g)`) rather than categorical plant stress, we fit a non-parametric stage growth expectation curve $\hat{\mu}_{\text{train}}(\text{DAS})$ and local spread $\hat{\sigma}_{\text{train}}(\text{DAS})$ strictly on the **training chambers** via $K$-Nearest Neighbors ($K=25$ and $K=30$). A sample is labeled $y_i = 1$ (*growth deficit alert*) if its stage-standardized residual falls below the training quantile $q_{\alpha}^{\text{train}}$ (default $\alpha = 0.30$; sensitivity tested at $\alpha \in \{0.20, 0.30, 0.40\}$):
  $$z_i = \frac{\log(1 + \text{FW}_i) - \hat{\mu}_{\text{train}}(\text{DAS}_i)}{\max(\hat{\sigma}_{\text{train}}(\text{DAS}_i),\, 0.10)}, \qquad y_i = \mathbb{I}\!\left[z_i < q_{\alpha}^{\text{train}}\right].$$
  Because $\hat{\mu}_{\text{train}}$, $\hat{\sigma}_{\text{train}}$, and $q_{\alpha}^{\text{train}}$ are frozen from training chambers alone, zero validation or test distribution information leaks into the labels.

### 1.2 Imbalanced Learning Loss, Missingness Model, and Noise Model
For binary probability estimation $\hat{p}_i = f_\theta(\mathbf{x}_i) = \sigma(\ell_i)$, our custom PyTorch MLP minimizes class-weighted binary cross-entropy:
$$\mathcal{L}_{\text{BCE-w}}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \left[ w_{+} y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i) \right], \qquad w_{+} = \frac{N_{-}}{N_{+}}.$$
Missingness masking appends a binary indicator $\mathbf{m}_i \in \{0, 1\}^F$ ($m_{ij} = 1$ if observed, $0$ if missing) after training-set standardization (`MLP + Mask`):
$$\tilde{\mathbf{x}}_i = \left[\, \mathbf{x}^{\text{scaled}}_i \odot \mathbf{m}_i \;;\; \mathbf{m}_i \,\right] \in \mathbb{R}^{2F}.$$
Under sensor faults, inputs experience additive Gaussian noise $\epsilon_{ij} \sim \mathcal{N}(0, (\sigma \cdot s_j)^2)$, gradual linear drift $x'_{ij} = x_{ij} + \delta \cdot s_j \cdot \frac{i}{N}$, block missingness, or stuck-at flat-line faults ($x'_{ij} = c_j$).

### 1.3 Cost-Sensitive Decision Thresholding and Calibration Metrics
Under false-alarm cost $C_{\text{FP}} > 0$ and missed-deficit cost $C_{\text{FN}} > C_{\text{FP}}$ ($C_{\text{TP}} = C_{\text{TN}} = 0$), issuing an alert reduces expected risk whenever:
$$C_{\text{FP}}(1 - p) < C_{\text{FN}} p \iff p > \tau_{\text{theory}} = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}.$$
Because finite-sample probabilities can be miscalibrated, we evaluate both uncalibrated probabilities and validation-fit **Platt (logistic)** and **Isotonic** calibration paired with $\tau_{\text{theory}}$, alongside **Expected Calibration Error (ECE)** across $B=10$ bins:
$$\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} \left|\,\text{acc}(b) - \text{conf}(b)\,\right|.$$

---

## 2. Dataset Provenance, Label Audit, and Chamber-Grouped Splitting

### 2.1 Candidate Screening and Dataset Selection
Public agricultural datasets were audited prior to modeling and rejected where flawed:
- Kaggle `plant_health_data.csv` (documented simulated biosensors), GitHub `plant_vase1` (`100%` negative `irrgation`), UCI `1186` (*Paddy*, `2,378/2,789` repeated feature tuples), Zenodo `18891490` (*Olive*, static SoilGrids + single weather station giving `R² = -0.245`), and Zenodo `3885844` (*Cocoa*, post-stress missingness `78.8%` vs `0.4%` leaking mortality `alive=0`).

**Verified Real Dataset:**
- **Dataset:** *Dwarf tomato trials in a research vertical farm facility: climate, yield and crop related data* (I. Righini, M. Karpe, & L. F. M. Marcelis, Wageningen University & Research).
- **Source & License:** [4TU.ResearchData Record](https://data.4tu.nl/datasets/1ab846cb-c590-4220-9da7-f17e2217f96c/1) (DOI: `10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1`, `CC BY 4.0`).
- **Structure:** **465** destructive crop samples (`0` exact duplicate rows; `plant_height` has `69` natural `NaN`s) across **14 cultivar runs** (`Red` F12414: 231 rows; `Orange` F13469B: 234 rows) over **2021** (177 rows) and **2022** (288 rows), merged with causal 7-day trailing and cumulative summaries from **40,046** hourly `IndoorClimate` telemetry readings (`18` features across `climate`, `radiation`, `canopy`).

### 2.2 Chamber-Level Grouping and Cluster-Aware Uncertainty
Because Red and Orange cultivars in the same compartment share identical climate telemetry, all splits group strictly by **`chamber_id`** (**7 independent chamber experiments**).
- **Important statistical note:** The `5` random seeds (`42–46`) in [clean_classification_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/clean_classification_summary.csv) and [clean_regression_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/clean_regression_summary.csv) create overlapping 4-train / 1-val / 2-test **partitions of the same 7 chambers**, so those 5 splits are **not statistically independent**.
- **Cluster-aware evaluation:** To obtain valid cluster-level uncertainty, we added **Leave-One-Chamber-Out (LOCO)** across all **7 chambers** (`5` train / `1` val / `1` test) and **chamber-level bootstrap 95% confidence intervals** (`2,000` resamples over the 7 independent chamber metric values) in [controls_loco_classification.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_loco_classification.csv), [controls_chamber_bootstrap_cls.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_chamber_bootstrap_cls.csv), [controls_loco_regression.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_loco_regression.csv), and [controls_chamber_bootstrap_reg.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_chamber_bootstrap_reg.csv). Headline claims below use these **chamber-level CIs**, never row-level or dependent 5-seed partition CIs.

### 2.3 One-Feature Label Audit and Correlation Check
From [label_audit.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/label_audit.csv) and [controls_das_correlations.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_das_correlations.csv):

| Feature | Missing Count | 1-Feat Alert ROC-AUC (5-Fold GKF) | 1-Feat `log1p(FW)` $R^2$ | Pearson $r$ with `DAS` | Spearman $\rho$ with `DAS` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rad_7d_mean` | 0 | $0.803 \pm 0.097$ | $0.780 \pm 0.031$ | `0.466` | `0.631` |
| `density` | 0 | $0.791 \pm 0.091$ | $0.983 \pm 0.007$ | `-0.665` | `-0.955` |
| `cum_par` | 0 | $0.775 \pm 0.072$ | $0.965 \pm 0.021$ | `0.906` | `0.916` |
| `DAS` | 0 | $0.771 \pm 0.097$ | $0.980 \pm 0.011$ | `1.000` | `1.000` |
| `n_leaves` | 0 | $0.767 \pm 0.053$ | $0.976 \pm 0.011$ | `0.798` | `0.930` |
| `rad_cum_sum` | 0 | $0.760 \pm 0.083$ | $0.963 \pm 0.016$ | `0.906` | `0.902` |
| `tair_7d_std` | 0 | $0.730 \pm 0.113$ | $0.695 \pm 0.045$ | — | — |
| `plant_height` | 69 | $0.729 \pm 0.091$ | $0.841 \pm 0.062$ | — | — |
| `co2_7d_mean` | 0 | $0.717 \pm 0.183$ | $0.519 \pm 0.817$ | — | — |
| `vpd_7d_mean` | 0 | $0.476 \pm 0.178$ | $0.462 \pm 0.368$ | — | — |

Cumulative radiation features (`cum_par` Spearman $\rho=0.916$; `rad_cum_sum` $\rho=0.902$) act strongly as monotonic proxies for plant age `DAS`.

---

## 3. Experimental Setup

Main multi-seed sweeps (`python3 -u main.py --medium`, **$105.81\text{ s}$**, [hardware_info.json](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/hardware_info.json)), additive control runs (`python3 -u main.py --controls`, **$136.11\text{ s}$**, [controls_hardware_info.json](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_hardware_info.json)), and 7-chamber LOCO robustness sweeps (`python3 -u main.py --loco-sweeps`, **$123.56\text{ s}$**, [loco_sweep_hardware_info.json](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/loco_sweep_hardware_info.json)) ran on an Apple Silicon ARM CPU (`macOS 15.6.1`, `Python 3.13.4`, `PyTorch 2.15.0`). Every model family received an equal 6-configuration hyperparameter budget tuned via 3-fold chamber `GroupKFold` CV strictly inside training chambers ([tuning_cv.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/tuning_cv.csv)), with preprocessors and label thresholds fit on training chambers only. Rankings between models are claimed **only when chamber-level 95% bootstrap CIs do not overlap**.

---

## 4. Empirical Results (Chamber-Level Evaluation and Controls)

### 4.1 Leave-One-Chamber-Out Regression vs. `DAS`-Only Baseline
From [controls_chamber_bootstrap_reg.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_chamber_bootstrap_reg.csv), [controls_loco_regression.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_loco_regression.csv), and [controls_rf_vs_das.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_rf_vs_das.csv) ($N=7$ chambers):

| Model | $\log(1+\text{FW})$ $R^2$ [Chamber 95% CI] | Raw $\text{FW}$ RMSE ($\text{g}$) | Raw $\text{FW}$ MAE ($\text{g}$) | Raw $\text{FW}$ $R^2$ [Chamber 95% CI] | Direct Residual $R^2$ over `DAS` | $R^2_{\text{resid}}$ (`1 - MSE/Var(r)`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`das_only_gbr` (Baseline)** | $0.973 \pm 0.023$ `[0.955, 0.986]` | $86.86 \pm 23.45$ | $48.94 \pm 15.87$ | $0.695 \pm 0.170$ `[0.567, 0.804]` | `0.000` | `0.000` |
| **PyTorch MLP** | $0.928 \pm 0.160$ `[0.805, 0.992]` | **$59.95 \pm 22.37$** | **$33.40 \pm 12.58$** | **$0.847 \pm 0.088$** `[0.786, 0.907]` | $-0.354 \pm 0.682$ `[-0.893, 0.041]` | $-1.157 \pm 3.107$ |
| **Random Forest** | **$0.980 \pm 0.013$** `[0.970, 0.988]` | $71.20 \pm 17.81$ | $39.72 \pm 10.52$ | $0.781 \pm 0.153$ `[0.660, 0.864]` | $-0.207 \pm 0.457$ `[-0.553, 0.089]` | $-0.361 \pm 0.752$ |
| **HistGB** | $0.977 \pm 0.010$ `[0.970, 0.983]` | $74.09 \pm 18.96$ | $39.72 \pm 9.42$ | $0.773 \pm 0.113$ `[0.695, 0.848]` | $-0.235 \pm 0.448$ `[-0.576, 0.066]` | $-0.764 \pm 1.096$ |
| **Ridge** | $0.669 \pm 0.493$ `[0.309, 0.939]` | $365.87 \pm 537.10$ | $201.26 \pm 300.24$ | $-17.006 \pm 43.269$ `[-50.058, 0.653]` | $-0.226 \pm 0.511$ `[-0.616, 0.078]` | $-22.433 \pm 40.170$ |

- **Does RF beat the `DAS`-only baseline?** In paired chamber-by-chamber bootstrap comparisons ([controls_rf_vs_das.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_rf_vs_das.csv)), `RF - DAS_only` on $\log(1+\text{FW})$ $R^2$ is **`+0.007 ± 0.015`** (`chamber 95% CI: [-0.004, +0.018]`, **within noise** because `DAS` alone already captures $0.973$ of log-scale exponential growth). On raw gram-scale **$\text{FW}$ $R^2$**, however, `RF` improves over `das_only_gbr` by **`+0.086 ± 0.083`** (`chamber 95% CI: [+0.023, +0.141]`, strictly above zero!), reducing mean RMSE from $86.86\text{ g}$ to $71.20\text{ g}$ (and `MLP` reaches `0.847` gram-scale $R^2$, RMSE $59.95\text{ g}$).
- **Per-Chamber Residual $R^2$ (`controls_loco_regression.csv`):** Predicting the pure stage residual $r_i = \log(1+\text{FW}_i) - \hat{\mu}_{\text{DAS}}$ across unseen chambers produces negative mean `direct_resid_r2` (`RF`: $-0.207$, `[-0.553, +0.089]`), succeeding on `Exp2022_2219_697` (`+0.319`) and `Exp2021_3225_697` (`+0.188`) while failing on `Exp2022_2724_348` (`-1.064`). *Hypothesis:* Slight chamber-wide bias in predicted biomass is negligible relative to the full growth curve ($R^2 = 0.980$), yet larger than within-stage variance on certain chambers.

![LOCO Regression Parity](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_loco_parity.png)
*Figure 1: Leave-One-Chamber-Out (LOCO) predicted vs. actual fresh whole-plant biomass $\text{FW}$ ($\text{g/plant}$) pooled across all 7 held-out chambers ($N=465$ samples), showing chamber-level mean $\pm$ std $R^2$ (`RF`: $0.781 \pm 0.153$, `PyTorch MLP`: $0.847 \pm 0.088$, `HistGB`: $0.773 \pm 0.113$).*

### 4.2 Leave-One-Chamber-Out Classification and Single-Feature / `DAS`-Only Controls
From [controls_chamber_bootstrap_cls.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_chamber_bootstrap_cls.csv), [controls_loco_classification.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_loco_classification.csv), and [controls_single_feature_das_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_single_feature_das_summary.csv) ($N=7$ independent chambers):

| Model / Control | ROC-AUC Mean ± Std | Chamber 95% CI | Macro-F1 Mean ± Std | Chamber 95% CI | Balanced Acc. [Chamber CI] | ECE [Chamber CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | $0.769 \pm 0.174$ | `[0.633, 0.885]` | $0.606 \pm 0.188$ | `[0.469, 0.735]` | $0.679 \pm 0.154$ `[0.559, 0.774]` | $0.251 \pm 0.115$ `[0.177, 0.338]` |
| **MLP + Mask** | $0.764 \pm 0.180$ | `[0.633, 0.880]` | **$0.610 \pm 0.191$** | `[0.479, 0.741]` | **$0.692 \pm 0.164$** `[0.570, 0.799]` | **$0.224 \pm 0.108$** `[0.152, 0.305]` |
| **PyTorch MLP** | $0.760 \pm 0.175$ | `[0.632, 0.874]` | $0.606 \pm 0.185$ | `[0.481, 0.737]` | $0.655 \pm 0.175$ `[0.532, 0.777]` | $0.231 \pm 0.119$ `[0.153, 0.319]` |
| **HistGB** | $0.746 \pm 0.137$ | `[0.647, 0.841]` | $0.609 \pm 0.159$ | `[0.500, 0.720]` | $0.629 \pm 0.151$ `[0.523, 0.733]` | $0.254 \pm 0.092$ `[0.193, 0.324]` |
| **Logistic Reg.** | $0.617 \pm 0.222$ | `[0.465, 0.768]` | $0.477 \pm 0.121$ | `[0.394, 0.559]` | $0.539 \pm 0.150$ `[0.436, 0.636]` | $0.289 \pm 0.095$ `[0.229, 0.357]` |
| *Control: `das_only_knn_cls`* | $0.733 \pm 0.185$ | `[0.587, 0.848]` | $0.531 \pm 0.185$ | `[0.416, 0.675]` | $0.568 \pm 0.165$ `[0.454, 0.688]` | — |
| *Control: `val_selected_1feat`* | $0.699 \pm 0.158$ | `[0.585, 0.812]` | $0.445 \pm 0.169$ | `[0.341, 0.569]` | $0.536 \pm 0.090$ `[0.500, 0.605]` | — |
| *Control: `das_only_dt_cls`* | $0.664 \pm 0.163$ | `[0.555, 0.779]` | $0.388 \pm 0.101$ | `[0.319, 0.453]` | $0.500 \pm 0.000$ `[0.500, 0.500]` | — |

Per-chamber breakdown ([controls_loco_classification.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_loco_classification.csv)) reveals extreme chamber-to-chamber heterogeneity:
- High-deficit 2021 chambers score strongly (`Exp2021_1815_488`, 66.1% deficit: `MLP+Mask` AUC $= 0.955$, `RF` $= 0.887$; `Exp2021_3225_348`, 67.8% deficit: `MLP` $= 0.951$, `HistGB` $= 0.924$), and `Exp2022_2219_348` (`RF` $= 0.950$).
- Conversely, `Exp2022_2724_348` (13.9% deficit) drops near chance (`RF` AUC $= 0.471$, `MLP` $= 0.506$), and `Exp2022_2724_697` has only $2.8\%$ positives ($2/72$ samples).
- **Revised Statistical Conclusion (replacing earlier 5-seed claims):** Under true 7-chamber cluster bootstrap CIs, **every active multi-feature classifier overlaps with every other model AND overlaps with both `das_only_knn_cls` (`[0.587, 0.848]`) and `val_selected_1feat` (`[0.585, 0.812]`) on ROC-AUC and Macro-F1**. Only `HistGB` Macro-F1 (`[0.500, 0.720]`) strictly exceeds `das_only_dt_cls` (`[0.319, 0.453]`). Meanwhile, `--medium` 5-seed controls (`shuffled_label_control`: `0.535 [0.362, 0.688]` ROC-AUC; `majority_baseline`: `0.375` Macro-F1) verify non-random learning relative to chance ([clean_classification_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/clean_classification_summary.csv)).

![Confusion Matrices](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_confusion_matrices.png)
*Figure 2: Seed-42 held-out confusion matrices across the 5 classifiers (`--medium` cache, $N=131$ test plants).*

![LOCO ROC and PR Curves](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_loco_roc_pr.png)
*Figure 3: Leave-One-Chamber-Out (LOCO) ROC and Precision-Recall curves pooled across all 7 independent chambers ($N=465$ out-of-chamber samples), with chamber mean $\pm$ std ROC-AUC and PR-AUC reported in the legend.*

![Reliability Diagram](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_reliability_calibration.png)
*Figure 4: Seed-42 reliability curves (`--medium` cache). Across 7 LOCO chambers, uncalibrated ECE CIs overlap across all 5 families (`0.224–0.289`).*

---

### 4.3 Cumulative-Feature Check and Label Sensitivity
From [controls_cumulative_ablation_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_cumulative_ablation_summary.csv) and [controls_label_sensitivity_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_label_sensitivity_summary.csv) ($N=7$ LOCO chambers):

- **Removing Cumulative Features (`cum_par`, `rad_cum_sum`):** Keeping only trailing 7-day sensor measurements (`no_cumulative_16`) preserves Random Forest performance essentially unchanged (`ROC-AUC`: `0.769 [0.633, 0.885]` $\to$ `0.763 [0.654, 0.858]`; `Macro-F1`: `0.606` $\to$ `0.620`; `log_r2`: `0.980` $\to$ `0.980`). For PyTorch MLP, `ROC-AUC` shifts slightly (`0.760` $\to$ `0.728`, overlapping CIs) while `log_r2` improves (`0.928` $\to$ `0.963`). Dropping `DAS` in addition (`no_das_no_cumulative_15`) leaves `RF` at `0.750` AUC / `0.978` `log_r2` and `MLP` at `0.780` AUC / `0.910` `log_r2` because `density` ($\rho=-0.955$) and `n_leaves` ($\rho=0.930$) remain correlated with growth stage. Because `cum_par` and `rad_cum_sum` correlate at $\rho \ge 0.902$ with `DAS` yet add zero `log_r2` gain on `RF`, **cumulative radiation variables primarily act as age (`DAS`) proxies rather than unique cumulative stress signals**.
- **Label Cutoff Sensitivity (20th, 30th, 40th percentile):** Across 7 LOCO chambers:
  - **20th pct (`pos_rate = 0.262`):** `RF` AUC $= 0.827$ `[0.743, 0.908]`, `MLP` $= 0.796$ `[0.661, 0.913]`, `HistGB` $= 0.760$ `[0.621, 0.889]`, `LogReg` $= 0.658$ `[0.488, 0.817]`.
  - **30th pct (`pos_rate = 0.330`):** `RF` AUC $= 0.769$ `[0.633, 0.885]`, `MLP+Mask` $= 0.764$ `[0.633, 0.880]`, `MLP` $= 0.760$ `[0.632, 0.874]`.
  - **40th pct (`pos_rate = 0.386`):** `RF` AUC $= 0.765$ `[0.644, 0.869]`, `MLP` $= 0.732$ `[0.614, 0.847]`, `HistGB` $= 0.725$ `[0.593, 0.832]`.
  Qualitative model behavior persists across cutoffs (`RF` and `MLP` lead point-wise over `LogReg`, all CIs overlapping), and raw `FW` regression remains threshold-free (`log_r2 = 0.980`).

---

### 4.4 Robustness to Missing Data, Imputation, Noise, and Ablations (LOCO, 7 Chambers)
From [loco_missingness_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/loco_missingness_summary.csv), [loco_noise_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/loco_noise_summary.csv), [loco_imputation_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/loco_imputation_summary.csv), and [loco_ablations_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/loco_ablations_summary.csv) evaluated strictly under Leave-One-Chamber-Out across all **7 chambers** for `RF`, `HistGB`, `PyTorch MLP`, and `MLP + Mask` (`2,000` chamber-cluster bootstrap resamples):

| Condition (7-Chamber LOCO) | HistGB ROC-AUC [Chamber 95% CI] | PyTorch MLP ROC-AUC [Chamber 95% CI] | MLP + Mask ROC-AUC [Chamber 95% CI] | Random Forest ROC-AUC [Chamber 95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Clean (0% missing)** | $0.753 \pm 0.141$ `[0.651, 0.851]` | $0.760 \pm 0.175$ `[0.632, 0.874]` | $0.787 \pm 0.138$ `[0.683, 0.872]` | $0.769 \pm 0.174$ `[0.633, 0.885]` |
| **MCAR 40%** | $0.718 \pm 0.084$ `[0.664, 0.776]` | $0.703 \pm 0.110$ `[0.624, 0.777]` | $0.754 \pm 0.146$ `[0.642, 0.849]` | $0.785 \pm 0.108$ `[0.707, 0.858]` |
| **MAR 40%** | $0.697 \pm 0.120$ `[0.609, 0.768]` | $0.694 \pm 0.177$ `[0.577, 0.816]` | $0.738 \pm 0.139$ `[0.638, 0.830]` | $0.772 \pm 0.139$ `[0.674, 0.860]` |
| **MNAR 40%** | $0.730 \pm 0.095$ `[0.662, 0.796]` | $0.680 \pm 0.118$ `[0.602, 0.766]` | $0.717 \pm 0.091$ `[0.650, 0.777]` | $0.774 \pm 0.144$ `[0.669, 0.873]` |
| **Block Drop 40%** | $0.769 \pm 0.169$ `[0.642, 0.869]` | $0.695 \pm 0.178$ `[0.567, 0.815]` | $0.730 \pm 0.206$ `[0.580, 0.863]` | $0.775 \pm 0.173$ `[0.638, 0.874]` |
| **Sensor Fail 40%** | $0.783 \pm 0.143$ `[0.687, 0.878]` | $0.704 \pm 0.176$ `[0.589, 0.826]` | $0.730 \pm 0.152$ `[0.621, 0.832]` | $0.809 \pm 0.113$ `[0.728, 0.881]` |
| **Gaussian Noise ($\sigma=1.0$)** | $0.577 \pm 0.080$ `[0.524, 0.634]` | $0.718 \pm 0.151$ `[0.613, 0.820]` | $0.718 \pm 0.092$ `[0.656, 0.784]` | $0.614 \pm 0.073$ `[0.563, 0.665]` |
| **Gaussian Noise ($\sigma=1.5$)** | $0.607 \pm 0.115$ `[0.526, 0.685]` | $0.664 \pm 0.076$ `[0.610, 0.714]` | $0.671 \pm 0.107$ `[0.596, 0.742]` | $0.634 \pm 0.129$ `[0.553, 0.723]` |
| **Drift Fault ($4\sigma$)** | $0.743 \pm 0.075$ `[0.693, 0.794]` | $0.768 \pm 0.167$ `[0.653, 0.880]` | $0.756 \pm 0.132$ `[0.655, 0.843]` | $0.765 \pm 0.100$ `[0.694, 0.829]` |
| **Stuck-at Fault (50% rows)** | $0.752 \pm 0.142$ `[0.650, 0.852]` | $0.731 \pm 0.201$ `[0.581, 0.860]` | $0.756 \pm 0.173$ `[0.625, 0.860]` | $0.763 \pm 0.173$ `[0.630, 0.878]` |

- **Missingness & Imputation (`loco_missingness_summary.csv`, `loco_imputation_summary.csv`):** Across all `4` model families and `5` mechanisms up to $40\%$ missingness, every 95% chamber CI overlaps cleanly (`within noise`). At $20\%$ missingness, `KNN` imputation reaches higher point estimates (`20% MCAR`: `MLP` $0.767$ `[0.668, 0.849]`, `RF` $0.761$ `[0.689, 0.843]` vs `median` `MLP` $0.693$ `[0.601, 0.785]` and `RF` $0.733$ `[0.633, 0.836]`; `20% MNAR`: `RF KNN` $0.778$ `[0.691, 0.861]` vs `RF median` $0.742$ `[0.634, 0.849]`, `HistGB native_nan` $0.739$ `[0.644, 0.826]`, `MLP+Mask mask_zero` $0.737$ `[0.638, 0.809]`), **but all chamber CIs overlap across imputers and models (`within noise`)**.
- **Noise & Faults (`loco_noise_summary.csv`):** At $\sigma=1.0$, `HistGB` (`0.577` `[0.524, 0.634]`) drops cleanly below its clean baseline (`0.753` `[0.651, 0.851]`) and below `MLP+Mask` (`0.718` `[0.656, 0.784]`) with non-overlapping CIs; at $\sigma=1.5$, differences across all four models overlap **within noise** (`0.607–0.671`). Drift ($2\sigma, 4\sigma$) and `stuck_50pct` differences are also **within noise**.
- **LOCO Ablations (`loco_ablations_summary.csv`):** Under true 7-chamber LOCO, **all feature-group, class-weight, and mask-indicator ablations overlap within noise**: `drop_radiation` lowers `RF` point-wise (`0.769` `[0.633, 0.885]` $\to$ `0.708` `[0.575, 0.828]`, `HistGB` $0.753 \to 0.645$ `[0.547, 0.750]`), `drop_canopy` lowers `MLP` (`0.760` $\to$ `0.698` `[0.576, 0.812]`), `drop_climate` leaves `RF` at $0.756$ `[0.645, 0.863]` and lowers `MLP` to $0.691$ `[0.587, 0.798]` (note: the `--medium` `drop_climate` AUC bump disappears under LOCO), `no_class_weight` trims `RF` Macro-F1 (`0.606` `[0.469, 0.735]` $\to$ `0.556` `[0.417, 0.694]`), and `with_mask_indicator_mnar20` (`0.766` `[0.674, 0.852]`) edges `no_mask_indicator_mnar20` (`0.734` `[0.647, 0.812]`), **all within noise**.

![LOCO Missingness Mechanisms](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_loco_missingness.png)
*Figure 5: Leave-One-Chamber-Out (LOCO) test ROC-AUC vs. missingness rate across 5 mechanisms over all 7 chambers (`RF`, `HistGB`, `PyTorch MLP`, `MLP + Mask`), with 95% chamber-cluster bootstrap error bars.*

![Noise and Faults](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_noise_faults.png)
*Figure 6: Robustness to Gaussian sensor noise, drift, and stuck-at faults (`--medium`, 5 chamber splits; see `loco_noise_summary.csv` for 7-chamber LOCO CIs).*

![Imputation Comparison](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_imputation_comparison.png)
*Figure 7: Imputation comparison at $20\%$ MCAR and $20\%$ MNAR (`--medium`; all LOCO 7-chamber imputation CIs overlap within noise in `loco_imputation_summary.csv`).*

![Ablations](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_ablations.png)
*Figure 8: Ablations over feature groups, class weighting, and mask indicator (`--medium`; all LOCO 7-chamber ablation CIs overlap within noise in `loco_ablations_summary.csv`).*

![Permutation Importance](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_permutation_importance.png)
*Figure 9: Held-out permutation importance for Random Forest (`--medium`).*

---

### 4.5 Year Transfer and Systematic Inversion Diagnosis
From [controls_year_transfer.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_year_transfer.csv) and [generalization.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/generalization.csv):

| Transfer Direction | Ablation | Model | Train/Test $N$ | Test True Pos. | ROC-AUC | `1 - AUC` | Systematic Inversion? | Macro-F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2021 -> 2022` (all train)** | `full_18` | `rf` | `118 / 288` | `0.205` | `0.212` | `0.788` | **True** | `0.269` |
| **`2021 -> 2022` (all train)** | `full_18` | `mlp` | `118 / 288` | `0.205` | `0.200` | `0.800` | **True** | `0.220` |
| **`2021 -> 2022` (all train)** | `drop_density` | `rf` | `118 / 288` | `0.205` | `0.215` | `0.785` | **True** | `0.221` |
| **`2021 -> 2022` (all train)** | `drop_radiation` | `rf` | `118 / 288` | `0.205` | `0.208` | `0.792` | **True** | `0.249` |
| **`2021 -> 2022` (all train)** | `drop_density_and_radiation` | `rf` | `118 / 288` | `0.205` | `0.215` | `0.785` | **True** | `0.247` |
| **`2021 -> 2022` (all train)** | `drop_climate` | `rf` | `118 / 288` | `0.205` | `0.244` | `0.756` | **True** | `0.223` |
| **`2022 -> 2021` (all train)** | `full_18` | `rf` | `216 / 177` | `0.469` | **`0.894`** | `0.106` | False | `0.560` |
| **`2022 -> 2021` (all train)** | `full_18` | `mlp` | `216 / 177` | `0.469` | **`0.874`** | `0.126` | False | `0.565` |
| **`2022 -> 2021` (all train)** | `drop_climate` | `mlp` | `216 / 177` | `0.469` | **`0.928`** | `0.072` | False | `0.744` |

- **Systematic Inversion (`ROC-AUC < 0.5`):** `2021 -> 2022` exhibits severe **systematic inversion** (`ROC-AUC = 0.190–0.212`, i.e., `1 - AUC = 0.788–0.810`, predicting `52.1%–66.7%` alerts on a `20.5%` positive test year). Crucially, ablating `density`, `radiation`, `density + radiation`, or `climate` **fails to eliminate the inversion** (`AUC = 0.184–0.244`, all `systematic_inversion = True`). Thus, the hypothesis that light/density confounding with `DAS` solely caused the inversion is **not supported by the ablation**; residual year-level shifts across only `2` 2021 training chambers invert predictions across all feature subsets (*exact causal mechanism remains a hypothesis*). Conversely, `2022 -> 2021` succeeds strongly (`RF` $0.894$, `MLP` $0.874$; `0.928` with `drop_climate`).

![Generalization](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_generalization.png)
*Figure 10: Cross-year, cross-cultivar, and clean-to-corrupted generalization (`--medium`).*

---

### 4.6 Decision Support: Calibration, Cost Baselines, and Quality Gate Controls
From [controls_cost_calibrated_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_cost_calibrated_summary.csv) and [controls_threshold_stability_summary.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_threshold_stability_summary.csv) ($N=7$ LOCO chambers, $C_{\text{FP}} = 1.0$):

| Cost Ratio ($C_{\text{FN}}/C_{\text{FP}}$) | `always_alert` Cost [Chamber CI] | `never_alert` Cost [Chamber CI] | RF `default_0.5` Cost | RF `uncal` (`tau_theory`) | RF `platt_val` (`tau_theory`) | RF `isotonic_val` (`tau_theory`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** ($\tau_{\text{th}}=0.500$) | `0.670` `[0.491, 0.834]` | `0.330` `[0.166, 0.509]` | `0.333` `[0.230, 0.452]` | `0.333` `[0.230, 0.452]` | **`0.226`** `[0.156, 0.316]` | `0.285` `[0.166, 0.433]` |
| **`2`** ($\tau_{\text{th}}=0.333$) | `0.670` `[0.491, 0.834]` | `0.659` `[0.332, 1.017]` | `0.450` `[0.367, 0.550]` | **`0.326`** `[0.210, 0.440]` | `0.369` `[0.267, 0.481]` | `0.343` `[0.218, 0.473]` |
| **`5`** ($\tau_{\text{th}}=0.167$) | `0.670` `[0.491, 0.834]` | `1.648` `[0.829, 2.543]` | `0.801` `[0.637, 0.947]` | `0.463` `[0.360, 0.578]` | `0.469` `[0.323, 0.606]` | **`0.448`** `[0.304, 0.581]` |
| **`10`** ($\tau_{\text{th}}=0.091$) | `0.670` `[0.491, 0.834]` | `3.297` `[1.659, 5.086]` | `1.387` `[0.994, 1.747]` | **`0.481`** `[0.386, 0.586]` | `0.612` `[0.345, 0.964]` | `0.549` `[0.412, 0.701]` |
| **`20`** ($\tau_{\text{th}}=0.048$) | `0.670` `[0.491, 0.834]` | `6.593` `[3.317, 10.171]` | `2.559` `[1.678, 3.386]` | `0.522` `[0.404, 0.659]` | **`0.498`** `[0.358, 0.646]` | `0.729` `[0.415, 1.128]` |

- **Crossover Ratio vs. `never_alert` & `always_alert`:** Point-wise, `RF uncal (tau_theory)` starts beating `never_alert` at **$C_{\text{FN}}/C_{\text{FP}} = 2$** (`0.326` vs. `0.659`, though 95% CIs `[0.210, 0.440]` and `[0.332, 1.017]` still overlap within noise) and achieves **strictly non-overlapping improvement over both `never_alert` (`1.648 [0.829, 2.543]`) and `default_0.5` (`0.801 [0.637, 0.947]`) starting at $C_{\text{FN}}/C_{\text{FP}} = 5$** (`RF uncal`: `0.463 [0.360, 0.578]`; `RF isotonic_val`: `0.448 [0.304, 0.581]`). Against `always_alert` (`0.670 [0.491, 0.834]`), `RF` yields lower mean cost at ratios `2–20`, with overlapping CIs (`within noise`). Validation-fit calibration improves ECE point estimates (`RF`: `0.251` $\to$ `0.205` isotonic / `0.224` Platt; `MLP`: `0.231` $\to$ `0.147` isotonic / `0.186` Platt), while `tau_val` fluctuates widely across single validation chambers (`RF` at $C_{\text{FN}}=10$: `0.275 ± 0.168 [0.154, 0.393]` vs. theoretical `0.091`; *hypothesis:* single-chamber validation base-rate shifts destabilize empirical threshold search).

**Quality Gate Sensitivity (`controls_quality_gate_chambers.csv`, `controls_quality_gate_summary.csv`, `controls_quality_gate_sweep.csv`):**
- **Per-chamber clean FPR:** `0.000` on 5 of 7 chambers (`Exp2021_3225_348`, `Exp2021_3225_697`, `Exp2022_2219_697`, `Exp2022_2724_348`, `Exp2022_2724_697`), `0.083` on `Exp2022_2219_348` (`stuck`), and `0.390` on `Exp2021_1815_488` (`drift`); LOCO mean clean FPR = **`0.068 ± 0.145 [0.000, 0.179]`**.
- **Fault detection by type and severity:** `out_of_range`: **`1.000 ± 0.000`**; `stuck_10pct` / `25pct`: **`0.857 ± 0.378`**, `stuck_50pct`: **`1.000 ± 0.000`**; `block_missing`: `20%` $\to$ **`0.300 ± 0.181`**, `40%` $\to$ **`0.768 ± 0.103`**, `60%` $\to$ **`0.855 ± 0.061`**; `drift`: `1.5–2.0 std` $\to$ **`0.047`**, `3.0 std` $\to$ **`0.060`**, `4.0 std` $\to$ **`0.124`**, `6.0 std` $\to$ **`0.533 ± 0.154`**.
- **Threshold trade-off (train/val chosen):** Sweeping `drift_z_thresh` from `2.5` to `6.0` trades `test_drift3_tpr` (`0.479` $\to$ `0.047`) against `test_clean_fpr` (`0.279` $\to$ `0.068`). Selecting `drift_z_thresh` strictly on validation (`val_chosen_thresh` $\in \{2.5, 3.0, 3.5\}$, [controls_quality_gate_val_selected.csv](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/controls_quality_gate_val_selected.csv)) boosts test `drift_3.0std` detection up to `0.711` on `Exp2021_3225_348` while raising `test_clean_fpr` to `0.492` on `Exp2021_1815_488`.

![LOCO Cost vs Ratio](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_loco_cost_vs_ratio.png)
*Figure 11: Leave-One-Chamber-Out (LOCO) mean test cost per sample over $C_{\text{FN}}/C_{\text{FP}} \in \{1, 2, 5, 10, 20\}$ across all 7 chambers, comparing `RF` (`tau_theory` uncalibrated and Platt-calibrated) with `always-alert` and `never-alert` baselines (`95%` chamber CIs).*

![LOCO Quality Gate](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_loco_quality_gate.png)
*Figure 12: Leave-One-Chamber-Out (LOCO) sensor quality-gate clean false-alarm rate vs. fault detection rate by fault type and severity across all 7 chambers (`95%` chamber CIs).*

![Coverage vs Accuracy](file:///Users/satyanarayanpandey/Desktop/neural_project/section6_agriculture/results/plot_coverage_accuracy.png)
*Figure 13: Coverage vs. selective accuracy (`--medium`, 5 chamber splits), reaching $>95\%$ selective accuracy at $25\%$–$30\%$ coverage.*

---

## 5. Critical Analysis and Limitations

1. **Multi-Sensor Models vs. `DAS`-Only Controls:** On continuous biomass regression, Random Forest (`fw_g_r2 = 0.781`) beats the `DAS`-only baseline (`0.695`) with a positive chamber-level difference (`+0.086`, CI `[+0.023, +0.141]`), whereas `log_r2` differences (`+0.007`, CI `[-0.004, +0.018]`) and derived binary `low_growth_alert` AUCs (`[0.633, 0.885]` vs `das_only_knn_cls` `[0.587, 0.848]`) overlap across 7 chambers. *Hypothesis:* Multi-sensor climate/light signals improve gram-scale biomass accuracy at mature stages (`Exp`), while stage-residual classification suffers from chamber-to-chamber baseline shifts across only 7 chambers.
2. **Study Limitations:** Only **7 independent chambers** ($N=465$ samples) from one vertical-farm tomato dataset; `5`-seed splits share chambers; `low_growth_alert` is a derived stage-residual target rather than an external field stress label; `cum_par`/`rad_cum_sum` correlate at $\rho \ge 0.902$ with `DAS`; CPU-only small-batch evaluation without field deployment.

---

## 6. Conclusion

Across **7 independent chambers** (Leave-One-Chamber-Out), multi-sensor indoor telemetry predicts fresh tomato biomass accurately (`RF log_r2 = 0.980 ± 0.013`, raw `FW R² = 0.781 ± 0.153`, while `PyTorch MLP` reaches `FW R² = 0.847 ± 0.088`). Crucially, **classification gains on the derived `low_growth_alert` task over the `DAS`-only baseline (`RF` `0.769 [0.633, 0.885]` vs. `das_only_knn_cls` `0.733 [0.587, 0.848]`) and across missingness, imputation, noise, and ablation sweeps are within noise under 7-chamber cluster-level CIs; the gram-scale regression gain (`RF - DAS = +0.086`, chamber CI `[+0.023, +0.141]`) is the only clear improvement over `DAS` alone**. In decision support, Bayes thresholding (`tau_theory`) paired with quality gating cleanly cuts high-penalty costs relative to `never_alert` starting at $C_{\text{FN}}/C_{\text{FP}} = 5$ (`0.463 [0.360, 0.578]` vs. `1.648 [0.829, 2.543]`) and catches `100%` of out-of-range and `50%`-stuck faults, while `2021 -> 2022` systematic year inversion (`ROC-AUC ~ 0.19–0.21`) persists across ablations and shows the need for multi-year, multi-chamber training coverage.

# Datasets, Data Provenance, and Licenses — NPS_Assignment

All large downloaded raw datasets and cache directories (`FashionMNIST/`, `Data_dwarftomato.7z`, `__pycache__/`, virtual environments) are excluded from the submission archive so the package remains lightweight and reproducible from clean caches. Every dataset is either procedurally generated deterministically, bundled in `scikit-learn`, or downloaded automatically from verified public sources upon running the section scripts.

---

## 1. Datasets Used Across Sections I.4 – VI.4

| Section | Dataset Name | Authors / Source | URL / Identifier | Licence | Empty-Cache Auto-Download Mechanism & Network Need | Size / Structure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **I.4** (`section1_compression`), **II.4** (`section2_residual`), **V.4** (`section5_explainability`) | **Fashion-MNIST** | H. Xiao, K. Rasul, R. Vollgraf (Zalando Research, 2017) | https://github.com/zalandoresearch/fashion-mnist (`arXiv:1708.07747`) | **MIT License** | Automatic via `torchvision.datasets.FashionMNIST(root=data_dir, download=True)` on first `--quick`/`--medium`/`--full` run. **Requires internet once.** (Unit tests in Sec 1, 2, 5 do not download.) | 60,000 train + 10,000 test `28×28` grayscale images across 10 classes (~81.9 MB unpacked cache). Subsets vary by section/mode. |
| **II.4** (`section2_residual`) | **Two-Spirals (Synthetic)** | Procedurally generated in `experiments.py` (`make_two_spirals`) | Synthetic (`numpy.random.default_rng`) | Self-authored (assignment code) | Procedurally generated in memory; **no internet required**. | 2-turn intertwined spirals in $\mathbb{R}^2$ (`n=2400` total, 70/30 stratified split, `noise=0.20`). |
| **III.4** (`section3_rl`) | **Custom Non-Stationary `8×8` GridWorld** | Procedurally constructed in `env.py` (`GridWorld`, `build_scenario_env`) | Synthetic custom MDP | Self-authored (assignment code) | Procedurally simulated in memory; **no internet required**. | 64 discrete states, 4 cardinal actions, 5 change schedules + 3 generalization layouts. |
| **IV.4** (`section4_attention`) | **Synthetic Gaussian / Structured Sinusoidal Tensors & Synthetic Retrieval Task** | Procedurally generated in `benchmark.py` and `analysis.py` | Synthetic (`torch.randn` / sinusoidal phase shifts / planted keys) | Self-authored (assignment code) | Procedurally generated in memory; **no internet required**. | Sequences `n in [128..4096]`, dims `d in [64..512]`; associative key-value retrieval (`n in [16..512]`, 4 classes). |
| **V.4** (`section5_explainability`) | **UCI Breast Cancer Wisconsin (Diagnostic)** | W. N. Street, W. H. Wolberg, O. L. Mangasarian (1993) / UCI ML Repository via `scikit-learn` | `sklearn.datasets.load_breast_cancer()` (UCI ID: 17) | **CC BY 4.0** (UCI) / **BSD-3-Clause** (scikit-learn) | Bundled directly inside `scikit-learn`; **no internet required**. | 569 samples, 30 numeric nuclear morphology features, binary malignant/benign target. |
| **VI.4** (`section6_agriculture`) | **Dwarf tomato trials in a research vertical farm facility: climate, yield and crop related data** | I. Righini, M. Karpe, & L. F. M. Marcelis (Wageningen University & Research) | Record: https://data.4tu.nl/datasets/1ab846cb-c590-4220-9da7-f17e2217f96c/1 <br> Archive: https://data.4tu.nl/file/1ab846cb-c590-4220-9da7-f17e2217f96c/ae37215d-71cf-480e-b1ea-6590d042db81 <br> **DOI:** `10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1` | **CC BY 4.0** | Automatic via `data.py::ensure_dataset_extracted()` (`urllib.request` + macOS `tar -xf` / `bsdtar` for `.7z` extraction) into `data/raw/` and `data/tomato_sensor_merged.csv`. **Requires internet once (both `test_agri.py` and `main.py`).** | 465 destructive plant samples across 14 cultivar trials (`Red` F12414, `Orange` F13469B) inside 7 independent chambers (2021–2022), aligned with 40,044 non-header `IndoorClimate` rows (`20,022` unique chamber-hours). |

---

## 2. Rejected Public Candidate Datasets Audited in Section VI.4

During Section VI.4 label provenance auditing (before selecting the Wageningen WUR dataset), five candidate public datasets were audited and rejected:
1. **Kaggle `plant_health_data.csv`:** Documented as synthetic/simulated biosensor readings rather than real physical plant measurements.
2. **GitHub `plant_vase1`:** Imbalanced/degenerate irrigation target (`100%` negative `irrgation` labels).
3. **UCI `1186` (*Paddy*):** Severe feature-level duplication (`2,378 / 2,789` repeated feature tuples).
4. **Zenodo `18891490` (*Olive*):** Static SoilGrids covariates + single weather station yielding negative cross-site predictive signal (`R² = -0.245`).
5. **Zenodo `3885844` (*Cocoa*):** Post-outcome sensor missingness (`78.8%` vs `0.4%`) directly leaking plant mortality (`alive = 0`).

---

## 3. Software & Library Licences

All external dependencies listed in `requirements.txt` are open-source packages installed via `python3 -m pip install -r requirements.txt`:
- **PyTorch / TorchVision (`BSD-3-Clause`)**
- **NumPy / Pandas / SciPy / Scikit-Learn / Captum (`BSD-3-Clause`)**
- **Matplotlib (`PSF / Matplotlib License`)**
- **Pillow (`HPND / MIT-CMU`)**
- **SHAP (`MIT License`)**
- **LIME (`BSD-2-Clause`)**

"""
data.py - Data loading, sensor-window alignment, label verification audit,
and leak-free chamber-grouped splitting for the 4TU Dwarf Tomato Trials dataset.

Dataset citation:
  Righini, I., Karpe, M., & Marcelis, L. F. M. (Wageningen University & Research).
  "Dwarf tomato trials in a research vertical farm facility: climate, yield and
  crop related data." 4TU.ResearchData. CC BY 4.0.
  DOI: https://doi.org/10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1
"""

from __future__ import annotations

import os
import re
import subprocess
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Direct download URL for the verified CC BY 4.0 archive on 4TU.ResearchData.
DATASET_URL = (
    "https://data.4tu.nl/file/1ab846cb-c590-4220-9da7-f17e2217f96c/"
    "ae37215d-71cf-480e-b1ea-6590d042db81"
)
DATASET_DOI = "10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1"
DATASET_LICENSE = "CC BY 4.0"

# Clean agricultural sensor feature groups used for ablations and missingness.
# Group 1: Microclimate sensors from 40,046 hourly chamber telemetry logs.
CLIMATE_FEATURES = [
    "tair_7d_mean",
    "tair_7d_std",
    "tair_7d_range",
    "rh_7d_mean",
    "rh_7d_std",
    "vpd_7d_mean",
    "vpd_7d_max",
    "co2_7d_mean",
    "co2_7d_std",
    "avg_tair_reported",
]

# Group 2: Radiative energy / photosynthetically active radiation (PAR) sensors.
RADIATION_FEATURES = [
    "rad_7d_mean",
    "rad_cum_sum",
    "cum_par",
]

# Group 3: Crop stage, planting density, cultivar, and non-destructive canopy counts.
CANOPY_FEATURES = [
    "DAS",
    "density",
    "cultivar_red",
    "plant_height",
    "n_leaves",
]

ALL_FEATURES = CLIMATE_FEATURES + RADIATION_FEATURES + CANOPY_FEATURES

FEATURE_GROUPS: Dict[str, List[str]] = {
    "climate": CLIMATE_FEATURES,
    "radiation": RADIATION_FEATURES,
    "canopy": CANOPY_FEATURES,
}

# Physical validity bounds for the pre-prediction input quality gate (raw units).
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "tair_7d_mean": (10.0, 40.0),
    "tair_7d_std": (0.0, 12.0),
    "tair_7d_range": (0.0, 25.0),
    "rh_7d_mean": (20.0, 100.0),
    "rh_7d_std": (0.0, 35.0),
    "vpd_7d_mean": (0.0, 3.5),
    "vpd_7d_max": (0.0, 5.0),
    "co2_7d_mean": (250.0, 2200.0),
    "co2_7d_std": (0.0, 600.0),
    "avg_tair_reported": (10.0, 40.0),
    "rad_7d_mean": (0.0, 500.0),
    "rad_cum_sum": (0.0, 1e6),
    "cum_par": (0.0, 2000.0),
    "DAS": (1.0, 200.0),
    "density": (10.0, 1500.0),
    "cultivar_red": (0.0, 1.0),
    "plant_height": (0.5, 120.0),
    "n_leaves": (0.0, 400.0),
}


def ensure_dataset_extracted(raw_dir: str) -> str:
    """[MY IMPLEMENTATION] Download and extract 4TU Dwarf Tomato archive if needed."""
    os.makedirs(raw_dir, exist_ok=True)
    trial_dirs = [
        d for d in os.listdir(raw_dir)
        if os.path.isdir(os.path.join(raw_dir, d)) and d.startswith("Dataset")
    ]
    if len(trial_dirs) >= 14:
        return raw_dir

    archive_path = os.path.join(raw_dir, "Data_dwarftomato.7z")
    if not os.path.exists(archive_path) or os.path.getsize(archive_path) < 10000:
        req = urllib.request.Request(
            DATASET_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            with open(archive_path, "wb") as f:
                f.write(resp.read())

    # macOS tar (bsdtar) natively unpacks .7z archives without extra Python packages.
    res = subprocess.run(
        ["tar", "-xf", archive_path, "-C", raw_dir],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to extract {archive_path}: {res.stderr}")
    return raw_dir


def _read_semicolon_csv(path: str) -> pd.DataFrame:
    """[MY IMPLEMENTATION] Read European semicolon CSVs, skipping blank header rows."""
    df = pd.read_csv(path, sep=";")
    if all(str(c).startswith("Unnamed") or str(c).strip() == "" for c in df.columns):
        df = pd.read_csv(path, sep=";", skiprows=1)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _compute_vpd_kpa(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """[MY IMPLEMENTATION] Magnus-Tetens saturation vapor pressure minus actual VP (kPa)."""
    es = 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    return es * np.clip(1.0 - rh_pct / 100.0, 0.0, 1.0)


def load_tomato_sensor_dataset(
    raw_dir: str | None = None,
    cache_csv: str | None = None,
) -> pd.DataFrame:
    """[MY IMPLEMENTATION] Build clean plant-sampling table joined with hourly climate telemetry.

    Important leakage prevention:
      Red & Orange cultivar pairs grown in the same chamber share identical
      IndoorClimate telemetry, so we track `chamber_id` (7 independent experiments)
      for all train/val/test splits and CV folds.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if raw_dir is None:
        raw_dir = os.path.join(base_dir, "data", "raw")
    if cache_csv is None:
        cache_csv = os.path.join(base_dir, "data", "tomato_sensor_merged.csv")

    if os.path.exists(cache_csv):
        return pd.read_csv(cache_csv)

    ensure_dataset_extracted(raw_dir)
    rows = []

    for trial in sorted(os.listdir(raw_dir)):
        trial_path = os.path.join(raw_dir, trial)
        if not os.path.isdir(trial_path) or not trial.startswith("Dataset"):
            continue

        files = os.listdir(trial_path)
        clim_files = [f for f in files if f.startswith("IndoorClimate")]
        crop_files = [f for f in files if f.startswith("CropParam")]
        if not clim_files or not crop_files:
            continue

        clim_file = clim_files[0]
        crop_file = crop_files[0]
        m = re.search(r"(Exp\d+_\d+_\d+)", clim_file)
        chamber_id = m.group(1) if m else trial
        year = 2021 if "2021" in clim_file else 2022

        cdf = _read_semicolon_csv(os.path.join(trial_path, clim_file))
        t_col = [c for c in cdf.columns if "tair" in c.lower()][0]
        rh_col = [c for c in cdf.columns if "rh" in c.lower()][0]
        co2_col = [c for c in cdf.columns if "co2" in c.lower()][0]
        rad_col = [c for c in cdf.columns if "rad" in c.lower()][0]

        for col in [t_col, rh_col, co2_col, rad_col]:
            cdf[col] = pd.to_numeric(cdf[col], errors="coerce")
        cdf = cdf.dropna(subset=[t_col]).reset_index(drop=True)
        cdf["rel_day"] = np.arange(len(cdf), dtype=float) / 24.0
        cdf["vpd"] = _compute_vpd_kpa(cdf[t_col], cdf[rh_col])

        pdf = _read_semicolon_csv(os.path.join(trial_path, crop_file))
        das0 = pd.to_numeric(pdf["DAS"], errors="coerce").min()

        for _, r in pdf.iterrows():
            das = pd.to_numeric(r.get("DAS"), errors="coerce")
            fw = pd.to_numeric(r.get("FW Whole plants calc (g)"), errors="coerce")
            if pd.isna(das) or pd.isna(fw) or fw <= 0:
                continue

            # Align climate sensors strictly up to the current harvest age (no future leak).
            elapsed_days = max(1.0, float(das - das0 + 1.0))
            sub_c = cdf[cdf["rel_day"] <= elapsed_days]
            rec_c = cdf[
                (cdf["rel_day"] <= elapsed_days)
                & (cdf["rel_day"] >= max(0.0, elapsed_days - 7.0))
            ]
            if len(rec_c) == 0:
                rec_c = sub_c

            rows.append({
                "chamber_id": chamber_id,
                "trial": trial,
                "year": year,
                "cultivar": "Red" if "Red" in trial else "Orange",
                "cultivar_red": 1.0 if "Red" in trial else 0.0,
                "sample_id": pd.to_numeric(r.get("Sample n."), errors="coerce"),
                "DAS": float(das),
                "density": float(pd.to_numeric(r.get("Plant density (p/m2)"), errors="coerce")),
                "avg_tair_reported": float(pd.to_numeric(r.get("Avg 24h_Tair (C)"), errors="coerce")),
                "cum_par": float(pd.to_numeric(r.get("Cum PAR (mol/plant)"), errors="coerce")),
                "tair_7d_mean": float(rec_c[t_col].mean()),
                "tair_7d_std": float(rec_c[t_col].std(ddof=0)),
                "tair_7d_range": float(rec_c[t_col].max() - rec_c[t_col].min()),
                "rh_7d_mean": float(rec_c[rh_col].mean()),
                "rh_7d_std": float(rec_c[rh_col].std(ddof=0)),
                "vpd_7d_mean": float(rec_c["vpd"].mean()),
                "vpd_7d_max": float(rec_c["vpd"].max()),
                "co2_7d_mean": float(rec_c[co2_col].mean()),
                "co2_7d_std": float(rec_c[co2_col].std(ddof=0)),
                "rad_7d_mean": float(rec_c[rad_col].mean()),
                "rad_cum_sum": float(sub_c[rad_col].sum()),
                "plant_height": float(pd.to_numeric(r.get("Plant height (cm)"), errors="coerce")),
                "n_leaves": float(pd.to_numeric(r.get("n. leaves (#)"), errors="coerce")),
                "fw_plant_g": float(fw),
                "log_fw": float(np.log1p(fw)),
                "dw_plant_g": float(pd.to_numeric(r.get("DW Whole plants calc (g)"), errors="coerce")),
            })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(cache_csv), exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return df


def derive_growth_alert_labels(
    train_df: pd.DataFrame,
    other_dfs: List[pd.DataFrame],
    quantile_deficit: float = 0.30,
) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, float]]:
    """[MY IMPLEMENTATION] Derive stage-adjusted low-biomass alert strictly from train split.

    Why: The raw WUR dataset reports continuous biomass `FW Whole plants calc (g)`
    (no pre-existing stress class). Comparing biomass at equal plant age (DAS)
    via a train-only KNN expectation curve defines an imbalanced operational
    yield-deficit alert (`low_growth_alert = 1` for bottom 30% residual) without
    any validation/test leakage.
    """
    knn_mu = KNeighborsRegressor(n_neighbors=25, weights="distance")
    knn_mu.fit(train_df[["DAS"]].to_numpy(), train_df["log_fw"].to_numpy())

    res_tr = train_df["log_fw"].to_numpy() - knn_mu.predict(train_df[["DAS"]].to_numpy())
    knn_sd = KNeighborsRegressor(n_neighbors=30)
    knn_sd.fit(train_df[["DAS"]].to_numpy(), np.abs(res_tr))

    sd_tr = np.maximum(knn_sd.predict(train_df[["DAS"]].to_numpy()), 0.10)
    z_tr = res_tr / sd_tr
    threshold = float(np.quantile(z_tr, quantile_deficit))
    y_train = (z_tr < threshold).astype(int)

    y_others = []
    for odf in other_dfs:
        mu_o = knn_mu.predict(odf[["DAS"]].to_numpy())
        sd_o = np.maximum(knn_sd.predict(odf[["DAS"]].to_numpy()), 0.10)
        z_o = (odf["log_fw"].to_numpy() - mu_o) / sd_o
        y_others.append((z_o < threshold).astype(int))

    info = {
        "train_pos_rate": float(y_train.mean()),
        "z_threshold": threshold,
    }
    return y_train, y_others, info


def make_chamber_split(df: pd.DataFrame, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """[MY IMPLEMENTATION] Split 7 independent chambers into 4 train / 1 val / 2 test."""
    chambers = sorted(df["chamber_id"].unique().tolist())
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(chambers))
    train_ch = set(perm[:4])
    val_ch = set(perm[4:5])
    test_ch = set(perm[5:])

    tr = df[df["chamber_id"].isin(train_ch)].reset_index(drop=True)
    va = df[df["chamber_id"].isin(val_ch)].reset_index(drop=True)
    te = df[df["chamber_id"].isin(test_ch)].reset_index(drop=True)
    return tr, va, te


def make_generalization_splits(
    df: pd.DataFrame,
) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """[MY IMPLEMENTATION] Build cross-year and cross-cultivar generalization splits."""
    splits: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

    # 1. Cross-year: Train/Val on 2021 chambers (3 chambers) -> Test on 2022 chambers (4 chambers).
    df21 = df[df["year"] == 2021].reset_index(drop=True)
    df22 = df[df["year"] == 2022].reset_index(drop=True)
    ch21 = sorted(df21["chamber_id"].unique().tolist())
    splits["year_2021_to_2022"] = (
        df21[df21["chamber_id"].isin(ch21[:2])].reset_index(drop=True),
        df21[df21["chamber_id"].isin(ch21[2:])].reset_index(drop=True),
        df22,
    )

    ch22 = sorted(df22["chamber_id"].unique().tolist())
    splits["year_2022_to_2021"] = (
        df22[df22["chamber_id"].isin(ch22[:3])].reset_index(drop=True),
        df22[df22["chamber_id"].isin(ch22[3:])].reset_index(drop=True),
        df21,
    )

    # 2. Cross-cultivar (also holding out 2 test chambers so climate series don't overlap):
    df_orange = df[df["cultivar"] == "Orange"].reset_index(drop=True)
    df_red = df[df["cultivar"] == "Red"].reset_index(drop=True)
    all_ch = sorted(df["chamber_id"].unique().tolist())
    tr_ch, va_ch, te_ch = set(all_ch[:4]), set(all_ch[4:5]), set(all_ch[5:])
    splits["cultivar_Orange_to_Red"] = (
        df_orange[df_orange["chamber_id"].isin(tr_ch)].reset_index(drop=True),
        df_orange[df_orange["chamber_id"].isin(va_ch)].reset_index(drop=True),
        df_red[df_red["chamber_id"].isin(te_ch)].reset_index(drop=True),
    )
    splits["cultivar_Red_to_Orange"] = (
        df_red[df_red["chamber_id"].isin(tr_ch)].reset_index(drop=True),
        df_red[df_red["chamber_id"].isin(va_ch)].reset_index(drop=True),
        df_orange[df_orange["chamber_id"].isin(te_ch)].reset_index(drop=True),
    )
    return splits


class TrainOnlyPreprocessor:
    """[MY IMPLEMENTATION] Imputer + StandardScaler fitted strictly on training data.

    Can optionally return raw/unscaled imputed values (for physical quality gates
    or trees) or scaled arrays with missingness mask concatenated (`[x_scaled, mask]`).
    """

    def __init__(self, strategy: str = "median", seed: int = 42):
        self.strategy = strategy
        self.seed = seed
        self.imputer = None
        self.scaler = StandardScaler()
        self.feature_names: List[str] = []
        self.train_medians: np.ndarray | None = None

    def fit(self, X_train: pd.DataFrame) -> "TrainOnlyPreprocessor":
        self.feature_names = list(X_train.columns)
        arr = X_train.to_numpy(dtype=float)
        self.train_medians = np.nanmedian(arr, axis=0)
        # Guard against an all-NaN column
        self.train_medians = np.where(np.isnan(self.train_medians), 0.0, self.train_medians)

        if self.strategy == "mean":
            self.imputer = SimpleImputer(strategy="mean")
        elif self.strategy == "median":
            self.imputer = SimpleImputer(strategy="median")
        elif self.strategy == "knn":
            self.imputer = KNNImputer(n_neighbors=5)
        elif self.strategy == "iterative":
            self.imputer = IterativeImputer(max_iter=15, random_state=self.seed)
        elif self.strategy in ("mask_zero", "native_nan"):
            self.imputer = None
        else:
            raise ValueError(f"Unknown imputation strategy: {self.strategy}")

        if self.imputer is not None:
            imputed = self.imputer.fit_transform(arr)
            self.scaler.fit(imputed)
        else:
            # For mask_zero / native_nan, fit scaler using observed train medians so scale stats don't shift.
            filled = np.where(np.isnan(arr), self.train_medians, arr)
            self.scaler.fit(filled)
        return self

    def transform_imputed(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return imputed unscaled matrix (or NaNs preserved for native_nan)."""
        arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if self.strategy == "native_nan":
            return arr.copy()
        if self.strategy == "mask_zero":
            return np.where(np.isnan(arr), self.train_medians, arr)
        return self.imputer.transform(arr)

    def transform_scaled(self, X: pd.DataFrame | np.ndarray, add_mask: bool = False) -> np.ndarray:
        """Return scaled matrix; for mask_zero with add_mask=True, sets missing to 0 after scaling."""
        arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        mask = (~np.isnan(arr)).astype(float)

        if self.strategy == "mask_zero":
            filled = np.where(np.isnan(arr), self.train_medians, arr)
            scaled = self.scaler.transform(filled)
            # Zero-out the missing coordinates after standardization so zero is exact neutral fill.
            scaled = scaled * mask
        else:
            imp = self.transform_imputed(arr)
            imp_safe = np.where(np.isnan(imp), self.train_medians, imp)
            scaled = self.scaler.transform(imp_safe)

        if add_mask:
            return np.hstack([scaled, mask])
        return scaled


def run_label_audit(df: pd.DataFrame, out_csv: str | None = None) -> pd.DataFrame:
    """[MY IMPLEMENTATION] Run trivial 1-feature predictive checks, duplicate & leak audit."""
    gkf = GroupKFold(n_splits=5)
    audit_rows = []

    exact_dups = int(df.duplicated().sum())
    feat_dups = int(df.duplicated(subset=ALL_FEATURES).sum())
    n_rows = len(df)
    n_chambers = int(df["chamber_id"].nunique())

    for feat in ALL_FEATURES:
        aucs = []
        r2s_log = []
        for tr_i, te_i in gkf.split(df, groups=df["chamber_id"]):
            tr_df = df.iloc[tr_i]
            te_df = df.iloc[te_i]
            y_tr_cls, [y_te_cls], _ = derive_growth_alert_labels(tr_df, [te_df])

            med = float(tr_df[feat].median())
            X_tr_f = tr_df[[feat]].fillna(med).to_numpy()
            X_te_f = te_df[[feat]].fillna(med).to_numpy()

            dt_cls = DecisionTreeClassifier(max_depth=2, random_state=42)
            dt_cls.fit(X_tr_f, y_tr_cls)
            p_te = dt_cls.predict_proba(X_te_f)[:, 1]
            aucs.append(float(roc_auc_score(y_te_cls, p_te)))

            dt_reg = DecisionTreeRegressor(max_depth=3, random_state=42)
            dt_reg.fit(X_tr_f, tr_df["log_fw"].to_numpy())
            r2s_log.append(float(r2_score(te_df["log_fw"].to_numpy(), dt_reg.predict(X_te_f))))

        audit_rows.append({
            "feature": feat,
            "missing_count": int(df[feat].isna().sum()),
            "one_feat_alert_auc_mean": float(np.mean(aucs)),
            "one_feat_alert_auc_std": float(np.std(aucs)),
            "one_feat_logfw_r2_mean": float(np.mean(r2s_log)),
            "one_feat_logfw_r2_std": float(np.std(r2s_log)),
            "n_rows": n_rows,
            "n_chambers": n_chambers,
            "exact_row_duplicates": exact_dups,
            "feature_duplicates": feat_dups,
        })

    audit_df = pd.DataFrame(audit_rows).sort_values("one_feat_alert_auc_mean", ascending=False)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        audit_df.to_csv(out_csv, index=False)
    return audit_df

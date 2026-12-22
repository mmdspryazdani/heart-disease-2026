"""Config-driven synthetic-only Phase 5 feature engineering pipeline (DEC-012).

Implements independent ablation blocks F01–F07 strictly on development folds:
- F01 clinical: physiological proxies and clinically motivated interactions.
- F02 exact_values: train-fold count/frequency encodings, exact-value categorical copies,
  and top-k exact-value indicators.
- F03 bins: fixed Age 5-year bins, train-fold quantile bins (BP/Cholesterol/Max HR),
  and ST depression domain bins. Raw 13 predictors are always retained.
- F04 interactions: all 28 pairwise combinations of the 8 discrete predictors plus
  selected 3-way combinations using collision-free tuple keys mapped to integer IDs.
- F05 target_encoding: smoothed target encoding with nested inner out-of-fold
  cross-fitting on training rows and fresh full-train-fold refit for val/test.
- F06 conditional_stats: unsupervised train-fold group counts, means, SDs, deviations,
  and z-scores with global fallback and zero-variance protection.
- F07 likelihood_ratios: smoothed log-likelihood ratios with nested inner out-of-fold
  cross-fitting on training rows and fresh full-train-fold refit for val/test.

External inputs and F08 source features are explicitly rejected per DEC-012.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from heart_disease_2026.config import load_yaml_config

NUMERIC_COLS = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]
CATEGORICAL_COLS = [
    "Sex",
    "Chest pain type",
    "FBS over 120",
    "EKG results",
    "Exercise angina",
    "Slope of ST",
    "Number of vessels fluro",
    "Thallium",
]
ALL_RAW_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS

DEFAULT_QUANTILE_COLS = ["BP", "Cholesterol", "Max HR"]
DEFAULT_GROUP_DEFS: list[tuple[str, ...]] = [
    ("age_bin_5y", "Sex"),
    ("Chest pain type", "Sex"),
    ("Thallium", "Exercise angina"),
]
DEFAULT_GROUP_STAT_TARGETS = ["BP", "Cholesterol", "Max HR", "ST depression"]
DEFAULT_THREE_WAY_SEED_COLS = [
    "Thallium",
    "Chest pain type",
    "Number of vessels fluro",
    "Exercise angina",
]
FORBIDDEN_FEATURE_KEYS = {"f08_source", "f08_source_features", "f08", "external_data", "source_data"}
_EPS = 1e-8
_MISSING_SENTINEL = "__MISSING__"


def _normalize_key_value(val: Any) -> str:
    """Serialize a scalar to a collision-free string token (missing-safe, int/float-unified).

    Note: In pandas, a single NaN in an integer column upcasts the entire column to float64.
    Unifying integer and integer-valued float tokens (`n:<int>`) prevents valid non-missing
    rows in that column from falsely matching as unseen during validation/test inference.
    """
    if pd.isna(val):
        return _MISSING_SENTINEL
    if isinstance(val, (bool, np.bool_)):
        return f"n:{int(val)}"
    if isinstance(val, (int, np.integer)):
        return f"n:{int(val)}"
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if np.isfinite(fval) and fval.is_integer():
            return f"n:{int(fval)}"
        return f"f:{fval:.10g}"
    return f"s:{str(val)}"


def _row_tuple_keys(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
    """Build collision-free tuple keys for one or more columns, preserving index."""
    if len(cols) == 1:
        col = cols[0]
        return pd.Series(
            [(_normalize_key_value(v),) for v in df[col].tolist()],
            index=df.index,
            dtype="object",
        )
    iter_cols = [df[c].tolist() for c in cols]
    return pd.Series(
        [tuple(_normalize_key_value(v) for v in row) for row in zip(*iter_cols)],
        index=df.index,
        dtype="object",
    )


def _age_5y_bin(series: pd.Series) -> pd.Series:
    """Deterministic 5-year Age bins (missing -> -1)."""
    vals = pd.to_numeric(series, errors="coerce")
    out = np.where(vals.isna(), -1, np.floor(vals / 5.0) * 5)
    return pd.Series(out.astype("int32"), index=series.index)


def _st_depression_domain_bin(series: pd.Series) -> pd.Series:
    """Deterministic ST depression domain bins: 0, (0,1], (1,2], (2,3], >3 (missing -> -1)."""
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    out = np.full(len(vals), -1, dtype=np.int16)
    valid = ~np.isnan(vals)
    v = vals[valid]
    bins = np.zeros(len(v), dtype=np.int16)
    bins = np.where((v > 0.0) & (v <= 1.0), 1, bins)
    bins = np.where((v > 1.0) & (v <= 2.0), 2, bins)
    bins = np.where((v > 2.0) & (v <= 3.0), 3, bins)
    bins = np.where(v > 3.0, 4, bins)
    out[valid] = bins
    return pd.Series(out, index=series.index)


def _reject_external_or_f08(raw_cfg: dict[str, Any]) -> None:
    """Enforce DEC-012 synthetic-only active path."""
    for key in FORBIDDEN_FEATURE_KEYS:
        if key in raw_cfg:
            val = raw_cfg[key]
            if isinstance(val, dict):
                if val.get("enabled", False):
                    raise ValueError(
                        f"External/source feature block '{key}' is forbidden under DEC-012 (synthetic-only active path)."
                    )
            elif val not in (None, False, "", [], {}):
                raise ValueError(
                    f"External/source input '{key}' is forbidden under DEC-012 (synthetic-only active path)."
                )


@dataclass
class FeatureConfig:
    """Configuration for independent Phase 5 ablation blocks F01–F07."""

    f01_clinical: bool = False
    f02_exact_values: bool = False
    f03_bins: bool = False
    f04_interactions: bool = False
    f05_target_encoding: bool = False
    f06_conditional_stats: bool = False
    f07_likelihood_ratios: bool = False

    # F02 options
    exact_cols: list[str] = field(default_factory=lambda: list(NUMERIC_COLS))
    exact_include_cat_copies: bool = True
    exact_indicator_top_k: int = 3
    exact_indicator_min_count: int = 2

    # F03 options
    quantile_cols: list[str] = field(default_factory=lambda: list(DEFAULT_QUANTILE_COLS))
    n_quantiles: int = 10

    # F04 options
    include_three_way: bool = True
    three_way_seed_cols: list[str] = field(default_factory=lambda: list(DEFAULT_THREE_WAY_SEED_COLS))

    # F05 options (nested cross-fitted supervised target encoding)
    te_smoothing: list[float] = field(default_factory=lambda: [50.0])
    te_inner_n_splits: int = 5
    te_cols: list[str] = field(default_factory=lambda: list(CATEGORICAL_COLS))
    te_include_numeric_exact: bool = True
    te_include_interactions: bool = False

    # F06 options (unsupervised train-fold conditional statistics)
    group_stat_targets: list[str] = field(default_factory=lambda: list(DEFAULT_GROUP_STAT_TARGETS))

    # F07 options (nested cross-fitted smoothed log-likelihood ratios)
    llr_smoothing: list[float] = field(default_factory=lambda: [10.0])
    llr_inner_n_splits: int = 5
    llr_cols: list[str] = field(default_factory=lambda: list(CATEGORICAL_COLS))
    llr_include_numeric_exact: bool = False

    def enabled_blocks(self) -> list[str]:
        blocks: list[str] = []
        if self.f01_clinical:
            blocks.append("F01")
        if self.f02_exact_values:
            blocks.append("F02")
        if self.f03_bins:
            blocks.append("F03")
        if self.f04_interactions:
            blocks.append("F04")
        if self.f05_target_encoding:
            blocks.append("F05")
        if self.f06_conditional_stats:
            blocks.append("F06")
        if self.f07_likelihood_ratios:
            blocks.append("F07")
        return blocks

    @property
    def any_enabled(self) -> bool:
        return bool(self.enabled_blocks())


def _block_enabled(section: Any) -> bool:
    if isinstance(section, bool):
        return section
    if isinstance(section, dict):
        return bool(section.get("enabled", False))
    return False


def load_feature_config(cfg_or_path: FeatureConfig | dict[str, Any] | str | Path | None) -> FeatureConfig:
    """Parse a FeatureConfig from None, FeatureConfig, dict, or YAML file path."""
    if cfg_or_path is None:
        return FeatureConfig()
    if isinstance(cfg_or_path, FeatureConfig):
        return cfg_or_path
    if isinstance(cfg_or_path, (str, Path)):
        raw = load_yaml_config(cfg_or_path)
    elif isinstance(cfg_or_path, dict):
        raw = cfg_or_path
    else:
        raise TypeError(f"Unsupported feature_config type: {type(cfg_or_path).__name__}")

    _reject_external_or_f08(raw)
    section = raw.get("features", raw)
    if not isinstance(section, dict):
        raise ValueError("Expected 'features' section to be a mapping.")
    _reject_external_or_f08(section)

    f01 = section.get("f01_clinical", False)
    f02 = section.get("f02_exact_values", False)
    f03 = section.get("f03_bins", False)
    f04 = section.get("f04_interactions", False)
    f05 = section.get("f05_target_encoding", False)
    f06 = section.get("f06_conditional_stats", False)
    f07 = section.get("f07_likelihood_ratios", False)

    f02_d = f02 if isinstance(f02, dict) else {}
    f03_d = f03 if isinstance(f03, dict) else {}
    f04_d = f04 if isinstance(f04, dict) else {}
    f05_d = f05 if isinstance(f05, dict) else {}
    f06_d = f06 if isinstance(f06, dict) else {}
    f07_d = f07 if isinstance(f07, dict) else {}

    te_smooth = f05_d.get("smoothing", [50.0])
    if isinstance(te_smooth, (int, float)):
        te_smooth = [float(te_smooth)]
    llr_smooth = f07_d.get("smoothing", [10.0])
    if isinstance(llr_smooth, (int, float)):
        llr_smooth = [float(llr_smooth)]

    return FeatureConfig(
        f01_clinical=_block_enabled(f01),
        f02_exact_values=_block_enabled(f02),
        f03_bins=_block_enabled(f03),
        f04_interactions=_block_enabled(f04),
        f05_target_encoding=_block_enabled(f05),
        f06_conditional_stats=_block_enabled(f06),
        f07_likelihood_ratios=_block_enabled(f07),
        exact_cols=list(f02_d.get("cols", NUMERIC_COLS)),
        exact_include_cat_copies=bool(f02_d.get("include_cat_copies", True)),
        exact_indicator_top_k=int(f02_d.get("indicator_top_k", 3)),
        exact_indicator_min_count=int(f02_d.get("indicator_min_count", 2)),
        quantile_cols=list(f03_d.get("quantile_cols", DEFAULT_QUANTILE_COLS)),
        n_quantiles=int(f03_d.get("n_quantiles", 10)),
        include_three_way=bool(f04_d.get("include_three_way", True)),
        three_way_seed_cols=list(f04_d.get("three_way_seed_cols", DEFAULT_THREE_WAY_SEED_COLS)),
        te_smoothing=[float(m) for m in te_smooth],
        te_inner_n_splits=int(f05_d.get("inner_n_splits", 5)),
        te_cols=list(f05_d.get("cols", CATEGORICAL_COLS)),
        te_include_numeric_exact=bool(f05_d.get("include_numeric_exact", True)),
        te_include_interactions=bool(f05_d.get("include_interactions", False)),
        group_stat_targets=list(f06_d.get("targets", DEFAULT_GROUP_STAT_TARGETS)),
        llr_smoothing=[float(m) for m in llr_smooth],
        llr_inner_n_splits=int(f07_d.get("inner_n_splits", 5)),
        llr_cols=list(f07_d.get("cols", CATEGORICAL_COLS)),
        llr_include_numeric_exact=bool(f07_d.get("include_numeric_exact", False)),
    )


def _make_inner_splits(y: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic inner stratified folds inside a training fold only."""
    counts = np.bincount(y.astype(np.int64))
    min_class = int(counts.min()) if len(counts) > 1 else 0
    if min_class < 2:
        # Degenerate tiny fixture fallback: split sequentially into k chunks.
        k = max(2, min(n_splits, len(y)))
        idx = np.arange(len(y))
        chunks = np.array_split(idx, k)
        return [(np.setdiff1d(idx, c), c) for c in chunks]
    eff_splits = max(2, min(n_splits, min_class))
    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    return [(tr_i, va_i) for tr_i, va_i in skf.split(np.zeros(len(y)), y)]


class _TargetEncoderState:
    """Fold-fitted smoothed target encoder state for a single column/key."""

    def __init__(self, mapping: dict[tuple[str, ...], float], prior: float) -> None:
        self.mapping = mapping
        self.prior = float(prior)

    @classmethod
    def fit(cls, keys: pd.Series, y: np.ndarray, smoothing: float) -> _TargetEncoderState:
        y_f = np.asarray(y, dtype=np.float64)
        prior = float(np.mean(y_f)) if len(y_f) else 0.5
        tmp = pd.DataFrame({"k": keys.to_numpy(), "y": y_f})
        grp = tmp.groupby("k", sort=False)["y"].agg(["sum", "count"])
        enc = (grp["sum"] + smoothing * prior) / (grp["count"] + smoothing)
        mapping = {k: float(v) for k, v in enc.items()}
        return cls(mapping=mapping, prior=prior)

    def transform(self, keys: pd.Series) -> np.ndarray:
        return np.array([self.mapping.get(k, self.prior) for k in keys.tolist()], dtype=np.float64)


class _LikelihoodRatioState:
    """Fold-fitted smoothed log-likelihood ratio state: log(P(level|y=1) / P(level|y=0))."""

    def __init__(self, mapping: dict[tuple[str, ...], float]) -> None:
        self.mapping = mapping

    @classmethod
    def fit(cls, keys: pd.Series, y: np.ndarray, smoothing: float) -> _LikelihoodRatioState:
        y_i = np.asarray(y, dtype=np.int64)
        n_pos = float(np.sum(y_i == 1))
        n_neg = float(np.sum(y_i == 0))
        if n_pos == 0.0 or n_neg == 0.0:
            return cls(mapping={})
        tmp = pd.DataFrame({"k": keys.to_numpy(), "y": y_i})
        grp = tmp.groupby("k", sort=False)["y"].agg(["sum", "count"])
        n_levels = float(len(grp))
        alpha = max(float(smoothing), _EPS)
        denom_pos = n_pos + alpha * (n_levels + 1.0)
        denom_neg = n_neg + alpha * (n_levels + 1.0)
        mapping: dict[tuple[str, ...], float] = {}
        for k, row in grp.iterrows():
            c_pos = float(row["sum"])
            c_neg = float(row["count"] - row["sum"])
            p_pos = (c_pos + alpha) / denom_pos
            p_neg = (c_neg + alpha) / denom_neg
            mapping[k] = float(np.log(max(p_pos, _EPS) / max(p_neg, _EPS)))
        return cls(mapping=mapping)

    def transform(self, keys: pd.Series) -> np.ndarray:
        # Unseen levels fall back to 0.0 (neutral evidence / log(1)).
        return np.array([self.mapping.get(k, 0.0) for k in keys.tolist()], dtype=np.float64)


class Phase5FeaturePipeline:
    """Leakage-free, fold-aware Phase 5 synthetic-only feature engineering pipeline.

    Usage contract:
        pipe = Phase5FeaturePipeline(config)
        X_tr_out, X_in_va_out, X_va_out, X_te_out = pipe.fit_transform_fold(
            X_tr, y_tr, X_in_va, X_va, X_te, fold_seed=42
        )
    After fitting, `pipe.transform(X_new)` only reads training-fitted state and never
    requires or touches target labels.
    """

    def __init__(self, config: FeatureConfig | dict[str, Any] | str | Path | None = None) -> None:
        self.config = load_feature_config(config)
        self._fitted = False
        self._n_train_rows = 0

        # Learned unsupervised states
        self._exact_counts: dict[str, dict[tuple[str, ...], int]] = {}
        self._exact_cat_vocab: dict[str, dict[tuple[str, ...], int]] = {}
        self._exact_indicator_vals: dict[str, list[tuple[str, ...]]] = {}
        self._quantile_edges: dict[str, np.ndarray] = {}
        self._interaction_specs: list[tuple[str, tuple[str, ...]]] = []
        self._interaction_vocab: dict[str, dict[tuple[str, ...], int]] = {}
        self._group_stats: dict[str, dict[str, Any]] = {}

        # Learned supervised full-train-fold states (for val / test inference)
        self._te_states: dict[str, _TargetEncoderState] = {}
        self._llr_states: dict[str, _LikelihoodRatioState] = {}

        # Output schema tracking
        self.feature_cols_: list[str] = list(ALL_RAW_FEATURES)
        self.numeric_feature_cols_: list[str] = list(NUMERIC_COLS)
        self.categorical_feature_cols_: list[str] = list(CATEGORICAL_COLS)

    def _validate_raw_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in ALL_RAW_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Input dataframe missing required raw predictor columns: {missing}")

    def _build_interaction_specs(self) -> list[tuple[str, tuple[str, ...]]]:
        specs: list[tuple[str, tuple[str, ...]]] = []
        # All 28 pairwise combinations of the 8 discrete predictors
        for c1, c2 in itertools.combinations(CATEGORICAL_COLS, 2):
            name = f"int2__{c1}__{c2}".replace(" ", "_")
            specs.append((name, (c1, c2)))
        if self.config.include_three_way:
            seed_cols = [c for c in self.config.three_way_seed_cols if c in CATEGORICAL_COLS]
            for c1, c2, c3 in itertools.combinations(seed_cols, 3):
                name = f"int3__{c1}__{c2}__{c3}".replace(" ", "_")
                specs.append((name, (c1, c2, c3)))
        return specs

    def _fit_unsupervised(self, X_tr: pd.DataFrame) -> None:
        self._n_train_rows = len(X_tr)

        if self.config.f02_exact_values:
            self._exact_counts = {}
            self._exact_cat_vocab = {}
            self._exact_indicator_vals = {}
            for col in self.config.exact_cols:
                if col not in ALL_RAW_FEATURES:
                    continue
                keys = _row_tuple_keys(X_tr, (col,))
                vc = keys.value_counts(sort=True)
                self._exact_counts[col] = {k: int(v) for k, v in vc.items()}
                sorted_keys = sorted(vc.keys(), key=lambda k: (-int(vc[k]), k[0]))
                self._exact_cat_vocab[col] = {k: idx for idx, k in enumerate(sorted_keys)}
                top_vals = [
                    k for k in sorted_keys[: max(0, self.config.exact_indicator_top_k)]
                    if int(vc[k]) >= self.config.exact_indicator_min_count
                ]
                self._exact_indicator_vals[col] = top_vals

        if self.config.f03_bins:
            self._quantile_edges = {}
            qs = np.linspace(0.0, 1.0, max(2, self.config.n_quantiles) + 1)[1:-1]
            for col in self.config.quantile_cols:
                vals = pd.to_numeric(X_tr[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if len(vals) == 0 or np.nanstd(vals) <= _EPS:
                    self._quantile_edges[col] = np.array([], dtype=np.float64)
                else:
                    edges = np.unique(np.quantile(vals, qs))
                    self._quantile_edges[col] = edges.astype(np.float64)

        if self.config.f04_interactions:
            self._interaction_specs = self._build_interaction_specs()
            self._interaction_vocab = {}
            for name, cols in self._interaction_specs:
                keys = _row_tuple_keys(X_tr, cols)
                uniq = sorted(set(keys.tolist()))
                self._interaction_vocab[name] = {k: idx for idx, k in enumerate(uniq)}

        if self.config.f06_conditional_stats:
            self._group_stats = {}
            age_bin = _age_5y_bin(X_tr["Age"])
            base_with_bin = X_tr[ALL_RAW_FEATURES].copy()
            base_with_bin["age_bin_5y"] = age_bin
            for gcols in DEFAULT_GROUP_DEFS:
                gname = "x".join(c.replace(" ", "_") for c in gcols)
                gkeys = _row_tuple_keys(base_with_bin, gcols)
                g_counts = gkeys.value_counts().to_dict()
                target_stats: dict[str, dict[str, Any]] = {}
                for tcol in self.config.group_stat_targets:
                    vals = pd.to_numeric(base_with_bin[tcol], errors="coerce")
                    g_mean = float(vals.mean()) if vals.notna().any() else 0.0
                    g_std_raw = float(vals.std(ddof=0)) if vals.notna().any() else 0.0
                    g_std = g_std_raw if np.isfinite(g_std_raw) and g_std_raw > _EPS else 0.0
                    tmp = pd.DataFrame({"k": gkeys.to_numpy(), "v": vals.to_numpy(dtype=np.float64)})
                    agg = tmp.groupby("k", sort=False)["v"].agg(["mean", lambda s: float(s.std(ddof=0))])
                    agg.columns = ["mean", "std"]
                    mean_map = {k: float(r["mean"]) if np.isfinite(r["mean"]) else g_mean for k, r in agg.iterrows()}
                    std_map = {
                        k: float(r["std"]) if np.isfinite(r["std"]) and r["std"] > _EPS else 0.0
                        for k, r in agg.iterrows()
                    }
                    target_stats[tcol] = {
                        "global_mean": g_mean,
                        "global_std": g_std,
                        "mean_map": mean_map,
                        "std_map": std_map,
                    }
                self._group_stats[gname] = {
                    "gcols": gcols,
                    "count_map": {k: int(v) for k, v in g_counts.items()},
                    "targets": target_stats,
                }

    def _transform_unsupervised(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Apply F01, F02, F03, F04, F06 using strictly train-fitted state; returns (frame, extra_cat_cols)."""
        self._validate_raw_columns(df)
        out = df[ALL_RAW_FEATURES].copy()
        extra_cols: dict[str, Any] = {}
        extra_cat_cols: list[str] = []

        if self.config.f01_clinical:
            age = pd.to_numeric(out["Age"], errors="coerce").to_numpy(dtype=np.float64)
            bp = pd.to_numeric(out["BP"], errors="coerce").to_numpy(dtype=np.float64)
            chol = pd.to_numeric(out["Cholesterol"], errors="coerce").to_numpy(dtype=np.float64)
            max_hr = pd.to_numeric(out["Max HR"], errors="coerce").to_numpy(dtype=np.float64)
            st_dep = pd.to_numeric(out["ST depression"], errors="coerce").to_numpy(dtype=np.float64)
            angina = pd.to_numeric(out["Exercise angina"], errors="coerce").to_numpy(dtype=np.float64)
            vessels = pd.to_numeric(out["Number of vessels fluro"], errors="coerce").to_numpy(dtype=np.float64)
            thal = pd.to_numeric(out["Thallium"], errors="coerce").to_numpy(dtype=np.float64)

            pred_hr = 208.0 - 0.7 * age
            safe_pred_hr = np.where(np.abs(pred_hr) > _EPS, pred_hr, np.nan)
            extra_cols["f01_pred_hr"] = pred_hr
            extra_cols["f01_hr_ratio"] = np.where(np.isfinite(safe_pred_hr), max_hr / safe_pred_hr, np.nan)
            extra_cols["f01_hr_deficit"] = pred_hr - max_hr
            extra_cols["f01_age_x_bp"] = age * bp
            extra_cols["f01_age_x_chol"] = age * chol
            extra_cols["f01_st_dep_x_angina"] = st_dep * angina
            extra_cols["f01_vessels_x_st_dep"] = vessels * st_dep
            extra_cols["f01_abnormal_thallium"] = np.where(np.isnan(thal), np.nan, (thal != 3.0).astype(np.float64))
            extra_cols["f01_zero_st_dep"] = np.where(np.isnan(st_dep), np.nan, (st_dep == 0.0).astype(np.float64))

        if self.config.f02_exact_values:
            n_tr = max(self._n_train_rows, 1)
            for col in self._exact_counts:
                cname = col.replace(" ", "_")
                keys = _row_tuple_keys(out, (col,))
                cmap = self._exact_counts[col]
                counts = np.array([cmap.get(k, 0) for k in keys.tolist()], dtype=np.int32)
                extra_cols[f"f02_cnt__{cname}"] = counts
                extra_cols[f"f02_freq__{cname}"] = counts.astype(np.float64) / float(n_tr)
                if self.config.exact_include_cat_copies:
                    vmap = self._exact_cat_vocab[col]
                    cat_col_name = f"f02_exact_cat__{cname}"
                    extra_cols[cat_col_name] = np.array([vmap.get(k, -1) for k in keys.tolist()], dtype=np.int32)
                    extra_cat_cols.append(cat_col_name)
                for rank_i, target_key in enumerate(self._exact_indicator_vals.get(col, [])):
                    extra_cols[f"f02_is_top{rank_i}__{cname}"] = np.array(
                        [1 if k == target_key else 0 for k in keys.tolist()], dtype=np.int8
                    )

        if self.config.f03_bins:
            extra_cols["f03_age_bin_5y"] = _age_5y_bin(out["Age"]).to_numpy(dtype=np.int32)
            for col in self.config.quantile_cols:
                cname = col.replace(" ", "_")
                edges = self._quantile_edges.get(col, np.array([], dtype=np.float64))
                vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
                b = np.full(len(vals), -1, dtype=np.int32)
                valid = ~np.isnan(vals)
                if len(edges) == 0:
                    b[valid] = 0
                else:
                    b[valid] = np.digitize(vals[valid], edges, right=False).astype(np.int32)
                extra_cols[f"f03_qbin__{cname}"] = b
            extra_cols["f03_st_dep_bin"] = _st_depression_domain_bin(out["ST depression"]).to_numpy(dtype=np.int16)

        if self.config.f04_interactions:
            for name, cols in self._interaction_specs:
                keys = _row_tuple_keys(out, cols)
                vmap = self._interaction_vocab[name]
                col_name = f"f04_{name}"
                extra_cols[col_name] = np.array([vmap.get(k, -1) for k in keys.tolist()], dtype=np.int32)
                extra_cat_cols.append(col_name)

        if self.config.f06_conditional_stats:
            base_with_bin = out[ALL_RAW_FEATURES].copy()
            base_with_bin["age_bin_5y"] = _age_5y_bin(out["Age"])
            for gname, gstate in self._group_stats.items():
                gkeys = _row_tuple_keys(base_with_bin, gstate["gcols"])
                gkey_list = gkeys.tolist()
                cmap = gstate["count_map"]
                extra_cols[f"f06_cnt__{gname}"] = np.array([cmap.get(k, 0) for k in gkey_list], dtype=np.int32)
                for tcol, tstate in gstate["targets"].items():
                    tname = tcol.replace(" ", "_")
                    g_mean = tstate["global_mean"]
                    g_std = tstate["global_std"]
                    mean_map = tstate["mean_map"]
                    std_map = tstate["std_map"]
                    means = np.array([mean_map.get(k, g_mean) for k in gkey_list], dtype=np.float64)
                    stds = np.array([std_map.get(k, g_std) for k in gkey_list], dtype=np.float64)
                    vals = pd.to_numeric(base_with_bin[tcol], errors="coerce").to_numpy(dtype=np.float64)
                    dev = np.where(np.isnan(vals), 0.0, vals - means)
                    z = np.where((~np.isnan(vals)) & (stds > _EPS), (vals - means) / np.where(stds > _EPS, stds, 1.0), 0.0)
                    extra_cols[f"f06_mean__{gname}__{tname}"] = means
                    extra_cols[f"f06_std__{gname}__{tname}"] = stds
                    extra_cols[f"f06_dev__{gname}__{tname}"] = dev
                    extra_cols[f"f06_z__{gname}__{tname}"] = z

        if extra_cols:
            extra_df = pd.DataFrame(extra_cols, index=df.index)
            out = pd.concat([out, extra_df], axis=1)
        return out, extra_cat_cols

    def _supervised_key_sources(self, base_df: pd.DataFrame, target: str) -> list[tuple[str, pd.Series]]:
        """Determine (feature_suffix, key_series) pairs for F05 or F07."""
        cols: list[str] = []
        if target == "te":
            cols.extend(c for c in self.config.te_cols if c in base_df.columns)
            if self.config.te_include_numeric_exact:
                cols.extend(c for c in NUMERIC_COLS if c in base_df.columns and c not in cols)
            if self.config.te_include_interactions:
                cols.extend(c for c in base_df.columns if c.startswith("f04_") and c not in cols)
        else:
            cols.extend(c for c in self.config.llr_cols if c in base_df.columns)
            if self.config.llr_include_numeric_exact:
                cols.extend(c for c in NUMERIC_COLS if c in base_df.columns and c not in cols)
        return [(c.replace(" ", "_"), _row_tuple_keys(base_df, (c,))) for c in cols]

    def _fit_transform_supervised_oof(
        self,
        base_tr: pd.DataFrame,
        y_tr: np.ndarray,
        fold_seed: int,
    ) -> pd.DataFrame:
        """Fit nested OOF F05/F07 encodings on training rows and full-train states for val/test."""
        sup_cols: dict[str, np.ndarray] = {}
        n_tr = len(base_tr)

        if self.config.f05_target_encoding:
            self._te_states = {}
            splits = _make_inner_splits(y_tr, self.config.te_inner_n_splits, seed=fold_seed + 1009)
            for cname, keys in self._supervised_key_sources(base_tr, "te"):
                for m in self.config.te_smoothing:
                    m_tag = f"{m:g}".replace(".", "p")
                    col_name = f"f05_te__{cname}__m{m_tag}"
                    oof_vals = np.empty(n_tr, dtype=np.float64)
                    for in_tr_i, in_va_i in splits:
                        st = _TargetEncoderState.fit(keys.iloc[in_tr_i], y_tr[in_tr_i], smoothing=m)
                        oof_vals[in_va_i] = st.transform(keys.iloc[in_va_i])
                    sup_cols[col_name] = oof_vals
                    self._te_states[col_name] = _TargetEncoderState.fit(keys, y_tr, smoothing=m)

        if self.config.f07_likelihood_ratios:
            self._llr_states = {}
            splits = _make_inner_splits(y_tr, self.config.llr_inner_n_splits, seed=fold_seed + 2017)
            for cname, keys in self._supervised_key_sources(base_tr, "llr"):
                for m in self.config.llr_smoothing:
                    m_tag = f"{m:g}".replace(".", "p")
                    col_name = f"f07_llr__{cname}__m{m_tag}"
                    oof_vals = np.empty(n_tr, dtype=np.float64)
                    for in_tr_i, in_va_i in splits:
                        st = _LikelihoodRatioState.fit(keys.iloc[in_tr_i], y_tr[in_tr_i], smoothing=m)
                        oof_vals[in_va_i] = st.transform(keys.iloc[in_va_i])
                    sup_cols[col_name] = oof_vals
                    self._llr_states[col_name] = _LikelihoodRatioState.fit(keys, y_tr, smoothing=m)

        if not sup_cols:
            return pd.DataFrame(index=base_tr.index)
        return pd.DataFrame(sup_cols, index=base_tr.index)

    def _transform_supervised(self, base_df: pd.DataFrame) -> pd.DataFrame:
        """Transform val/test rows using ONLY full-train-fold fitted F05/F07 states."""
        sup_cols: dict[str, np.ndarray] = {}
        if self.config.f05_target_encoding and self._te_states:
            key_lookup = dict(self._supervised_key_sources(base_df, "te"))
            for col_name, st in self._te_states.items():
                # col_name format: f05_te__<cname>__m<tag>
                cname = col_name[len("f05_te__") :].rsplit("__m", 1)[0]
                sup_cols[col_name] = st.transform(key_lookup[cname])
        if self.config.f07_likelihood_ratios and self._llr_states:
            key_lookup = dict(self._supervised_key_sources(base_df, "llr"))
            for col_name, st in self._llr_states.items():
                cname = col_name[len("f07_llr__") :].rsplit("__m", 1)[0]
                sup_cols[col_name] = st.transform(key_lookup[cname])
        if not sup_cols:
            return pd.DataFrame(index=base_df.index)
        return pd.DataFrame(sup_cols, index=base_df.index)

    def fit_transform_fold(
        self,
        X_tr: pd.DataFrame,
        y_tr: np.ndarray,
        X_in_va: pd.DataFrame | None,
        X_va: pd.DataFrame | None = None,
        X_te: pd.DataFrame | None = None,
        fold_seed: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
        """Fit strictly on (X_tr, y_tr), nested-OOF encode X_tr, and transform val/test."""
        self._validate_raw_columns(X_tr)
        y_arr = np.asarray(y_tr, dtype=np.int8)
        if len(y_arr) != len(X_tr):
            raise ValueError(f"y_tr length ({len(y_arr)}) does not match X_tr length ({len(X_tr)}).")

        if not self.config.any_enabled:
            self._fitted = True
            self.feature_cols_ = list(ALL_RAW_FEATURES)
            self.numeric_feature_cols_ = list(NUMERIC_COLS)
            self.categorical_feature_cols_ = list(CATEGORICAL_COLS)
            return (
                X_tr[ALL_RAW_FEATURES].copy(),
                X_in_va[ALL_RAW_FEATURES].copy() if X_in_va is not None else None,
                X_va[ALL_RAW_FEATURES].copy() if X_va is not None else None,
                X_te[ALL_RAW_FEATURES].copy() if X_te is not None else None,
            )

        self._fit_unsupervised(X_tr)
        tr_unsup, extra_cat_cols = self._transform_unsupervised(X_tr)
        tr_sup = self._fit_transform_supervised_oof(tr_unsup, y_arr, fold_seed=fold_seed)
        tr_out = pd.concat([tr_unsup, tr_sup], axis=1) if not tr_sup.empty else tr_unsup

        self._fitted = True
        self.feature_cols_ = list(tr_out.columns)
        self.categorical_feature_cols_ = list(CATEGORICAL_COLS) + [
            c for c in extra_cat_cols if c in self.feature_cols_
        ]
        cat_set = set(self.categorical_feature_cols_)
        self.numeric_feature_cols_ = [c for c in self.feature_cols_ if c not in cat_set]

        in_va_out = self.transform(X_in_va) if X_in_va is not None else None
        va_out = self.transform(X_va) if X_va is not None else None
        te_out = self.transform(X_te) if X_te is not None else None
        return tr_out, in_va_out, va_out, te_out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform new rows using strictly training-fitted state (never reads targets)."""
        if not self._fitted:
            raise RuntimeError("Phase5FeaturePipeline must be fitted via fit_transform_fold before transform().")
        self._validate_raw_columns(X)
        if not self.config.any_enabled:
            return X[ALL_RAW_FEATURES].copy()
        unsup, _ = self._transform_unsupervised(X)
        sup = self._transform_supervised(unsup)
        out = pd.concat([unsup, sup], axis=1) if not sup.empty else unsup
        return out[self.feature_cols_]


def main() -> None:
    """CLI entrypoint for Phase 5 config validation and local synthetic dry-run."""
    parser = argparse.ArgumentParser(description="Synthetic-only Phase 5 feature pipeline check (DEC-012).")
    parser.add_argument("--config", type=str, default="configs/phase5_features_template.yaml")
    parser.add_argument("--synthetic-check", action="store_true", help="Run a small local synthetic check.")
    args = parser.parse_args()

    cfg = load_feature_config(args.config)
    summary: dict[str, Any] = {
        "config_path": str(args.config),
        "enabled_blocks": cfg.enabled_blocks(),
        "external_data_allowed": False,
        "f08_removed": True,
    }
    if args.synthetic_check:
        from heart_disease_2026.smoke import make_synthetic_heart_dataset

        df = make_synthetic_heart_dataset(n_rows=120, seed=42)
        tr = df.iloc[:90]
        va = df.iloc[90:]
        pipe = Phase5FeaturePipeline(cfg)
        tr_out, _, va_out, _ = pipe.fit_transform_fold(
            tr[ALL_RAW_FEATURES], tr["Heart Disease"].to_numpy(), None, va[ALL_RAW_FEATURES], None, fold_seed=42
        )
        summary["synthetic_check"] = {
            "n_train": int(len(tr_out)),
            "n_val": int(len(va_out)),
            "n_features": int(len(pipe.feature_cols_)),
            "n_categorical_features": int(len(pipe.categorical_feature_cols_)),
            "n_numeric_features": int(len(pipe.numeric_feature_cols_)),
            "raw_13_preserved": all(c in tr_out.columns for c in ALL_RAW_FEATURES),
            "val_index_preserved": bool(va_out.index.equals(va.index)),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import r2_score

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy
)

from baseline_training import (
    get_verified_cv_splits
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

REPORT = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "optimized_consolidation"
)

FIGURES = REPORT / "figures"

OPTIMIZATION = ROOT / "reports" / "optimization"

NATIVE_REPORT = OPTIMIZATION / "catboost_native"

EXPERIMENT = "E06-A"

N = 5540

FOLDS = 5

PREMIUM_THRESHOLD = 2000000

EXPECTED_INDIVIDUALS = 8

EXPECTED_ENSEMBLES = 247

EXPECTED_CANDIDATES = 255

ROW = "Training_Row_Index"

PRICE = "Actual_Price_INR"

PRED = "Predicted_Price_INR"

PREVIOUS_BEST = "Ridge_GB_GBRawF2_Equal"

CURRENT_BEST = "Ridge_GB_GBRawF2_CBNative_Equal"

EXPECTED_PREVIOUS_MAE = 71493.859782539

EXPECTED_CURRENT_MAE = 71305.47147525185


# Alias, directory, model ID, verified MAE

MODELS = [
    (
        "Ridge",
        "ridge",
        "Ridge_F6_log_tuned",
        77134.90478663542
    ),
    (
        "RF",
        "random_forest",
        "Random_Forest_F6_log_tuned",
        78082.22646279757
    ),
    (
        "GB",
        "gradient_boosting",
        "Gradient_Boosting_F5_log_tuned",
        74244.79012628451
    ),
    (
        "XGB",
        "xgboost",
        "XGBoost_F5_log_tuned",
        74849.44940207581
    ),
    (
        "LGBM",
        "lightgbm",
        "LightGBM_F6_log_tuned",
        75445.50137233321
    ),
    (
        "GBRaw",
        "gradient_boosting_raw_f5",
        "Gradient_Boosting_F5_raw_tuned",
        76528.49544349557
    ),
    (
        "GBRawF2",
        "gradient_boosting_raw_f2",
        "Gradient_Boosting_F2_raw_tuned",
        77201.11996098685
    ),
    (
        "CBNative",
        "catboost_native",
        "CatBoost_Native_F6_log_tuned",
        74438.57337923945
    )
]

PRICE_LABELS = [
    "Below 2 Lakh",
    "2-5 Lakh",
    "5-10 Lakh",
    "10-20 Lakh",
    "20 Lakh and Above"
]

PRICE_BINS = [
    0,
    200000,
    500000,
    1000000,
    2000000,
    np.inf
]

PARETO_OBJECTIVES = [
    "Mean_MAE_INR",
    "OOF_RMSE_INR",
    "Premium_MAE_INR"
]


# ==========================================================
# 2. GENERAL UTILITIES
# ==========================================================

def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def save_csv(data, filename):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    path = REPORT / filename

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    data.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def save_json(data, filename):

    (REPORT / filename).write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def fingerprint(paths):

    records = {}

    for path in sorted(set(paths)):

        require(
            path.is_file(),
            f"Missing source: {path}"
        )

        relative = (
            path.resolve()
            .relative_to(ROOT)
            .as_posix()
        )

        records[relative] = sha256_file(path)

    return records


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def close(a, b, tolerance=0.01):

    return np.isclose(
        a,
        b,
        rtol=0,
        atol=tolerance
    )


# ==========================================================
# 3. PREVIOUS EXPERIMENT INTEGRITY
# ==========================================================

def verify_previous_sources():

    manifest_path = (
        NATIVE_REPORT
        / "optimization_source_manifest.csv"
    )

    validation_path = (
        NATIVE_REPORT
        / "optimization_validation.csv"
    )

    recovery_path = (
        NATIVE_REPORT
        / "validation_recovery_manifest.json"
    )

    manifest = pd.read_csv(manifest_path)

    integrity = []

    paths = [
        manifest_path,
        validation_path,
        recovery_path
    ]

    for _, row in manifest.iterrows():

        path = ROOT / row["Relative_Path"]

        require(
            path.is_file(),
            f"Missing previous source: {path}"
        )

        observed = sha256_file(path)

        passed = observed == row["SHA256"]

        require(
            passed,
            f"Previous source changed: {path}"
        )

        paths.append(path)

        integrity.append({
            "Relative_Path": row["Relative_Path"],
            "Expected_SHA256": row["SHA256"],
            "Observed_SHA256": observed,
            "Passed": passed
        })

    validation = pd.read_csv(validation_path)

    require(
        len(validation) == 41,
        "Unexpected Native CatBoost validation count"
    )

    require(
        validation["Passed"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all(),
        "Previous Native CatBoost validation failed"
    )

    recovery = json.loads(
        recovery_path.read_text(
            encoding="utf-8"
        )
    )

    require(
        recovery["Status"]
        == "Recovery completed successfully",
        "Native CatBoost recovery incomplete"
    )

    require(
        recovery["Additional_Model_Fits"] == 0,
        "Unexpected recovery model fits"
    )

    for key in [
        "Individual_Metrics_Unchanged",
        "Ensemble_Metrics_Unchanged",
        "Checkpoint_Files_Unchanged",
        "Final_Validation_Passed"
    ]:

        require(
            recovery[key],
            f"Recovery integrity check failed: {key}"
        )

    for name, expected in (
        recovery["Checkpoint_SHA256"].items()
    ):

        path = (
            NATIVE_REPORT
            / "checkpoints"
            / name
        )

        require(
            sha256_file(path) == expected,
            f"Native CatBoost checkpoint changed: {name}"
        )

        paths.append(path)

    print(
        "[PASS] Previous Native CatBoost "
        "experiment integrity"
    )

    return pd.DataFrame(integrity), paths


# ==========================================================
# 4. LOAD VERIFIED TRAINING DATA AND FOLDS
# ==========================================================

def load_verified_training():

    dataset = load_training_data()

    X, target = prepare_xy(
        dataset,
        configuration="F6"
    )

    X = X.reset_index(drop=True)

    target = target.reset_index(drop=True)

    y = target.to_numpy(dtype=float)

    require(
        X.shape == (N, 29),
        f"Unexpected data shape: {X.shape}"
    )

    require(
        "selling_price" not in X.columns,
        "Target leakage"
    )

    require(
        np.isfinite(y).all()
        and (y > 0).all(),
        "Invalid target values"
    )

    splits = list(
        get_verified_cv_splits(
            X,
            target
        )
    )

    require(
        len(splits) == FOLDS,
        "Expected five outer folds"
    )

    assignments = np.zeros(
        N,
        dtype=int
    )

    for fold, (train, validation) in enumerate(
        splits,
        start=1
    ):

        train = np.asarray(train)

        validation = np.asarray(validation)

        require(
            len(train) == 4432
            and len(validation) == 1108,
            "Unexpected fold sizes"
        )

        require(
            len(
                np.intersect1d(
                    train,
                    validation
                )
            ) == 0,
            "Training-validation overlap"
        )

        require(
            np.array_equal(
                np.sort(
                    np.concatenate([
                        train,
                        validation
                    ])
                ),
                np.arange(N)
            ),
            "Invalid outer fold coverage"
        )

        require(
            (assignments[validation] == 0).all(),
            "Repeated validation assignments"
        )

        assignments[validation] = fold

    require(
        (assignments > 0).all(),
        "Incomplete validation coverage"
    )

    print("[PASS] Verified training data and CV folds")

    return y, assignments


# ==========================================================
# 5. LOAD OPTIMIZED OOF FILES
# ==========================================================

def locate_oof(directory):

    folder = OPTIMIZATION / directory

    for filename in [
        "optimized_oof_predictions.csv",
        "tuned_oof_predictions.csv",
        "ridge_oof_predictions.csv"
    ]:

        path = folder / filename

        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Finalized OOF predictions missing: {folder}"
    )


def normalize_oof(
    frame,
    model_id,
    y,
    folds
):

    frame = frame.copy()

    if "Model_ID" in frame.columns:

        frame = frame.loc[
            frame["Model_ID"] == model_id
        ].copy()

    require(
        len(frame) == N,
        f"Incorrect records: {model_id}"
    )

    row_aliases = [
        ROW,
        "Row_Position",
        "Row_Index",
        "Row_ID",
        "Record_Index"
    ]

    available = [
        column
        for column in row_aliases
        if column in frame.columns
    ]

    require(
        len(available) > 0,
        f"Row identifier missing: {model_id}"
    )

    first = frame[available[0]].to_numpy()

    for column in available[1:]:

        require(
            np.array_equal(
                frame[column].to_numpy(),
                first
            ),
            f"Inconsistent row aliases: {model_id}"
        )

    frame[ROW] = first

    if (
        "Fold" not in frame.columns
        and "Outer_Fold" in frame.columns
    ):

        frame = frame.rename(
            columns={
                "Outer_Fold": "Fold"
            }
        )

    needed = [
        ROW,
        "Fold",
        PRICE,
        PRED
    ]

    require(
        set(needed).issubset(frame.columns),
        f"Missing required OOF columns: {model_id}"
    )

    for column in needed:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise"
        )

        require(
            np.isfinite(frame[column]).all(),
            f"Nonfinite values: {model_id}, {column}"
        )

    frame = frame.sort_values(
        ROW
    ).reset_index(drop=True)

    require(
        np.array_equal(
            frame[ROW],
            np.arange(N)
        ),
        f"OOF row alignment failed: {model_id}"
    )

    require(
        np.array_equal(
            frame["Fold"],
            folds
        ),
        f"Fold alignment failed: {model_id}"
    )

    require(
        np.allclose(
            frame[PRICE],
            y,
            rtol=0,
            atol=0.000001
        ),
        f"Target alignment failed: {model_id}"
    )

    predictions = frame[PRED].to_numpy(
        dtype=float
    )

    require(
        (predictions > 0).all(),
        f"Nonpositive prices: {model_id}"
    )

    return predictions


def load_base_predictions(
    source_paths,
    y,
    folds
):

    predictions = {}

    alias_map = {}

    audit = []

    for alias, directory, model_id, expected in MODELS:

        frame = pd.read_csv(
            source_paths[model_id]
        )

        p = normalize_oof(
            frame,
            model_id,
            y,
            folds
        )

        observed = np.abs(p - y).mean()

        require(
            close(observed, expected),
            f"Historical MAE mismatch: {model_id}"
        )

        predictions[model_id] = p

        alias_map[alias] = model_id

        audit.append({
            "Model_ID": model_id,
            "Alias": alias,
            "Records": len(p),
            "Expected_MAE_INR": expected,
            "Observed_MAE_INR": observed,
            "Difference_INR": observed - expected,
            "Passed": True
        })

        print(
            f"[PASS] {model_id}: "
            f"MAE INR {observed:,.2f}"
        )

    return (
        predictions,
        alias_map,
        pd.DataFrame(audit)
    )


# ==========================================================
# 6. METRICS
# ==========================================================

def metrics(y, p):

    y = np.asarray(y, dtype=float)

    p = np.asarray(p, dtype=float)

    signed_error = p - y

    ae = np.abs(signed_error)

    ape = ae / y * 100

    return {
        "MAE_INR": float(ae.mean()),

        "RMSE_INR": float(
            np.sqrt(
                np.mean(signed_error ** 2)
            )
        ),

        "R2": float(
            r2_score(y, p)
        ),

        "MAPE_Percentage": float(
            ape.mean()
        ),

        "Median_AE_INR": float(
            np.median(ae)
        ),

        "Mean_Error_INR": float(
            signed_error.mean()
        ),

        "Absolute_Mean_Bias_INR": float(
            abs(signed_error.mean())
        ),

        "Within_10_Percent": float(
            (ape <= 10).mean() * 100
        ),

        "Within_20_Percent": float(
            (ape <= 20).mean() * 100
        ),

        "Within_30_Percent": float(
            (ape <= 30).mean() * 100
        ),

        "Severe_Error_Percentage": float(
            (ape > 50).mean() * 100
        ),

        "Underprediction_Percentage": float(
            (signed_error < 0).mean() * 100
        ),

        "Negative_Predictions": int(
            (p < 0).sum()
        ),

        "Zero_Predictions": int(
            (p == 0).sum()
        )
    }


def summarize_candidate(
    model_id,
    candidate_type,
    component_count,
    p,
    y,
    folds
):

    pooled = metrics(y, p)

    fold_rows = []

    for fold in range(1, 6):

        mask = folds == fold

        fold_rows.append({
            "Model_ID": model_id,
            "Fold": fold,
            "Records": int(mask.sum()),
            **metrics(y[mask], p[mask])
        })

    fold_table = pd.DataFrame(fold_rows)

    premium = y >= PREMIUM_THRESHOLD

    premium_metrics = metrics(
        y[premium],
        p[premium]
    )

    summary = {
        "Model_ID": model_id,

        "Candidate_Type": candidate_type,

        "Model_Count": component_count,

        "CV_Folds": FOLDS,

        "Mean_MAE_INR": (
            fold_table["MAE_INR"].mean()
        ),

        "SD_MAE_INR": (
            fold_table["MAE_INR"].std(ddof=1)
        ),

        "Worst_Fold_MAE_INR": (
            fold_table["MAE_INR"].max()
        ),

        "Mean_RMSE_INR": (
            fold_table["RMSE_INR"].mean()
        ),

        "SD_RMSE_INR": (
            fold_table["RMSE_INR"].std(ddof=1)
        ),

        "Mean_R2": (
            fold_table["R2"].mean()
        ),

        "SD_R2": (
            fold_table["R2"].std(ddof=1)
        ),

        "OOF_MAE_INR": pooled["MAE_INR"],

        "OOF_RMSE_INR": pooled["RMSE_INR"],

        "OOF_R2": pooled["R2"],

        "OOF_MAPE_Percentage": (
            pooled["MAPE_Percentage"]
        ),

        "Median_AE_INR": (
            pooled["Median_AE_INR"]
        ),

        "Mean_Error_INR": (
            pooled["Mean_Error_INR"]
        ),

        "Absolute_Mean_Bias_INR": (
            pooled["Absolute_Mean_Bias_INR"]
        ),

        "Within_10_Percent": (
            pooled["Within_10_Percent"]
        ),

        "Within_20_Percent": (
            pooled["Within_20_Percent"]
        ),

        "Within_30_Percent": (
            pooled["Within_30_Percent"]
        ),

        "Severe_Error_Percentage": (
            pooled["Severe_Error_Percentage"]
        ),

        "Underprediction_Percentage": (
            pooled["Underprediction_Percentage"]
        ),

        "Premium_Records": int(premium.sum()),

        "Premium_MAE_INR": (
            premium_metrics["MAE_INR"]
        ),

        "Premium_MAPE_Percentage": (
            premium_metrics["MAPE_Percentage"]
        ),

        "Premium_Mean_Error_INR": (
            premium_metrics["Mean_Error_INR"]
        ),

        "Negative_Predictions": (
            pooled["Negative_Predictions"]
        ),

        "Zero_Predictions": (
            pooled["Zero_Predictions"]
        ),

        "Exploratory_Only": True
    }

    return summary, fold_rows


def rank_table(data):

    table = pd.DataFrame(data)

    if "Rank" in table.columns:

        table = table.drop(columns="Rank")

    table = table.sort_values(
        [
            "Mean_MAE_INR",
            "Model_ID"
        ]
    ).reset_index(drop=True)

    table.insert(
        0,
        "Rank",
        np.arange(1, len(table) + 1)
    )

    return table


# ==========================================================
# 7. RECONSTRUCT ALL EQUAL-WEIGHT ENSEMBLES
# ==========================================================

def reconstruct_candidates(
    base_predictions,
    aliases,
    y,
    folds
):

    summaries = []

    fold_records = []

    weight_records = []

    all_predictions = dict(
        base_predictions
    )

    for model_id, p in base_predictions.items():

        summary, rows = summarize_candidate(
            model_id,
            "Individual",
            1,
            p,
            y,
            folds
        )

        summaries.append(summary)

        fold_records.extend(rows)

    model_aliases = list(aliases)

    combination_count = 0

    for size in range(2, 9):

        for combo in itertools.combinations(
            model_aliases,
            size
        ):

            ensemble_id = (
                "_".join(combo)
                + "_Equal"
            )

            p = np.mean(
                [
                    base_predictions[aliases[a]]
                    for a in combo
                ],
                axis=0
            )

            require(
                np.isfinite(p).all()
                and (p > 0).all(),
                f"Invalid ensemble: {ensemble_id}"
            )

            all_predictions[ensemble_id] = p

            summary, rows = summarize_candidate(
                ensemble_id,
                "Equal_Weight_Ensemble",
                size,
                p,
                y,
                folds
            )

            summary["Includes_Native_CatBoost"] = (
                "CBNative" in combo
            )

            summaries.append(summary)

            fold_records.extend(rows)

            for alias in combo:

                weight_records.append({
                    "Model_ID": ensemble_id,

                    "Alias": alias,

                    "Component_Model_ID": (
                        aliases[alias]
                    ),

                    "Weight": 1 / size
                })

            combination_count += 1

    require(
        combination_count == EXPECTED_ENSEMBLES,
        "Unexpected ensemble count"
    )

    print(
        f"[PASS] Reconstructed "
        f"{combination_count} ensembles"
    )

    return (
        rank_table(summaries),

        pd.DataFrame(fold_records),

        pd.DataFrame(weight_records),

        all_predictions
    )


# ==========================================================
# 8. REPRODUCE PREVIOUS MODEL AND ENSEMBLE RESULTS
# ==========================================================

def reproduce_results(
    current,
    previous
):

    metric_tolerances = {
        "Mean_MAE_INR": 0.01,
        "Mean_RMSE_INR": 0.01,
        "Mean_R2": 1e-8,
        "OOF_MAE_INR": 0.01,
        "OOF_RMSE_INR": 0.01,
        "OOF_R2": 1e-8,
        "OOF_MAPE_Percentage": 1e-8,
        "Premium_MAE_INR": 0.01,
        "Premium_Mean_Error_INR": 0.01,
        "Mean_Error_INR": 0.01,
        "Within_20_Percent": 1e-8,
        "Severe_Error_Percentage": 1e-8
    }

    require(
        previous["Model_ID"].is_unique,
        "Duplicate historical model identifiers"
    )

    previous = previous.set_index(
        "Model_ID"
    )

    rows = []

    for _, row in current.iterrows():

        model_id = row["Model_ID"]

        require(
            model_id in previous.index,
            f"Historical model missing: {model_id}"
        )

        record = {
            "Model_ID": model_id
        }

        checks = []

        for metric, tolerance in (
            metric_tolerances.items()
        ):

            expected = float(
                previous.at[model_id, metric]
            )

            observed = float(row[metric])

            passed = bool(
                close(
                    expected,
                    observed,
                    tolerance
                )
            )

            record[
                f"{metric}_Absolute_Difference"
            ] = abs(
                expected - observed
            )

            checks.append(passed)

        record["Passed"] = all(checks)

        rows.append(record)

    result = pd.DataFrame(rows)

    require(
        result["Passed"].all(),
        "Historical result reproduction failed: "
        + str(
            result.loc[
                ~result["Passed"],
                "Model_ID"
            ].tolist()
        )
    )

    return result


def verify_weights(
    current,
    historical
):

    keys = [
        "Model_ID",
        "Component_Model_ID",
        "Alias"
    ]

    a = current.sort_values(keys).reset_index(
        drop=True
    )

    b = historical.sort_values(keys).reset_index(
        drop=True
    )

    require(
        a[keys].equals(b[keys]),
        "Historical ensemble components mismatch"
    )

    require(
        np.allclose(
            a["Weight"],
            b["Weight"],
            rtol=0,
            atol=1e-12
        ),
        "Historical ensemble weights mismatch"
    )

    return True


# ==========================================================
# 9. RESIDUAL DIVERSITY AND COMPLEMENTARITY
# ==========================================================

def analyze_complementarity(
    base,
    aliases,
    y
):

    residuals = pd.DataFrame({
        alias: y - base[model_id]
        for alias, model_id in aliases.items()
    })

    correlation = residuals.corr()

    pair_records = []

    gain_matrix = pd.DataFrame(
        np.zeros((8, 8)),
        index=list(aliases),
        columns=list(aliases)
    )

    for a, b in itertools.combinations(
        aliases,
        2
    ):

        pa = base[aliases[a]]

        pb = base[aliases[b]]

        blend = (pa + pb) / 2

        mae_a = np.abs(pa - y).mean()

        mae_b = np.abs(pb - y).mean()

        blend_mae = np.abs(blend - y).mean()

        best_mae = min(mae_a, mae_b)

        gain = best_mae - blend_mae

        gain_matrix.loc[a, b] = gain

        gain_matrix.loc[b, a] = gain

        opposite_sign = (
            np.sign(pa - y)
            * np.sign(pb - y)
        ) < 0

        pair_records.append({
            "Model_A": aliases[a],

            "Model_B": aliases[b],

            "Alias_A": a,

            "Alias_B": b,

            "Residual_Correlation": (
                correlation.loc[a, b]
            ),

            "Opposite_Error_Sign_Percentage": (
                opposite_sign.mean() * 100
            ),

            "Best_Component_MAE_INR": best_mae,

            "Equal_Blend_MAE_INR": blend_mae,

            "MAE_Gain_vs_Best_Component_INR": gain,

            "MAE_Improvement_Percentage": (
                gain / best_mae * 100
            ),

            "Beats_Both_Components": (
                blend_mae < best_mae
            )
        })

    pairs = pd.DataFrame(pair_records)

    pairs = pairs.sort_values(
        "MAE_Gain_vs_Best_Component_INR",
        ascending=False
    )

    return correlation, pairs, gain_matrix


# ==========================================================
# 10. PRICE SEGMENT ANALYSIS
# ==========================================================

def analyze_segments(
    all_predictions,
    y
):

    segments = pd.cut(
        y,
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False
    )

    records = []

    for model_id, p in all_predictions.items():

        for label in PRICE_LABELS:

            mask = np.asarray(
                segments == label
            )

            require(
                mask.sum() >= 2,
                f"Insufficient segment records: {label}"
            )

            records.append({
                "Model_ID": model_id,

                "Price_Segment": label,

                "Records": int(mask.sum()),

                **metrics(
                    y[mask],
                    p[mask]
                )
            })

    return pd.DataFrame(records)


# ==========================================================
# 11. PARETO-OPTIMAL CANDIDATE ANALYSIS
# ==========================================================

def identify_pareto_front(ranking):

    objectives = ranking[
        PARETO_OBJECTIVES
    ].to_numpy(dtype=float)

    require(
        np.isfinite(objectives).all(),
        "Invalid Pareto objective values"
    )

    # Candidate i dominates candidate j when i is
    # no worse on every objective and strictly
    # better on at least one objective.

    no_worse = (
        objectives[:, None, :]
        <= objectives[None, :, :]
    ).all(axis=2)

    strictly_better = (
        objectives[:, None, :]
        < objectives[None, :, :]
    ).any(axis=2)

    dominates = (
        no_worse & strictly_better
    )

    dominated = dominates.any(axis=0)

    result = ranking.copy()

    result["Dominated_By_Count"] = (
        dominates.sum(axis=0)
    )

    result["Dominates_Count"] = (
        dominates.sum(axis=1)
    )

    result["Is_Pareto_Optimal"] = (
        ~dominated
    )

    pareto = result.loc[
        result["Is_Pareto_Optimal"]
    ].copy()

    require(
        len(pareto) > 0,
        "Pareto front is unexpectedly empty"
    )

    return result, pareto


# ==========================================================
# 12. EXPLORATORY SHORTLIST
# ==========================================================

def create_shortlist(ranking):

    reasons = {}

    def add(model_id, reason):

        reasons.setdefault(
            model_id,
            []
        ).append(reason)

    individuals = ranking.loc[
        ranking["Candidate_Type"]
        == "Individual"
    ]

    ensembles = ranking.loc[
        ranking["Candidate_Type"]
        == "Equal_Weight_Ensemble"
    ]

    add(
        ranking.iloc[0]["Model_ID"],
        "Lowest overall mean MAE"
    )

    add(
        individuals.iloc[0]["Model_ID"],
        "Best individual model"
    )

    add(
        PREVIOUS_BEST,
        "Previous leading equal-weight ensemble"
    )

    add(
        CURRENT_BEST,
        "Current leading equal-weight ensemble"
    )

    criteria = [
        (
            "OOF_RMSE_INR",
            "Lowest pooled RMSE",
            True
        ),
        (
            "Premium_MAE_INR",
            "Lowest premium vehicle MAE",
            True
        ),
        (
            "OOF_MAPE_Percentage",
            "Lowest MAPE",
            True
        ),
        (
            "Severe_Error_Percentage",
            "Lowest severe error percentage",
            True
        ),
        (
            "SD_MAE_INR",
            "Lowest cross-fold MAE variation",
            True
        ),
        (
            "Absolute_Mean_Bias_INR",
            "Lowest absolute mean bias",
            True
        ),
        (
            "Within_20_Percent",
            "Highest within-20-percent reliability",
            False
        )
    ]

    for column, reason, ascending in criteria:

        best = ranking.sort_values(
            [
                column,
                "Mean_MAE_INR",
                "Model_ID"
            ],
            ascending=[
                ascending,
                True,
                True
            ]
        ).iloc[0]

        add(
            best["Model_ID"],
            reason
        )

    for size in [2, 3]:

        group = ensembles.loc[
            ensembles["Model_Count"] == size
        ]

        add(
            group.iloc[0]["Model_ID"],
            f"Best compact {size}-model ensemble"
        )

    shortlist = ranking.loc[
        ranking["Model_ID"].isin(reasons)
    ].copy()

    shortlist["Selection_Reason"] = (
        shortlist["Model_ID"].map(
            lambda model_id: "; ".join(
                reasons[model_id]
            )
        )
    )

    shortlist["Final_Model_Selected"] = False

    return shortlist


# ==========================================================
# 13. SHORTLIST PAIRED COMPARISONS
# ==========================================================

def compare_shortlist(
    shortlist,
    all_predictions,
    y,
    folds,
    best_individual
):

    reference_ids = [
        best_individual,
        PREVIOUS_BEST
    ]

    rows = []

    premium = y >= PREMIUM_THRESHOLD

    for model_id in shortlist["Model_ID"]:

        p = all_predictions[model_id]

        ae = np.abs(p - y)

        for reference_id in reference_ids:

            if model_id == reference_id:
                continue

            reference = all_predictions[
                reference_id
            ]

            reference_ae = np.abs(
                reference - y
            )

            delta = reference_ae - ae

            fold_deltas = [
                delta[folds == fold].mean()
                for fold in range(1, 6)
            ]

            rows.append({
                "Model_ID": model_id,

                "Reference_Model": reference_id,

                "Mean_AE_Reduction_INR": (
                    delta.mean()
                ),

                "Vehicles_Improved_Percentage": (
                    (delta > 0).mean() * 100
                ),

                "Folds_Improved": sum(
                    value > 0
                    for value in fold_deltas
                ),

                "Premium_MAE_Reduction_INR": (
                    delta[premium].mean()
                ),

                "Descriptive_Comparison_Only": True
            })

    return pd.DataFrame(rows)


def shortlist_predictions(
    shortlist,
    all_predictions,
    y,
    folds
):

    records = []

    for model_id in shortlist["Model_ID"]:

        p = all_predictions[model_id]

        error = p - y

        records.append(pd.DataFrame({
            "Model_ID": model_id,

            ROW: np.arange(N),

            "Fold": folds,

            PRICE: y,

            PRED: p,

            "Residual_INR": -error,

            "Error_INR": error,

            "Absolute_Error_INR": np.abs(error),

            "Percentage_Error": (
                np.abs(error) / y * 100
            )
        }))

    return pd.concat(
        records,
        ignore_index=True
    )


# ==========================================================
# 14. RESEARCH FIGURES
# ==========================================================

def create_figures(
    ranking,
    ensembles,
    pareto,
    shortlist,
    folds,
    segments,
    correlation,
    gain_matrix,
    count_summary
):

    sns.set_theme(style="whitegrid")

    def bars(data, metric, title, filename):

        plt.figure(
            figsize=(12, max(5, len(data) * 0.45))
        )

        sns.barplot(
            data=data,
            x=metric,
            y="Model_ID",
            color="steelblue"
        )

        plt.title(title)

        save_figure(filename)

    # 01. Top ensemble leaderboard

    bars(
        ensembles.head(15),
        "Mean_MAE_INR",
        "Top 15 Optimized Equal-Weight Ensembles",
        "01_top_ensemble_ranking.png"
    )

    # 02. Overall versus premium MAE

    plt.figure(figsize=(10, 7))

    plt.scatter(
        ranking["Mean_MAE_INR"],
        ranking["Premium_MAE_INR"],
        alpha=0.35,
        label="All candidates"
    )

    plt.scatter(
        pareto["Mean_MAE_INR"],
        pareto["Premium_MAE_INR"],
        color="darkorange",
        label="3-objective Pareto front"
    )

    plt.xlabel("Mean CV MAE (INR)")

    plt.ylabel("Premium MAE (INR)")

    plt.legend()

    plt.title("Overall and Premium Error Trade-Off")

    save_figure(
        "02_pareto_premium_tradeoff.png"
    )

    # 03. MAE versus pooled RMSE

    plt.figure(figsize=(10, 7))

    plt.scatter(
        ranking["Mean_MAE_INR"],
        ranking["OOF_RMSE_INR"],
        alpha=0.5
    )

    plt.scatter(
        pareto["Mean_MAE_INR"],
        pareto["OOF_RMSE_INR"],
        color="darkorange"
    )

    plt.xlabel("Mean CV MAE (INR)")

    plt.ylabel("Pooled OOF RMSE (INR)")

    plt.title("MAE and RMSE Trade-Off")

    save_figure(
        "03_mae_rmse_tradeoff.png"
    )

    # 04. Residual correlation

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,

        annot=True,

        fmt=".3f",

        cmap="coolwarm",

        vmin=-1,

        vmax=1
    )

    plt.title("Optimized Base Model Residual Correlation")

    save_figure(
        "04_residual_correlation.png"
    )

    # 05. Ensemble size analysis

    plt.figure(figsize=(10, 6))

    plt.plot(
        count_summary["Model_Count"],
        count_summary["Best_MAE_INR"],
        marker="o",
        label="Best"
    )

    plt.plot(
        count_summary["Model_Count"],
        count_summary["Median_MAE_INR"],
        marker="s",
        label="Median"
    )

    plt.xlabel("Number of Component Models")

    plt.ylabel("Mean CV MAE (INR)")

    plt.legend()

    plt.title("Ensemble Size and Predictive Performance")

    save_figure(
        "05_ensemble_size_analysis.png"
    )

    # 06. Shortlist fold stability

    ids = shortlist["Model_ID"].tolist()

    fold_matrix = folds.loc[
        folds["Model_ID"].isin(ids)
    ].pivot(
        index="Model_ID",
        columns="Fold",
        values="MAE_INR"
    ).reindex(ids)

    plt.figure(
        figsize=(11, max(6, len(ids) * 0.55))
    )

    sns.heatmap(
        fold_matrix,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd"
    )

    plt.title("Shortlisted Candidate Fold MAE")

    save_figure(
        "06_shortlist_fold_stability.png"
    )

    # 07. Segment performance

    segment_matrix = segments.loc[
        segments["Model_ID"].isin(ids)
    ].pivot(
        index="Model_ID",
        columns="Price_Segment",
        values="MAE_INR"
    ).reindex(
        index=ids,
        columns=PRICE_LABELS
    )

    plt.figure(
        figsize=(13, max(6, len(ids) * 0.55))
    )

    sns.heatmap(
        segment_matrix,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd"
    )

    plt.title("Shortlisted Candidate Price Segment MAE")

    save_figure(
        "07_shortlist_price_segments.png"
    )

    # 08. Severe errors

    bars(
        shortlist.sort_values(
            "Severe_Error_Percentage"
        ),
        "Severe_Error_Percentage",
        "Shortlist Severe Prediction Errors",
        "08_shortlist_severe_errors.png"
    )

    # 09. Signed prediction bias

    bars(
        shortlist.sort_values(
            "Mean_Error_INR"
        ),
        "Mean_Error_INR",
        "Shortlist Mean Signed Prediction Error",
        "09_shortlist_prediction_bias.png"
    )

    # 10. Pairwise ensemble complementarity

    plt.figure(figsize=(11, 9))

    sns.heatmap(
        gain_matrix,

        annot=True,

        fmt=".0f",

        cmap="RdYlGn",

        center=0
    )

    plt.title(
        "Two-Model Blend MAE Gain "
        "Compared with the Better Component"
    )

    save_figure(
        "10_pairwise_ensemble_complementarity.png"
    )


# ==========================================================
# 15. MAIN EXPERIMENT
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    REPORT.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES.mkdir(
        exist_ok=True
    )

    print("=" * 80)

    print("INTELLIGENT USED CAR PRICE PREDICTION")

    print(
        "PHASE 7.2A: OPTIMIZED ENSEMBLE CONSOLIDATION"
    )

    print("=" * 80)

    # ------------------------------------------------------
    # Verify previous Native CatBoost experiment.
    # ------------------------------------------------------

    previous_integrity, previous_paths = (
        verify_previous_sources()
    )

    source_paths = {
        model_id: locate_oof(directory)
        for alias, directory, model_id, expected
        in MODELS
    }

    historical_individual_path = (
        NATIVE_REPORT
        / "individual_model_comparison.csv"
    )

    historical_ensemble_path = (
        NATIVE_REPORT
        / "exploratory_ensemble_analysis.csv"
    )

    historical_weights_path = (
        NATIVE_REPORT
        / "exploratory_ensemble_weights.csv"
    )

    paths = [
        Path(__file__),

        ROOT
        / "data"
        / "processed"
        / "train_physics_validated_features.csv",

        ROOT
        / "src"
        / "preprocessing_pipeline.py",

        ROOT
        / "src"
        / "baseline_training.py",

        historical_individual_path,

        historical_ensemble_path,

        historical_weights_path,

        *source_paths.values(),

        *previous_paths
    ]

    before = fingerprint(paths)

    # ------------------------------------------------------
    # Load training targets and verified folds.
    # ------------------------------------------------------

    y, assignments = load_verified_training()

    base, aliases, base_audit = (
        load_base_predictions(
            source_paths,
            y,
            assignments
        )
    )

    historical_individual = pd.read_csv(
        historical_individual_path
    )

    historical_ensemble = pd.read_csv(
        historical_ensemble_path
    )

    historical_weights = pd.read_csv(
        historical_weights_path
    )

    require(
        len(historical_ensemble) == 247,
        "Historical ensemble count mismatch"
    )

    require(
        len(base) == 8,
        "Expected eight optimized base models"
    )

    require(
        before == fingerprint(paths),
        "Source change during preflight"
    )

    print("\nPREFLIGHT CHECKS PASSED")

    print("Training records: 5540")

    print("Optimized base models: 8")

    print("Base OOF predictions: 44320")

    print("Historical ensembles: 247")

    print("Expected total candidates: 255")

    print("Additional model fits: 0")

    if args.preflight:

        print("\nPREFLIGHT COMPLETED SUCCESSFULLY")

        return

    # ------------------------------------------------------
    # Reconstruct all candidates.
    # ------------------------------------------------------

    (
        ranking,
        fold_records,
        weights,
        all_predictions
    ) = reconstruct_candidates(
        base,
        aliases,
        y,
        assignments
    )

    individuals = rank_table(
        ranking.loc[
            ranking["Candidate_Type"]
            == "Individual"
        ]
    )

    ensembles = rank_table(
        ranking.loc[
            ranking["Candidate_Type"]
            == "Equal_Weight_Ensemble"
        ]
    )

    require(
        set(ensembles["Model_ID"])
        == set(historical_ensemble["Model_ID"]),
        "Historical ensemble identifiers mismatch"
    )

    individual_reproduction = reproduce_results(
        individuals,
        historical_individual
    )

    ensemble_reproduction = reproduce_results(
        ensembles,
        historical_ensemble
    )

    weights_reproduced = verify_weights(
        weights,
        historical_weights
    )

    print(
        "[PASS] All individual and ensemble "
        "benchmarks reproduced"
    )

    # ------------------------------------------------------
    # Analyze model complementarity.
    # ------------------------------------------------------

    correlation, pairs, gain_matrix = (
        analyze_complementarity(
            base,
            aliases,
            y
        )
    )

    segments = analyze_segments(
        all_predictions,
        y
    )

    # ------------------------------------------------------
    # Pareto analysis and shortlist.
    # ------------------------------------------------------

    ranking, pareto = identify_pareto_front(
        ranking
    )

    shortlist = create_shortlist(
        ranking
    )

    best_individual = individuals.iloc[0]

    best_ensemble = ensembles.iloc[0]

    previous_best = ensembles.loc[
        ensembles["Model_ID"] == PREVIOUS_BEST
    ].iloc[0]

    paired = compare_shortlist(
        shortlist,
        all_predictions,
        y,
        assignments,
        best_individual["Model_ID"]
    )

    shortlist_oof = shortlist_predictions(
        shortlist,
        all_predictions,
        y,
        assignments
    )

    # ------------------------------------------------------
    # Ensemble size analysis.
    # ------------------------------------------------------

    count_summary = (
        ensembles.groupby(
            "Model_Count",
            as_index=False
        )
        .agg(
            Ensembles=(
                "Model_ID",
                "count"
            ),

            Best_MAE_INR=(
                "Mean_MAE_INR",
                "min"
            ),

            Median_MAE_INR=(
                "Mean_MAE_INR",
                "median"
            ),

            Mean_MAE_INR=(
                "Mean_MAE_INR",
                "mean"
            ),

            Worst_MAE_INR=(
                "Mean_MAE_INR",
                "max"
            ),

            Best_Premium_MAE_INR=(
                "Premium_MAE_INR",
                "min"
            )
        )
    )

    # ------------------------------------------------------
    # Fold winner analysis.
    # ------------------------------------------------------

    fold_winners = []

    for fold, group in fold_records.groupby(
        "Fold"
    ):

        best = group.sort_values(
            [
                "MAE_INR",
                "Model_ID"
            ]
        ).iloc[0]

        fold_winners.append({
            "Fold": fold,

            "Best_Candidate": best["Model_ID"],

            "MAE_INR": best["MAE_INR"],

            "RMSE_INR": best["RMSE_INR"],

            "R2": best["R2"],

            "Exploratory_Only": True
        })

    fold_winners = pd.DataFrame(
        fold_winners
    )

    # ------------------------------------------------------
    # Validation tests.
    # ------------------------------------------------------

    native_count = int(
        ensembles[
            "Includes_Native_CatBoost"
        ].sum()
    )

    tests = {
        "Expected training record count":
            len(y) == 5540,

        "Previous sources verified":
            previous_integrity["Passed"].all(),

        "Eight optimized individual models":
            len(individuals) == 8,

        "Complete base OOF predictions":
            sum(len(p) for p in base.values())
            == 44320,

        "Base benchmark reproduction":
            base_audit["Passed"].all(),

        "Individual historical metrics reproduced":
            individual_reproduction["Passed"].all(),

        "Expected ensemble count":
            len(ensembles) == 247,

        "Expected total candidate count":
            len(ranking) == 255,

        "Unique candidate identifiers":
            ranking["Model_ID"].is_unique,

        "All ensemble metrics reproduced":
            ensemble_reproduction["Passed"].all(),

        "Historical ensemble weights reproduced":
            weights_reproduced,

        "Ensemble weights sum to one":
            np.allclose(
                weights.groupby(
                    "Model_ID"
                )["Weight"].sum(),
                1
            ),

        "Expected Native CatBoost ensembles":
            native_count == 127,

        "Complete candidate fold metrics":
            len(fold_records) == 255 * 5,

        "Five folds per candidate":
            (
                fold_records.groupby(
                    "Model_ID"
                )["Fold"].nunique() == 5
            ).all(),

        "Complete candidate price segments":
            len(segments) == 255 * 5,

        "Price segment coverage":
            (
                segments.groupby(
                    "Model_ID"
                )["Records"].sum() == N
            ).all(),

        "Expected pairwise comparisons":
            len(pairs) == 28,

        "Finite residual correlations":
            np.isfinite(
                correlation.to_numpy()
            ).all(),

        "Correlation matrix symmetric":
            np.allclose(
                correlation,
                correlation.T
            ),

        "Correlation diagonal equals one":
            np.allclose(
                np.diag(correlation),
                1
            ),

        "Complete OOF candidate coverage":
            all(
                len(p) == N
                for p in all_predictions.values()
            ),

        "Finite predictions":
            all(
                np.isfinite(p).all()
                for p in all_predictions.values()
            ),

        "Positive predictions":
            all(
                (p > 0).all()
                for p in all_predictions.values()
            ),

        "Mean and pooled MAE agreement":
            np.allclose(
                ranking["Mean_MAE_INR"],
                ranking["OOF_MAE_INR"]
            ),

        "Previous best ensemble reproduced":
            close(
                previous_best["Mean_MAE_INR"],
                EXPECTED_PREVIOUS_MAE
            ),

        "Current best ensemble identity reproduced":
            best_ensemble["Model_ID"] == CURRENT_BEST,

        "Current best ensemble MAE reproduced":
            close(
                best_ensemble["Mean_MAE_INR"],
                EXPECTED_CURRENT_MAE
            ),

        "Nonempty valid Pareto front":
            len(pareto) > 0
            and (
                pareto["Dominated_By_Count"] == 0
            ).all(),

        "Best overall candidate on Pareto front":
            bool(
                ranking.iloc[0]["Is_Pareto_Optimal"]
            ),

        "Unique shortlisted candidates":
            shortlist["Model_ID"].is_unique,

        "Shortlist OOF coverage":
            len(shortlist_oof)
            == len(shortlist) * N,

        "Both benchmark ensembles shortlisted":
            {
                PREVIOUS_BEST,
                CURRENT_BEST
            }.issubset(
                shortlist["Model_ID"]
            ),

        "Shortlist residual reconstruction":
            np.allclose(
                shortlist_oof["Residual_INR"],
                shortlist_oof[PRICE]
                - shortlist_oof[PRED]
            ),

        "Ensemble count by model size":
            count_summary["Ensembles"].sum() == 247,

        "Source fingerprints unchanged":
            before == fingerprint(paths)
    }

    validation = pd.DataFrame([
        {
            "Test": name,
            "Passed": bool(passed)
        }
        for name, passed in tests.items()
    ])

    save_csv(
        validation,
        "consolidation_validation.csv"
    )

    require(
        validation["Passed"].all(),
        "Consolidation validation failed: "
        + str(
            validation.loc[
                ~validation["Passed"],
                "Test"
            ].tolist()
        )
    )

    # ------------------------------------------------------
    # Save research tables.
    # ------------------------------------------------------

    reports = {
        "optimized_individual_ranking.csv":
            individuals,

        "equal_weight_ensemble_ranking.csv":
            ensembles,

        "complete_candidate_ranking.csv":
            ranking,

        "candidate_fold_metrics.csv":
            fold_records,

        "candidate_price_segment_metrics.csv":
            segments,

        "ensemble_component_weights.csv":
            weights,

        "base_prediction_validation.csv":
            base_audit,

        "individual_reproducibility.csv":
            individual_reproduction,

        "ensemble_reproducibility.csv":
            ensemble_reproduction,

        "pairwise_residual_complementarity.csv":
            pairs,

        "pareto_optimal_candidates.csv":
            pareto,

        "shortlisted_candidates.csv":
            shortlist,

        "shortlist_paired_comparisons.csv":
            paired,

        "shortlist_oof_predictions.csv":
            shortlist_oof,

        "ensemble_model_count_summary.csv":
            count_summary,

        "fold_winner_analysis.csv":
            fold_winners,

        "previous_source_integrity.csv":
            previous_integrity
    }

    for filename, frame in reports.items():

        save_csv(
            frame,
            filename
        )

    correlation.to_csv(
        REPORT
        / "base_model_residual_correlation.csv"
    )

    gain_matrix.to_csv(
        REPORT
        / "pairwise_blend_mae_gain_matrix.csv"
    )

    save_csv(
        [
            {
                "Relative_Path": path,
                "SHA256": value
            }
            for path, value in before.items()
        ],
        "consolidation_source_manifest.csv"
    )

    save_json(
        {
            "Experiment": EXPERIMENT,

            "Training_Records": N,

            "Base_Models": list(base),

            "Ensemble_Method": "Equal Weight",

            "Primary_Metric": "Mean_MAE_INR",

            "Pareto_Objectives": PARETO_OBJECTIVES,

            "Premium_Threshold_INR": (
                PREMIUM_THRESHOLD
            ),

            "Exploratory_Only": True,

            "Additional_Model_Fits": 0,

            "Reserved_Test_Accessed": False,

            "Final_Model_Selected": False
        },
        "consolidation_settings.json"
    )

    # ------------------------------------------------------
    # Create figures.
    # ------------------------------------------------------

    create_figures(
        ranking,
        ensembles,
        pareto,
        shortlist,
        fold_records,
        segments,
        correlation,
        gain_matrix,
        count_summary
    )

    # ------------------------------------------------------
    # Build experiment summary.
    # ------------------------------------------------------

    best_mae = float(
        best_ensemble["Mean_MAE_INR"]
    )

    old_mae = float(
        previous_best["Mean_MAE_INR"]
    )

    individual_mae = float(
        best_individual["Mean_MAE_INR"]
    )

    best_premium = ranking.sort_values(
        [
            "Premium_MAE_INR",
            "Mean_MAE_INR"
        ]
    ).iloc[0]

    best_rmse = ranking.sort_values(
        [
            "OOF_RMSE_INR",
            "Mean_MAE_INR"
        ]
    ).iloc[0]

    require(
        before == fingerprint(paths),
        "Source inputs changed during reporting"
    )

    summary = {
        "Experiment": EXPERIMENT,

        "Training Records": N,

        "Optimized Individual Models": len(
            individuals
        ),

        "Base OOF Predictions": N * len(base),

        "Equal-Weight Ensembles": len(
            ensembles
        ),

        "Total Candidate Configurations": len(
            ranking
        ),

        "Ensemble Reproduction Tests Passed": int(
            ensemble_reproduction["Passed"].sum()
        ),

        "Native CatBoost Ensembles": native_count,

        "Pairwise Residual Comparisons": len(
            pairs
        ),

        "Candidate Fold Records": len(
            fold_records
        ),

        "Candidate Segment Records": len(
            segments
        ),

        "Pareto Optimal Candidates": len(
            pareto
        ),

        "Shortlisted Candidates": len(
            shortlist
        ),

        "Best Individual Model": (
            best_individual["Model_ID"]
        ),

        "Best Individual MAE INR": individual_mae,

        "Best Exploratory Ensemble": (
            best_ensemble["Model_ID"]
        ),

        "Best Ensemble MAE INR": best_mae,

        "Best Ensemble OOF R2": (
            best_ensemble["OOF_R2"]
        ),

        "Best Ensemble OOF RMSE INR": (
            best_ensemble["OOF_RMSE_INR"]
        ),

        "Best Ensemble MAPE Percentage": (
            best_ensemble["OOF_MAPE_Percentage"]
        ),

        "Best Ensemble Premium MAE INR": (
            best_ensemble["Premium_MAE_INR"]
        ),

        "Best Ensemble Within 20 Percent": (
            best_ensemble["Within_20_Percent"]
        ),

        "Best Ensemble Severe Error Percentage": (
            best_ensemble["Severe_Error_Percentage"]
        ),

        "Previous Best Ensemble MAE INR": old_mae,

        "Improvement vs Previous Ensemble Percentage": (
            100 * (1 - best_mae / old_mae)
        ),

        "Improvement vs Best Individual Percentage": (
            100 * (1 - best_mae / individual_mae)
        ),

        "Best Premium Candidate": (
            best_premium["Model_ID"]
        ),

        "Minimum Premium MAE INR": (
            best_premium["Premium_MAE_INR"]
        ),

        "Best RMSE Candidate": (
            best_rmse["Model_ID"]
        ),

        "Minimum OOF RMSE INR": (
            best_rmse["OOF_RMSE_INR"]
        ),

        "Validation Tests Passed": int(
            validation["Passed"].sum()
        ),

        "Research Figures Generated": 10,

        "Source Fingerprints Verified": len(
            before
        ),

        "Additional Models Trained": 0,

        "Learned Weights Optimized": False,

        "Stacking Performed": False,

        "Dataset Modified": False,

        "Previous Reports Modified": False,

        "Reserved Test Dataset Accessed": False,

        "Final Model Selected": False,

        "Final Ensemble Selected": False,

        "Production Model Saved": False,

        "Total Runtime Seconds": (
            time.perf_counter() - start
        )
    }

    summary_table = pd.DataFrame(
        summary.items(),
        columns=["Metric", "Value"]
    )

    save_csv(
        summary_table,
        "consolidation_summary.csv"
    )

    # ------------------------------------------------------
    # Research documentation.
    # ------------------------------------------------------

    report = (
        "# Optimized Ensemble Consolidation\n\n"

        "## Experiment Summary\n\n"

        + "\n".join(
            f"- **{key}:** {value}"
            for key, value in summary.items()
        )

        + "\n\n"

        "## Methodology\n\n"

        "Eight optimized base-model OOF prediction "
        "vectors were aligned using the original "
        "training-row identifiers, observed targets "
        "and verified outer fold assignments. "
        "All 247 equal-weight ensembles were "
        "reconstructed and checked against the "
        "previous Native CatBoost optimization "
        "experiment.\n\n"

        "Pareto analysis minimized mean CV MAE, "
        "pooled OOF RMSE and premium-segment MAE. "
        "Model stability, signed prediction bias, "
        "relative errors and severe errors were "
        "used for additional descriptive comparison "
        "and exploratory candidate shortlisting.\n\n"

        "## Research Limitations\n\n"

        "The same training OOF predictions were "
        "used to compare and shortlist candidates. "
        "Therefore, their relative rankings are "
        "exploratory and may contain selection "
        "optimism. No learned ensemble weights, "
        "stacking meta-models or adaptive routing "
        "rules were fitted. Independent final "
        "evaluation remains necessary.\n\n"

        "No reserved test dataset was accessed "
        "and no additional models were trained.\n"
    )

    (
        REPORT
        / "OPTIMIZED_ENSEMBLE_CONSOLIDATION_REPORT.md"
    ).write_text(
        report,
        encoding="utf-8"
    )

    # ------------------------------------------------------
    # Print final results.
    # ------------------------------------------------------

    print("\n" + "=" * 80)

    print("FINAL CONSOLIDATION SUMMARY")

    print("=" * 80)

    print(
        summary_table.to_string(
            index=False
        )
    )

    print("\nTOP 10 ENSEMBLES")

    print(
        ensembles[
            [
                "Rank",
                "Model_ID",
                "Mean_MAE_INR",
                "OOF_R2",
                "Premium_MAE_INR"
            ]
        ].head(10).to_string(
            index=False
        )
    )

    print("\nPARETO-OPTIMAL CANDIDATES")

    print(
        pareto[
            [
                "Model_ID",
                "Mean_MAE_INR",
                "OOF_RMSE_INR",
                "Premium_MAE_INR"
            ]
        ].to_string(index=False)
    )

    print("\nSHORTLISTED CANDIDATES")

    print(
        shortlist[
            [
                "Model_ID",
                "Mean_MAE_INR",
                "Selection_Reason"
            ]
        ].to_string(index=False)
    )

    print("\nReports saved to:")

    print(REPORT)

    print("\nAdditional model fits: 0")

    print("Reserved test dataset untouched.")

    print("=" * 80)

    print(
        "PHASE 7.2A COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)


if __name__ == "__main__":

    main()

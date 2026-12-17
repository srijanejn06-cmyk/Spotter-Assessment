"""Train, validate, and generate freight-rate assessment predictions."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
TRAIN_FILE = DATA_DIR / "train-test.txt"
VALIDATION_FILE = DATA_DIR / "validation.txt"
TEMPLATE_FILE = DATA_DIR / "validation-predictions-template.txt"
DECEMBER_FILE = DATA_DIR / "december_chart_inputs.csv"

TARGET = "posted_rate"
CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment"]
NUMERIC_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "days_since_start",
    "month_sin",
    "month_cos",
    "weekday_sin",
    "weekday_cos",
    "day_of_month",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
HOLDOUT_START = pd.Timestamp("2025-10-01")
HOLDOUT_END = pd.Timestamp("2025-11-01")


def parse_dates(values: pd.Series) -> pd.Series:
    """Parse the source's day-month-year dates and the December ISO dates."""
    text = values.astype(str)
    parsed = pd.to_datetime(text, format="%d-%m-%Y", errors="coerce")
    remaining = parsed.isna()
    parsed.loc[remaining] = pd.to_datetime(
        text.loc[remaining], format="%Y-%m-%d", errors="coerce"
    )
    if parsed.isna().any():
        examples = text.loc[parsed.isna()].head(5).tolist()
        raise ValueError(f"Unrecognized dates in input: {examples}")
    return parsed


def load_tabular_source(path: Path) -> pd.DataFrame:
    """Read the provided TSV files without changing their original extensions."""
    return pd.read_csv(path, sep="\t")


def make_coordinate_lookup(train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Build stable city-coordinate fallbacks for chart rows without coordinates."""
    lookup: dict[str, dict[str, float]] = {}
    for role, city_column, coordinate_columns in (
        ("pickup", "pickup", ("pickup_lat", "pickup_lon")),
        ("delivery", "delivery", ("delivery_lat", "delivery_lon")),
    ):
        grouped = train.groupby(city_column)[list(coordinate_columns)].median()
        lookup[role] = {
            city: values
            for city, values in grouped.to_dict(orient="index").items()
        }
    return lookup


def build_features(
    frame: pd.DataFrame,
    coordinate_lookup: dict[str, dict[str, dict[str, float]]],
) -> pd.DataFrame:
    """Select prediction features and derive calendar and coordinate fallbacks."""
    result = frame.copy()
    result["date"] = parse_dates(result["date"])

    for column in CATEGORICAL_FEATURES:
        if column not in result:
            result[column] = np.nan
        result[column] = result[column].fillna("__missing__").astype(str)

    for column in NUMERIC_FEATURES:
        if column not in result:
            result[column] = np.nan

    for role, city_column in (("pickup", "pickup"), ("delivery", "delivery")):
        city_coordinates = result[city_column].map(coordinate_lookup[role])
        latitude_column = f"{role}_lat"
        longitude_column = f"{role}_lon"
        result[latitude_column] = result[latitude_column].fillna(
            city_coordinates.map(
                lambda coordinates: coordinates[latitude_column]
                if isinstance(coordinates, dict)
                else np.nan
            )
        )
        result[longitude_column] = result[longitude_column].fillna(
            city_coordinates.map(
                lambda coordinates: coordinates[longitude_column]
                if isinstance(coordinates, dict)
                else np.nan
            )
        )

    # A negative freight weight is physically invalid; keep its row and let the
    # fitted median imputer handle the missing feature value.
    result.loc[result["weight"] < 0, "weight"] = np.nan
    dates = result["date"]
    result["days_since_start"] = (dates - pd.Timestamp("2025-01-01")).dt.days
    month_angle = 2 * math.pi * (dates.dt.month - 1) / 12
    weekday_angle = 2 * math.pi * dates.dt.dayofweek / 7
    result["month_sin"] = np.sin(month_angle)
    result["month_cos"] = np.cos(month_angle)
    result["weekday_sin"] = np.sin(weekday_angle)
    result["weekday_cos"] = np.cos(weekday_angle)
    result["day_of_month"] = dates.dt.day

    features = result[FEATURE_COLUMNS].copy()
    if "load_id" in features.columns:
        raise AssertionError("load_id must not be used as a model feature")
    return features


def make_model(name: str) -> Pipeline:
    """Create one candidate pipeline with consistent imputation and encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.0,
    )

    estimators = {
        "Ridge": Ridge(alpha=10.0),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            learning_rate=0.08,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features=0.9,
            n_jobs=-1,
            random_state=42,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.9,
            n_jobs=-1,
            random_state=42,
        ),
    }
    try:
        estimator = estimators[name]
    except KeyError as error:
        raise ValueError(f"Unknown model: {name}") from error
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def chronological_split(
    dates: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Use October 2025, the last complete training month, as a time holdout."""
    train_mask = dates < HOLDOUT_START
    validation_mask = (dates >= HOLDOUT_START) & (dates < HOLDOUT_END)
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("The chronological split requires Jan-Sep and October data.")
    if dates.loc[train_mask].max() >= dates.loc[validation_mask].min():
        raise AssertionError("Time-based split overlaps or is out of chronological order")
    return train_mask.to_numpy(), validation_mask.to_numpy()


def compare_models(
    features: pd.DataFrame,
    target: pd.Series,
    dates: pd.Series,
) -> tuple[pd.DataFrame, str]:
    train_mask, validation_mask = chronological_split(dates)
    x_train = features.loc[train_mask]
    x_validation = features.loc[validation_mask]
    y_train = target.loc[train_mask]
    y_validation = target.loc[validation_mask]
    results: list[dict[str, float | str]] = []

    for name in ("Ridge", "HistGradientBoosting", "RandomForest", "ExtraTrees"):
        model = make_model(name)
        model.fit(x_train, y_train)
        prediction = model.predict(x_validation)
        results.append(
            {
                "model": name,
                "MAE": mean_absolute_error(y_validation, prediction),
                "RMSE": mean_squared_error(y_validation, prediction) ** 0.5,
                "R2": r2_score(y_validation, prediction),
            }
        )

    comparison = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    selected_model = str(comparison.loc[0, "model"])
    return comparison, selected_model


def build_quality_summary(
    train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """Collect measurable data-quality findings without dropping observations."""
    rows = []
    for name, frame in (("training", train), ("validation", validation)):
        dates = parse_dates(frame["date"])
        rows.append(
            {
                "dataset": name,
                "rows": len(frame),
                "duplicate_rows": int(frame.duplicated().sum()),
                "duplicate_load_ids": int(frame["load_id"].duplicated().sum()),
                "missing_cells": int(frame.isna().sum().sum()),
                "missing_weight": int(frame["weight"].isna().sum()),
                "negative_weight": int((frame["weight"] < 0).sum()),
                "missing_market_index": int(frame["market_index"].isna().sum()),
                "date_start": dates.min().date().isoformat(),
                "date_end": dates.max().date().isoformat(),
            }
        )
        for column in ("distance", "weight", "quote_signal"):
            values = frame[column].dropna()
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            rows[-1][f"{column}_iqr_outliers"] = int(
                ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()
            )

    target = train[TARGET]
    q1, q3 = target.quantile([0.25, 0.75])
    target_iqr = q3 - q1
    target_outliers = int(
        ((target < q1 - 1.5 * target_iqr) | (target > q3 + 1.5 * target_iqr)).sum()
    )
    unseen_cities = sorted(
        (set(validation["pickup"]) | set(validation["delivery"]))
        - (set(train["pickup"]) | set(train["delivery"]))
    )
    train_dates = parse_dates(train["date"])
    monthly_patterns = (
        train.assign(month=train_dates.dt.to_period("M").astype(str))
        .groupby("month")
        .agg(
            rows=(TARGET, "size"),
            mean_rate=(TARGET, "mean"),
            median_rate=(TARGET, "median"),
            mean_distance=("distance", "mean"),
            mean_market_index=("market_index", "mean"),
        )
    )
    quality: dict[str, object] = {
        "training_rows": len(train),
        "validation_rows": len(validation),
        "training_target_mean": float(target.mean()),
        "training_target_median": float(target.median()),
        "training_target_min": float(target.min()),
        "training_target_max": float(target.max()),
        "training_target_p01": float(target.quantile(0.01)),
        "training_target_p99": float(target.quantile(0.99)),
        "target_iqr_outliers": target_outliers,
        "training_missing_weight": int(train["weight"].isna().sum()),
        "training_negative_weight": int((train["weight"] < 0).sum()),
        "validation_missing_weight": int(validation["weight"].isna().sum()),
        "validation_negative_weight": int((validation["weight"] < 0).sum()),
        "training_missing_market_index": int(train["market_index"].isna().sum()),
        "validation_missing_market_index": int(validation["market_index"].isna().sum()),
        "distance_target_correlation": float(train["distance"].corr(target)),
        "training_distance_median": float(train["distance"].median()),
        "validation_distance_median": float(validation["distance"].median()),
        "training_city_count": len(set(train["pickup"]) | set(train["delivery"])),
        "validation_city_count": len(
            set(validation["pickup"]) | set(validation["delivery"])
        ),
        "unseen_city_count": len(unseen_cities),
        "unseen_cities": unseen_cities,
    }
    return pd.DataFrame(rows), quality, monthly_patterns.reset_index()


def save_december_chart(
    december: pd.DataFrame, output_path: Path
) -> None:
    dates = parse_dates(december["date"])
    figure, axis = plt.subplots(figsize=(10, 4.8))
    axis.plot(dates, december["predicted_rate"], color="#1565c0", marker="o", linewidth=1.8)
    axis.set_title("December 2025 estimated freight rate\nLexington to Fort Wayne")
    axis.set_xlabel("Date")
    axis.set_ylabel("Predicted rate")
    axis.grid(True, alpha=0.25)
    axis.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def write_report(
    comparison: pd.DataFrame,
    selected_model: str,
    quality_rows: pd.DataFrame,
    quality: dict[str, object],
    monthly_patterns: pd.DataFrame,
    holdout_rows: int,
    december: pd.DataFrame,
    chart_path: Path,
    pdf_path: Path,
) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CenteredTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#14345b"),
            spaceAfter=12,
        )
    )
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    story = [
        Paragraph("Freight Rate Prediction Assessment", styles["CenteredTitle"]),
        Paragraph(
            "Data analysis, chronological model validation, and December estimates",
            styles["Heading2"],
        ),
        Spacer(1, 8),
        Paragraph("Data analysis and quality", styles["Heading2"]),
        Paragraph(
            f"The supplied training file contains {quality['training_rows']:,} labeled "
            f"rows (January 1–October 31, 2025); the prediction file contains "
            f"{quality['validation_rows']:,} rows (November 1–December 31, 2025). "
            f"Training target values range from {quality['training_target_min']:,.2f} "
            f"to {quality['training_target_max']:,.2f}, with a median of "
            f"{quality['training_target_median']:,.2f}. The IQR rule flags "
            f"{quality['target_iqr_outliers']:,} target observations; these were "
            "retained because an IQR flag alone does not establish an invalid rate.",
            styles["BodyText"],
        ),
        Spacer(1, 6),
    ]

    quality_table_data = [
        [
            "Dataset",
            "Rows",
            "Missing cells",
            "Missing weight",
            "Negative weight",
            "Missing market index",
            "Duplicate IDs",
        ]
    ]
    for row in quality_rows.to_dict(orient="records"):
        quality_table_data.append(
            [
                row["dataset"].title(),
                f"{row['rows']:,}",
                f"{row['missing_cells']:,}",
                f"{row['missing_weight']:,}",
                f"{row['negative_weight']:,}",
                f"{row['missing_market_index']:,}",
                f"{row['duplicate_load_ids']:,}",
            ]
        )
    quality_table = Table(quality_table_data, repeatRows=1, hAlign="LEFT")
    quality_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14345b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c5ced8")),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
            ]
        )
    )
    outlier_data = [
        ["Dataset", "Distance IQR flags", "Weight IQR flags", "Quote-signal IQR flags"]
    ]
    for row in quality_rows.to_dict(orient="records"):
        outlier_data.append(
            [
                row["dataset"].title(),
                f"{row['distance_iqr_outliers']:,}",
                f"{row['weight_iqr_outliers']:,}",
                f"{row['quote_signal_iqr_outliers']:,}",
            ]
        )
    outlier_table = Table(outlier_data, repeatRows=1, hAlign="LEFT")
    outlier_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14345b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c5ced8")),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
            ]
        )
    )
    monthly_data = [
        ["Month", "Rows", "Mean rate", "Median rate", "Mean distance", "Mean market"]
    ]
    for row in monthly_patterns.to_dict(orient="records"):
        monthly_data.append(
            [
                row["month"],
                f"{row['rows']:,}",
                f"{row['mean_rate']:,.2f}",
                f"{row['median_rate']:,.2f}",
                f"{row['mean_distance']:,.1f}",
                f"{row['mean_market_index']:.3f}",
            ]
        )
    monthly_table = Table(monthly_data, repeatRows=1, hAlign="LEFT")
    monthly_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14345b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c5ced8")),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
            ]
        )
    )
    story.extend(
        [
            quality_table,
            Spacer(1, 6),
            Paragraph(
                "IQR flags are screening statistics, not grounds for deleting rows. "
                "The target has a strong positive association with distance "
                f"(Pearson r = {quality['distance_target_correlation']:.3f}); median "
                f"distance is {quality['training_distance_median']:.1f} in training "
                f"and {quality['validation_distance_median']:.1f} in validation. "
                f"There are {quality['unseen_city_count']} "
                "location names in validation not observed in training; their supplied "
                "coordinates are retained and unknown city categories are handled by "
                "the encoder.",
                styles["BodyText"],
            ),
            Spacer(1, 6),
            outlier_table,
            Spacer(1, 6),
            Paragraph("Monthly training patterns", styles["Heading3"]),
            monthly_table,
            PageBreak(),
            Spacer(1, 8),
            Paragraph(
                "Handling and feature preparation",
                styles["Heading2"],
            ),
            Paragraph(
                "Rows were not discarded. The 292 negative training weights and 145 "
                "negative validation weights are physically invalid, so weight was "
                "treated as missing and median-imputed within each fitted pipeline. "
                "The 300 missing training weights, 374 missing training market "
                "indices, 165 missing validation weights, and 249 missing validation "
                "market indices are imputed using training-fold medians. City and "
                "equipment values are one-hot encoded with unseen categories ignored. "
                "Numeric coordinates, distance, weight, market index, quote signal, "
                "and calendar features are used; `load_id` is excluded. No target "
                "values or test-period rows are used during model fitting in validation.",
                styles["BodyText"],
            ),
            Spacer(1, 8),
            Paragraph("Time-based validation and model comparison", styles["Heading2"]),
            Paragraph(
                f"The holdout is the final complete labeled month, October 1–31, 2025 "
                f"({holdout_rows:,} rows). Models were fitted on earlier dates only, "
                "January 1–September 30, and evaluated on October. MAE was the primary "
                "selection metric; RMSE and R² are also reported.",
                styles["BodyText"],
            ),
        ]
    )
    metric_data = [["Model", "MAE", "RMSE", "R²"]]
    for row in comparison.to_dict(orient="records"):
        metric_data.append(
            [
                row["model"],
                f"{row['MAE']:,.2f}",
                f"{row['RMSE']:,.2f}",
                f"{row['R2']:.4f}",
            ]
        )
    metric_table = Table(metric_data, repeatRows=1, hAlign="LEFT")
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14345b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c5ced8")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
            ]
        )
    )
    chosen = comparison.loc[comparison["model"] == selected_model].iloc[0]
    story.extend(
        [
            metric_table,
            Spacer(1, 6),
            Paragraph(
                f"Selected model: <b>{selected_model}</b>, chosen by the lowest "
                f"October MAE ({chosen['MAE']:,.2f}). It was refit on all "
                f"{quality['training_rows']:,} "
                "labeled rows before generating the requested predictions.",
                styles["BodyText"],
            ),
            PageBreak(),
            Paragraph("December predictions", styles["Heading2"]),
            Paragraph(
                f"Predictions are for {len(december)} dates, December 1–31, 2025, "
                "for the fixed Lexington-to-Fort Wayne, 360-mile Dry Van load at "
                "32,000 lb. The December input does not provide coordinates, "
                "market_index, or quote_signal; known city coordinates are filled "
                "from training records and absent numeric signals are imputed by "
                "the fitted training pipeline. The chart below is generated from "
                "the model predictions by this project.",
                styles["BodyText"],
            ),
            Spacer(1, 8),
            Image(str(chart_path), width=7.1 * inch, height=3.4 * inch),
            Spacer(1, 8),
            Paragraph(
                f"December prediction range: {december['predicted_rate'].min():,.2f} "
                f"to {december['predicted_rate'].max():,.2f}; mean: "
                f"{december['predicted_rate'].mean():,.2f}.",
                styles["BodyText"],
            ),
            Spacer(1, 6),
            Paragraph(
                "<b>Scorer status:</b> the original `score.py` was not present in the "
                "provided source bundle or workspace, so the official scorer and its "
                "`scorer_results/candidate_december.png` output were not run or "
                "recreated. The chart in this report is a separate direct plot of "
                "the generated predictions.",
                styles["BodyText"],
            ),
        ]
    )
    doc.build(story)


def run(project_root: Path) -> None:
    data_dir = project_root / "data"
    report_dir = project_root / "reports"
    train_path = data_dir / TRAIN_FILE.name
    validation_path = data_dir / VALIDATION_FILE.name
    template_path = data_dir / TEMPLATE_FILE.name
    december_path = data_dir / DECEMBER_FILE.name
    report_dir.mkdir(parents=True, exist_ok=True)

    train = load_tabular_source(train_path)
    validation = load_tabular_source(validation_path)
    template = load_tabular_source(template_path)
    december = pd.read_csv(december_path)

    required_train = {"load_id", TARGET, "date", *CATEGORICAL_FEATURES}
    required_validation = {"load_id", "date", *CATEGORICAL_FEATURES}
    if not required_train.issubset(train.columns):
        raise ValueError(f"Training file is missing columns: {required_train - set(train.columns)}")
    if not required_validation.issubset(validation.columns):
        raise ValueError(
            f"Validation file is missing columns: {required_validation - set(validation.columns)}"
        )
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("The prediction template must have exactly load_id,predicted_rate")
    if list(december.columns) != [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]:
        raise ValueError("December input columns or column order do not match the source template")

    if train["load_id"].duplicated().any() or validation["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id values found in source data")
    if len(validation) != 12_000:
        raise ValueError(f"Expected 12,000 validation rows; found {len(validation)}")
    if len(template) != len(validation) or not template["load_id"].equals(
        validation["load_id"]
    ):
        raise ValueError("Prediction template IDs do not exactly match validation row order")
    if len(december) != 31 or parse_dates(december["date"]).nunique() != 31:
        raise ValueError("December input must contain 31 unique daily rows")

    quality_rows, quality, monthly_patterns = build_quality_summary(train, validation)
    quality_rows.to_csv(report_dir / "data_quality_summary.csv", index=False)
    monthly_patterns.to_csv(report_dir / "monthly_training_patterns.csv", index=False)
    train_dates = parse_dates(train["date"])
    coordinate_lookup = make_coordinate_lookup(train)
    train_features = build_features(train, coordinate_lookup)
    validation_features = build_features(validation, coordinate_lookup)
    december_features = build_features(december, coordinate_lookup)

    comparison, selected_model = compare_models(
        train_features, train[TARGET], train_dates
    )
    comparison.to_csv(report_dir / "model_comparison.csv", index=False)
    holdout_rows = int(
        ((train_dates >= HOLDOUT_START) & (train_dates < HOLDOUT_END)).sum()
    )

    final_model = make_model(selected_model)
    final_model.fit(train_features, train[TARGET])
    validation_predictions = np.maximum(final_model.predict(validation_features), 0.01)
    december_predictions = np.maximum(final_model.predict(december_features), 0.01)
    if not np.isfinite(validation_predictions).all():
        raise ValueError("Validation predictions contain non-finite values")
    if not np.isfinite(december_predictions).all():
        raise ValueError("December predictions contain non-finite values")

    output = template.copy()
    output["predicted_rate"] = validation_predictions
    output.to_csv(project_root / "validation_predictions.csv", index=False)
    december["predicted_rate"] = december_predictions
    december.to_csv(december_path, index=False)

    chart_path = report_dir / "december_predictions_chart.png"
    save_december_chart(december, chart_path)
    report_path = report_dir / "assessment_report.pdf"
    write_report(
        comparison,
        selected_model,
        quality_rows,
        quality,
        monthly_patterns,
        holdout_rows,
        december,
        chart_path,
        report_path,
    )

    generated = pd.read_csv(project_root / "validation_predictions.csv")
    if list(generated.columns) != ["load_id", "predicted_rate"]:
        raise AssertionError("Validation predictions have unexpected columns")
    if len(generated) != 12_000 or not generated["load_id"].equals(validation["load_id"]):
        raise AssertionError("Validation predictions failed row-count or ID verification")
    if generated["predicted_rate"].isna().any() or (generated["predicted_rate"] <= 0).any():
        raise AssertionError("Validation predictions must be finite and positive")
    if december["predicted_rate"].isna().any() or (december["predicted_rate"] <= 0).any():
        raise AssertionError("December predictions must be finite and positive")

    print("Time-based validation: January-September 2025 train; October 2025 holdout")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print(f"Selected model (lowest MAE): {selected_model}")
    print(f"Validation predictions: {project_root / 'validation_predictions.csv'}")
    print(f"December predictions: {december_path}")
    print(f"Report: {report_path}")
    print(f"December prediction chart (project-generated): {chart_path}")
    if not (project_root / "score.py").is_file():
        print(
            "SCORER NOT RUN: original score.py is missing. Supply the original scorer "
            "to generate scorer_results/candidate_december.png."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate freight-rate regression models and create assessment outputs."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=ROOT,
        help="Assessment folder (defaults to the folder containing this script).",
    )
    args = parser.parse_args()
    run(args.project_root.resolve())


if __name__ == "__main__":
    main()

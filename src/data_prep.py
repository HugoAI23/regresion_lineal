"""Utilidades de auditoría, detección/tratamiento de outliers, EDA y VIF."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "age": "Edad (age)",
    "sex": "Sexo (sex)",
    "bmi": "Índice de Masa Corporal (bmi)",
    "bp": "Presión arterial media (bp)",
    "s1": "Colesterol total (s1)",
    "s2": "Lipoproteínas LDL (s2)",
    "s3": "Lipoproteínas HDL (s3)",
    "s4": "Ratio Colesterol / HDL (s4)",
    "s5": "Triglicéridos séricos (s5)",
    "s6": "Glucosa en ayuno (s6)",
    "target": "Progresión de diabetes a 1 año (target)",
}


def audit_dataframe(df: pd.DataFrame, target_col: str = "target") -> dict[str, Any]:
    """Ejecuta una auditoría integral de calidad sobre el conjunto de datos.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame de entrada con predictores y variable objetivo.
    target_col : str, por defecto "target"
        Nombre de la columna objetivo.

    Retorna
    -------
    dict[str, Any]
        Diccionario con dimensiones, tipos, tabla de nulos, duplicados,
        distribución de `sex` y resumen básico de `target`.
    """
    n_rows, n_cols = df.shape

    missing_count = df.isna().sum()
    missing_summary = pd.DataFrame(
        {
            "Tipo": df.dtypes.astype(str),
            "No nulos": df.notna().sum(),
            "Nulos": missing_count,
            "% Nulos": (missing_count / n_rows * 100.0).round(2),
            "Valores únicos": df.nunique(),
        }
    )

    sex_summary = pd.DataFrame()
    if "sex" in df.columns:
        counts = df["sex"].value_counts().sort_index()
        sex_summary = pd.DataFrame(
            {
                "Valor codificado": counts.index.round(6),
                "Frecuencia": counts.values,
                "Proporción (%)": (counts.values / n_rows * 100.0).round(2),
            }
        ).reset_index(drop=True)

    target_summary: dict[str, float] = {}
    if target_col in df.columns:
        y = df[target_col]
        target_summary = {
            "min": float(y.min()),
            "max": float(y.max()),
            "media": float(y.mean()),
            "mediana": float(y.median()),
            "desv_est": float(y.std(ddof=1)),
        }

    return {
        "shape": (n_rows, n_cols),
        "n_rows": n_rows,
        "n_cols": n_cols,
        "missing_summary": missing_summary,
        "total_missing": int(missing_count.sum()),
        "n_duplicates": int(df.duplicated().sum()),
        "sex_summary": sex_summary,
        "target_summary": target_summary,
    }


def verify_l2_normalization(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Comprueba numéricamente el centrado y la norma euclidiana unitaria (L2).

    En `load_diabetes(scaled=True)`, cada predictor se centra y divide por su
    norma L2, garantizando suma igual a 0 y suma de cuadrados igual a 1.
    """
    n = len(df)
    theoretical_std = float(1.0 / np.sqrt(n - 1))
    rows: list[dict[str, Any]] = []

    for col in feature_cols:
        values = df[col].to_numpy(dtype=float)
        col_sum = float(np.sum(values))
        col_mean = float(np.mean(values))
        l2_sq = float(np.sum(values**2))
        l2_norm = float(np.sqrt(l2_sq))
        sample_std = float(np.std(values, ddof=1))

        rows.append(
            {
                "Variable": col,
                "Suma (Σx)": col_sum,
                "Media (x̄)": col_mean,
                "Norma L2² (Σx²)": l2_sq,
                "Norma L2 (‖x‖₂)": l2_norm,
                "Desv. Est. (s)": sample_std,
                "Teórico 1/√(n-1)": theoretical_std,
                "Error |‖x‖₂ - 1|": abs(l2_norm - 1.0),
            }
        )

    return pd.DataFrame(rows).set_index("Variable")


def detect_outliers_summary(
    df: pd.DataFrame,
    columns: Sequence[str],
    iqr_factor: float = 1.5,
    z_threshold: float = 3.0,
) -> pd.DataFrame:
    """Detecta valores atípicos simultáneamente por regla IQR y criterio Z-score.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame a evaluar.
    columns : Sequence[str]
        Columnas numéricas a analizar.
    iqr_factor : float, por defecto 1.5
        Multiplicador del rango intercuartílico para los bigotes [L, U].
    z_threshold : float, por defecto 3.0
        Umbral absoluto de puntuación tipificada |z|.
    """
    n = len(df)
    rows: list[dict[str, Any]] = []

    for col in columns:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr

        iqr_low = int((series < lower).sum())
        iqr_high = int((series > upper).sum())
        iqr_total = iqr_low + iqr_high

        mean = float(series.mean())
        std = float(series.std(ddof=1))
        z_scores = (series - mean) / std if std > 0 else pd.Series(0.0, index=series.index)
        z_total = int((z_scores.abs() > z_threshold).sum())

        rows.append(
            {
                "Variable": col,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Límite Inf. (L)": lower,
                "Límite Sup. (U)": upper,
                "Mín": float(series.min()),
                "Máx": float(series.max()),
                "Outliers IQR (<L)": iqr_low,
                "Outliers IQR (>U)": iqr_high,
                "Outliers IQR (n)": iqr_total,
                "Outliers IQR (%)": round(iqr_total / n * 100.0, 2),
                "Outliers |z|>3 (n)": z_total,
                "Outliers |z|>3 (%)": round(z_total / n * 100.0, 2),
            }
        )

    return pd.DataFrame(rows).set_index("Variable")


def winsorize_iqr(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    iqr_factor: float = 1.5,
    exclude_cols: Sequence[str] = ("sex", "target"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica winsorización (capping) por límites IQR sin eliminar observaciones.

    Transforma cada observación mediante x̃ = min(max(x, L), U), donde
    L = Q1 - k·IQR y U = Q3 + k·IQR.
    """
    df_wins = df.copy()
    excluded = set(exclude_cols)
    target_cols = (
        [c for c in df.columns if c not in excluded]
        if columns is None
        else [c for c in columns if c not in excluded]
    )

    n = len(df)
    report_rows: list[dict[str, Any]] = []

    for col in target_cols:
        series = df_wins[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr

        n_low = int((series < lower).sum())
        n_high = int((series > upper).sum())
        n_total = n_low + n_high

        df_wins[col] = series.clip(lower=lower, upper=upper)

        report_rows.append(
            {
                "Variable": col,
                "Límite Inf. (L)": lower,
                "Límite Sup. (U)": upper,
                "Recortados Inf.": n_low,
                "Recortados Sup.": n_high,
                "Total Recortados": n_total,
                "% Recortado": round(n_total / n * 100.0, 2),
            }
        )

    report_df = pd.DataFrame(report_rows).set_index("Variable")
    return df_wins, report_df


def compare_outlier_options(
    df_raw: pd.DataFrame,
    df_wins: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "target",
) -> pd.DataFrame:
    """Compara estadísticos descriptivos y correlaciones con target entre Opción 1 y Opción 2."""
    rows: list[dict[str, Any]] = []
    y_raw = df_raw[target_col]
    y_wins = df_wins[target_col]

    for col in feature_cols:
        s1 = df_raw[col]
        s2 = df_wins[col]

        std1 = float(s1.std(ddof=1))
        std2 = float(s2.std(ddof=1))
        r1 = float(s1.corr(y_raw, method="pearson"))
        r2 = float(s2.corr(y_wins, method="pearson"))
        rho1 = float(s1.corr(y_raw, method="spearman"))
        rho2 = float(s2.corr(y_wins, method="spearman"))
        skew1 = float(s1.skew())
        skew2 = float(s2.skew())

        rows.append(
            {
                "Variable": col,
                "Media Op.1": float(s1.mean()),
                "Media Op.2": float(s2.mean()),
                "Δ Media": float(s2.mean() - s1.mean()),
                "Std Op.1": std1,
                "Std Op.2": std2,
                "Δ Std (%)": ((std2 - std1) / std1 * 100.0) if std1 > 0 else 0.0,
                "Asimetría Op.1": skew1,
                "Asimetría Op.2": skew2,
                "Δ Asimetría": skew2 - skew1,
                "Pearson r Op.1": r1,
                "Pearson r Op.2": r2,
                "Δ Pearson r": r2 - r1,
                "Spearman ρ Op.1": rho1,
                "Spearman ρ Op.2": rho2,
                "Δ Spearman ρ": rho2 - rho1,
            }
        )

    return pd.DataFrame(rows).set_index("Variable")


def compute_univariate_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla univariada extendida con IQR, asimetría y curtosis de exceso."""
    desc = df.describe().T.rename(
        columns={
            "count": "Conteo",
            "mean": "Media",
            "std": "Desv. Est.",
            "min": "Mín",
            "25%": "Q1 (25%)",
            "50%": "Mediana (50%)",
            "75%": "Q3 (75%)",
            "max": "Máx",
        }
    )
    desc["IQR"] = desc["Q3 (75%)"] - desc["Q1 (25%)"]
    desc["Asimetría (γ₁)"] = df.skew()
    desc["Curtosis exceso (γ₂)"] = df.kurt()
    return desc


def compute_correlation_comparison(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "target",
) -> pd.DataFrame:
    """Compara correlaciones de Pearson y Spearman de cada predictor frente al objetivo."""
    y = df[target_col].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []

    for col in feature_cols:
        x = df[col].to_numpy(dtype=float)
        r_val, r_p = stats.pearsonr(x, y)
        rho_val, rho_p = stats.spearmanr(x, y)
        rows.append(
            {
                "Variable": col,
                "Descripción": FEATURE_DESCRIPTIONS.get(col, col),
                "Pearson (r)": float(r_val),
                "p-valor (r)": float(r_p),
                "Spearman (ρ)": float(rho_val),
                "p-valor (ρ)": float(rho_p),
                "Diferencia (r - ρ)": float(r_val - rho_val),
                "|r - ρ|": float(abs(r_val - rho_val)),
            }
        )

    result = pd.DataFrame(rows).set_index("Variable")
    return result.reindex(result["Pearson (r)"].abs().sort_values(ascending=False).index)


def compute_vif_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Calcula el Factor de Inflación de Varianza (VIF) con statsmodels.

    Se incluye explícitamente una constante (`sm.add_constant`) para que el
    cálculo de R² auxiliar sea correcto incluso si los predictores se reescalan
    o pierden media exacta cero tras winsorización.
    """
    x_df = df[list(feature_cols)].astype(float)
    x_const = sm.add_constant(x_df, has_constant="add")

    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(feature_cols, start=1):
        vif_val = float(variance_inflation_factor(x_const.values, idx))
        r2_aux = float(1.0 - 1.0 / vif_val) if vif_val > 0 else np.nan
        tolerance = float(1.0 / vif_val) if vif_val > 0 else np.nan

        if vif_val > 10.0:
            alert = "Severa (VIF > 10)"
        elif vif_val >= 5.0:
            alert = "Moderada (5 ≤ VIF ≤ 10)"
        else:
            alert = "Baja (VIF < 5)"

        rows.append(
            {
                "Variable": col,
                "Descripción": FEATURE_DESCRIPTIONS.get(col, col),
                "VIF": vif_val,
                "R² auxiliar": r2_aux,
                "Tolerancia (1 - R²)": tolerance,
                "Diagnóstico": alert,
            }
        )

    return (
        pd.DataFrame(rows)
        .set_index("Variable")
        .sort_values(by="VIF", ascending=False)
    )


def export_datasets(
    df_clean: pd.DataFrame,
    df_winsorized: pd.DataFrame,
    output_dir: str | Path = "data",
) -> tuple[Path, Path]:
    """Exporta los datasets de Opción 1 (limpio) y Opción 2 (winsorizado) a CSV."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    clean_path = out_path / "diabetes_clean.csv"
    wins_path = out_path / "diabetes_winsorized.csv"

    df_clean.to_csv(clean_path, index=False)
    df_winsorized.to_csv(wins_path, index=False)
    return clean_path, wins_path

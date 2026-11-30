"""Utilidades de modelado, inferencia estadística, diagnóstico OLS y regularización."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.stats.stattools import durbin_watson

from src.data_prep import FEATURE_DESCRIPTIONS, compute_vif_table

DEFAULT_RIDGE_ALPHAS: np.ndarray = np.logspace(-3, 4, 200)
DEFAULT_LASSO_ALPHAS: np.ndarray = np.logspace(-3, 2, 200)


def load_modeling_dataset(
    csv_path: str | Path,
    target_col: str = "target",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Carga un CSV procesado y separa predictores X y variable objetivo y.

    Parámetros
    ----------
    csv_path : str | Path
        Ruta al archivo CSV (p. ej. `data/diabetes_clean.csv`).
    target_col : str, por defecto "target"
        Nombre de la columna objetivo.

    Retorna
    -------
    tuple[pd.DataFrame, pd.Series, pd.DataFrame]
        Tupla `(X, y, df)` validada sin valores nulos ni infinitos.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"El archivo CSV está vacío: {path}")
    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe en {path}")

    feature_cols = [col for col in df.columns if col != target_col]
    if not feature_cols:
        raise ValueError("El dataset debe contener al menos una columna predictora.")

    if df.isna().any().any():
        raise ValueError(f"El dataset en {path} contiene valores nulos inesperados.")

    numeric_values = df.to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric_values)):
        raise ValueError(f"El dataset en {path} contiene valores no finitos (inf/-inf).")

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    return X, y, df


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide predictores y objetivo en conjuntos de entrenamiento y prueba reproducibles."""
    if len(X) != len(y):
        raise ValueError("X e y deben tener el mismo número de observaciones.")
    if len(X) < 2:
        raise ValueError("Se requieren al menos 2 observaciones para realizar la partición.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size debe estar estrictamente entre 0 y 1.")

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def _validate_alphas(alphas: Sequence[float] | np.ndarray) -> np.ndarray:
    """Valida que la rejilla de hiperparámetros alpha sea no vacía, finita y positiva."""
    alpha_arr = np.asarray(alphas, dtype=float)
    if alpha_arr.ndim != 1 or alpha_arr.size == 0:
        raise ValueError("alphas debe ser una secuencia unidimensional no vacía.")
    if not np.all(np.isfinite(alpha_arr)) or np.any(alpha_arr <= 0.0):
        raise ValueError("Todos los valores de alpha deben ser finitos y estrictamente positivos.")
    return alpha_arr


def build_ols_pipeline() -> Pipeline:
    """Construye un Pipeline sin data leakage: StandardScaler + LinearRegression (OLS)."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def build_ridge_pipeline(
    alphas: Sequence[float] | np.ndarray | None = None,
    cv_splits: int = 5,
    random_state: int = 42,
) -> Pipeline:
    """Construye un Pipeline sin data leakage: StandardScaler + RidgeCV (L2)."""
    if cv_splits < 2:
        raise ValueError("cv_splits debe ser mayor o igual a 2.")
    alpha_arr = DEFAULT_RIDGE_ALPHAS if alphas is None else _validate_alphas(alphas)
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                RidgeCV(
                    alphas=alpha_arr,
                    cv=cv,
                    scoring="neg_mean_squared_error",
                ),
            ),
        ]
    )


def build_lasso_pipeline(
    alphas: Sequence[float] | np.ndarray | None = None,
    cv_splits: int = 5,
    random_state: int = 42,
    max_iter: int = 10000,
) -> Pipeline:
    """Construye un Pipeline sin data leakage: StandardScaler + LassoCV (L1)."""
    if cv_splits < 2:
        raise ValueError("cv_splits debe ser mayor o igual a 2.")
    alpha_arr = DEFAULT_LASSO_ALPHAS if alphas is None else _validate_alphas(alphas)
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LassoCV(
                    alphas=alpha_arr,
                    cv=cv,
                    random_state=random_state,
                    max_iter=max_iter,
                ),
            ),
        ]
    )


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Calcula RMSE, MAE, R² y MSE entre valores reales y predichos."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if y_t.ndim != 1 or y_p.ndim != 1 or y_t.size != y_p.size or y_t.size == 0:
        raise ValueError("y_true e y_pred deben ser vectores 1D no vacíos de igual longitud.")
    if not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(y_p))):
        raise ValueError("y_true e y_pred deben contener únicamente valores finitos.")

    return {
        "RMSE": float(root_mean_squared_error(y_t, y_p)),
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "R2": float(r2_score(y_t, y_p)),
        "MSE": float(mean_squared_error(y_t, y_p)),
    }


def _get_final_estimator(pipeline: Pipeline) -> Any:
    """Obtiene el estimador final de un Pipeline independientemente del nombre del paso."""
    if "model" in pipeline.named_steps:
        return pipeline.named_steps["model"]
    return pipeline.steps[-1][1]


def _format_ci_column_names(alpha: float) -> tuple[str, str, str]:
    """Genera nombres coherentes de columnas de IC y significancia para un nivel alpha."""
    conf_pct = (1.0 - alpha) * 100.0
    conf_str = f"{conf_pct:g}%"
    alpha_str = f"{alpha:g}"
    return (
        f"IC {conf_str} Inf.",
        f"IC {conf_str} Sup.",
        f"Significativo (p<{alpha_str})",
    )


def _find_inference_columns(inference_table: pd.DataFrame) -> tuple[str, str, str]:
    """Localiza las columnas de IC inferior, IC superior y significancia en inference_table."""
    low_cols = [c for c in inference_table.columns if c.startswith("IC ") and c.endswith("Inf.")]
    high_cols = [c for c in inference_table.columns if c.startswith("IC ") and c.endswith("Sup.")]
    sig_cols = [c for c in inference_table.columns if c.startswith("Significativo")]
    if not (low_cols and high_cols and sig_cols):
        raise ValueError(
            "inference_table debe contener columnas de IC ('IC ... Inf.', 'IC ... Sup.') "
            "y significancia ('Significativo ...')."
        )
    return low_cols[0], high_cols[0], sig_cols[0]


def evaluate_pipeline_with_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Entrena un Pipeline en train y evalúa train, test y K-Fold CV sin data leakage.

    La validación cruzada se ejecuta estrictamente sobre `(X_train, y_train)`
    clonando el Pipeline en cada partición, de modo que tanto el escalado como
    la selección interna de hiperparámetros (si aplica) se ajusten solo sobre
    los folds de entrenamiento.
    """
    if len(X_train) != len(y_train):
        raise ValueError("X_train e y_train deben tener el mismo número de observaciones.")
    if len(X_test) != len(y_test):
        raise ValueError("X_test e y_test deben tener el mismo número de observaciones.")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("X_train y X_test deben tener exactamente las mismas columnas en el mismo orden.")
    if cv_splits < 2 or cv_splits > len(X_train):
        raise ValueError(
            f"cv_splits ({cv_splits}) debe estar entre 2 y n_train ({len(X_train)})."
        )

    fitted_pipe: Pipeline = clone(pipeline)
    fitted_pipe.fit(X_train, y_train)

    y_train_pred = fitted_pipe.predict(X_train)
    y_test_pred = fitted_pipe.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    cv_raw = cross_validate(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
    )

    rmse_folds = -cv_raw["test_rmse"]
    mae_folds = -cv_raw["test_mae"]
    r2_folds = cv_raw["test_r2"]

    cv_metrics = {
        "RMSE_mean": float(np.mean(rmse_folds)),
        "RMSE_std": float(np.std(rmse_folds, ddof=1)),
        "MAE_mean": float(np.mean(mae_folds)),
        "MAE_std": float(np.std(mae_folds, ddof=1)),
        "R2_mean": float(np.mean(r2_folds)),
        "R2_std": float(np.std(r2_folds, ddof=1)),
        "RMSE_folds": rmse_folds,
        "MAE_folds": mae_folds,
        "R2_folds": r2_folds,
    }

    estimator = _get_final_estimator(fitted_pipe)
    coef_series = pd.Series(
        np.asarray(estimator.coef_, dtype=float),
        index=X_train.columns,
        name="coeficiente",
    )
    intercept = float(estimator.intercept_)
    alpha_opt = float(estimator.alpha_) if hasattr(estimator, "alpha_") else float("nan")
    n_nonzero = int((coef_series.abs() > 1e-8).sum())

    return {
        "pipeline": fitted_pipe,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "coefficients": coef_series,
        "intercept": intercept,
        "alpha": alpha_opt,
        "n_nonzero": n_nonzero,
    }


def fit_statsmodels_ols(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Ajusta OLS con statsmodels sobre predictores estandarizados (solo con stats de train).

    Además de los errores estándar clásicos de Gauss-Markov, calcula errores
    estándar robustos frente a heterocedasticidad (White/MacKinnon HC3) para
    verificar estabilidad inferencial si Breusch-Pagan detecta heterocedasticidad.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha debe estar estrictamente entre 0 y 1.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train e y_train deben tener el mismo número de observaciones.")
    if len(X_train) <= X_train.shape[1] + 1:
        raise ValueError("n_train debe ser estrictamente mayor que p + 1 para ajustar OLS.")

    scaler = StandardScaler()
    X_scaled_arr = scaler.fit_transform(X_train)
    X_train_scaled = pd.DataFrame(
        X_scaled_arr,
        columns=X_train.columns,
        index=X_train.index,
    )
    X_train_const = sm.add_constant(X_train_scaled, has_constant="add")

    ols_result = sm.OLS(y_train, X_train_const).fit()
    hc3_result = ols_result.get_robustcov_results(cov_type="HC3")

    ci_low_col, ci_high_col, sig_col = _format_ci_column_names(alpha)
    ci_df = ols_result.conf_int(alpha=alpha)
    ci_df.columns = [ci_low_col, ci_high_col]

    terms = list(ols_result.params.index)
    descriptions = [
        "Intercepto (β₀, media esperada en z = 0)"
        if term == "const"
        else FEATURE_DESCRIPTIONS.get(term, term)
        for term in terms
    ]

    hc3_bse = pd.Series(hc3_result.bse, index=terms)
    hc3_pvalues = pd.Series(hc3_result.pvalues, index=terms)

    inference_table = pd.DataFrame(
        {
            "Descripción": descriptions,
            "Coef. (β̂)": ols_result.params.values,
            "Error Est. (SE)": ols_result.bse.values,
            "Estadístico t": ols_result.tvalues.values,
            "p-valor": ols_result.pvalues.values,
            ci_low_col: ci_df[ci_low_col].values,
            ci_high_col: ci_df[ci_high_col].values,
            sig_col: ols_result.pvalues.values < alpha,
            "SE Robusto (HC3)": hc3_bse.values,
            "p-valor (HC3)": hc3_pvalues.values,
        },
        index=pd.Index(terms, name="Término"),
    )

    # Espectro de la matriz de correlación (robusto ante columnas constantes o colinealidad exacta)
    stds = X_train_scaled.std(ddof=0)
    non_const_cols = [c for c in X_train_scaled.columns if float(stds[c]) > 0.0]
    n_const = X_train_scaled.shape[1] - len(non_const_cols)
    if non_const_cols:
        corr_sub = X_train_scaled[non_const_cols].corr().to_numpy(dtype=float)
        eigvals_sub = np.linalg.eigvalsh(corr_sub)[::-1]
        eigvals = np.concatenate([eigvals_sub, np.zeros(n_const, dtype=float)])
    else:
        eigvals = np.zeros(X_train_scaled.shape[1], dtype=float)

    min_eig = float(eigvals[-1])
    max_eig = float(eigvals[0])
    tol_eig = 1e-12 * max(max_eig, 1.0)
    cond_r = float(max_eig / min_eig) if min_eig > tol_eig else float("inf")

    model_summary: dict[str, Any] = {
        "n_obs": int(ols_result.nobs),
        "n_features": int(X_train.shape[1]),
        "df_resid": int(ols_result.df_resid),
        "r2": float(ols_result.rsquared),
        "r2_adj": float(ols_result.rsquared_adj),
        "f_stat": float(ols_result.fvalue),
        "f_pvalue": float(ols_result.f_pvalue),
        "aic": float(ols_result.aic),
        "bic": float(ols_result.bic),
        "mse_resid": float(ols_result.mse_resid),
        "rmse_resid": float(np.sqrt(ols_result.mse_resid)),
        "cond_no_X": float(ols_result.condition_number),
        "cond_no_R": cond_r,
        "max_eigenvalue_R": max_eig,
        "min_eigenvalue_R": min_eig,
        "eigenvalues_R": eigvals,
    }

    return {
        "ols_result": ols_result,
        "hc3_result": hc3_result,
        "scaler": scaler,
        "X_train_scaled": X_train_scaled,
        "X_train_const": X_train_const,
        "inference_table": inference_table,
        "model_summary": model_summary,
    }


def verify_sklearn_statsmodels_equivalence(
    ols_pipeline: Pipeline,
    ols_result: sm.regression.linear_model.RegressionResultsWrapper,
    feature_cols: Sequence[str],
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Comprueba equivalencia numérica exacta entre scikit-learn OLS y statsmodels OLS."""
    sk_model = _get_final_estimator(ols_pipeline)
    sk_coefs = np.asarray(sk_model.coef_, dtype=float)
    sm_coefs = ols_result.params.loc[list(feature_cols)].to_numpy(dtype=float)

    max_coef_diff = float(np.max(np.abs(sk_coefs - sm_coefs)))
    intercept_diff = float(abs(float(sk_model.intercept_) - float(ols_result.params["const"])))

    return {
        "max_coef_diff": max_coef_diff,
        "intercept_diff": intercept_diff,
        "is_equivalent": bool(max_coef_diff <= atol and intercept_diff <= atol),
    }


def run_ols_diagnostics(
    ols_result: sm.regression.linear_model.RegressionResultsWrapper,
    X_train: pd.DataFrame,
    feature_cols: Sequence[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Ejecuta la batería completa de supuestos OLS, VIF y análisis de influencia."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha debe estar estrictamente entre 0 y 1.")
    n_train = int(ols_result.nobs)
    if len(X_train) != n_train:
        raise ValueError(
            f"X_train ({len(X_train)} filas) no coincide con nobs de ols_result ({n_train})."
        )

    residuals = ols_result.resid.copy()
    fitted = ols_result.fittedvalues.copy()
    n_params = int(ols_result.df_model) + 1  # p predictores + intercepto

    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(residuals, ols_result.model.exog)
    sw_stat, sw_p = stats.shapiro(residuals)
    jb_stat, jb_p = stats.jarque_bera(residuals)
    dw_stat = float(durbin_watson(residuals))

    resid_skew = float(pd.Series(residuals).skew())
    resid_kurt = float(pd.Series(residuals).kurt())

    vif_table = compute_vif_table(X_train, feature_cols)

    influence = OLSInfluence(ols_result)
    cooks_d, cooks_p = influence.cooks_distance
    leverage = influence.hat_matrix_diag
    stud_resid = influence.resid_studentized_internal
    ext_stud_resid = influence.resid_studentized_external

    cook_threshold_4_n = 4.0 / n_train
    leverage_threshold = 2.0 * n_params / n_train

    influence_df = pd.DataFrame(
        {
            "y_real": ols_result.model.endog,
            "y_pred": fitted.to_numpy(dtype=float),
            "residuo": residuals.to_numpy(dtype=float),
            "residuo_estudentizado": np.asarray(stud_resid, dtype=float),
            "residuo_estudentizado_ext": np.asarray(ext_stud_resid, dtype=float),
            "leverage_hii": np.asarray(leverage, dtype=float),
            "cook_d": np.asarray(cooks_d, dtype=float),
            "cook_p": np.asarray(cooks_p, dtype=float),
            "supera_4_n": np.asarray(cooks_d, dtype=float) > cook_threshold_4_n,
        },
        index=X_train.index,
    )

    n_cook_4_n = int((influence_df["cook_d"] > cook_threshold_4_n).sum())
    n_cook_05 = int((influence_df["cook_d"] > 0.5).sum())
    n_cook_10 = int((influence_df["cook_d"] > 1.0).sum())
    max_cook = float(influence_df["cook_d"].max())
    max_vif = float(vif_table["VIF"].max())
    high_vif_cols = list(vif_table.index[vif_table["VIF"] > 10.0])
    n_vif_gt_10 = len(high_vif_cols)

    bp_ok = bool(bp_lm_p >= alpha)
    sw_ok = bool(sw_p >= alpha)
    dw_ok = bool(1.5 <= dw_stat <= 2.5)
    vif_ok = bool(n_vif_gt_10 == 0 and np.isfinite(max_vif))
    cook_ok = bool(max_cook < 0.5)

    if bp_ok:
        bp_status = "Cumplido"
    elif bp_lm_p >= 0.01:
        bp_status = "Violación leve (usar SE HC3)"
    else:
        bp_status = "Violación fuerte (usar SE HC3)"

    if vif_ok:
        vif_status = "Cumplido"
    else:
        shown = ", ".join(high_vif_cols[:5]) + ("…" if len(high_vif_cols) > 5 else "")
        vif_status = f"Violado ({shown})" if shown else "Violado (matriz singular)"

    max_vif_txt = "∞" if not np.isfinite(max_vif) else f"{max_vif:.2f}"

    assumptions_summary = pd.DataFrame(
        [
            {
                "Supuesto": "Homocedasticidad",
                "Prueba / Estadístico": "Breusch-Pagan (LM / F)",
                "Valor": f"LM = {bp_lm:.3f} (F = {bp_f:.3f})",
                "p-valor / Umbral": f"p = {bp_lm_p:.4f} (α = {alpha:.2f})",
                "Estado": bp_status,
            },
            {
                "Supuesto": "Normalidad de residuos",
                "Prueba / Estadístico": "Shapiro-Wilk (W) / Jarque-Bera",
                "Valor": f"W = {sw_stat:.4f} (JB = {jb_stat:.3f})",
                "p-valor / Umbral": f"p = {sw_p:.4f} (JB p = {jb_p:.4f})",
                "Estado": "Cumplido" if sw_ok else "Desviación de normalidad",
            },
            {
                "Supuesto": "Independencia de errores",
                "Prueba / Estadístico": "Durbin-Watson (DW)",
                "Valor": f"DW = {dw_stat:.4f}",
                "p-valor / Umbral": "Referencia [1.5, 2.5] (ideal ≈ 2)",
                "Estado": "Cumplido" if dw_ok else "Posible autocorrelación",
            },
            {
                "Supuesto": "No multicolinealidad",
                "Prueba / Estadístico": "VIF máximo (X_train)",
                "Valor": f"VIF máx = {max_vif_txt} ({n_vif_gt_10} vars > 10)",
                "p-valor / Umbral": "Umbral severo VIF > 10",
                "Estado": vif_status,
            },
            {
                "Supuesto": "Ausencia de puntos influyentes extremos",
                "Prueba / Estadístico": "Distancia de Cook (Dᵢ)",
                "Valor": f"máx Dᵢ = {max_cook:.4f} ({n_cook_4_n} > 4/n)",
                "p-valor / Umbral": f"4/n = {cook_threshold_4_n:.4f} | crítico = 0.5 / 1.0",
                "Estado": "Cumplido (sin Dᵢ > 0.5)" if cook_ok else "Puntos influyentes severos",
            },
        ]
    )

    return {
        "residuals": residuals,
        "fitted": fitted,
        "breusch_pagan": {
            "lm_stat": float(bp_lm),
            "lm_pvalue": float(bp_lm_p),
            "f_stat": float(bp_f),
            "f_pvalue": float(bp_f_p),
        },
        "shapiro_wilk": {
            "w_stat": float(sw_stat),
            "pvalue": float(sw_p),
            "jb_stat": float(jb_stat),
            "jb_pvalue": float(jb_p),
            "skewness": resid_skew,
            "excess_kurtosis": resid_kurt,
        },
        "durbin_watson": dw_stat,
        "vif_table": vif_table,
        "influence_df": influence_df,
        "cook_summary": {
            "threshold_4_n": cook_threshold_4_n,
            "leverage_threshold": leverage_threshold,
            "max_cook_d": max_cook,
            "n_above_4_n": n_cook_4_n,
            "n_above_05": n_cook_05,
            "n_above_10": n_cook_10,
        },
        "assumptions_summary": assumptions_summary,
    }


def compare_regularized_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    ridge_alphas: Sequence[float] | np.ndarray | None = None,
    lasso_alphas: Sequence[float] | np.ndarray | None = None,
    cv_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Entrena y compara OLS, RidgeCV y LassoCV en Pipelines sin data leakage."""
    model_specs: list[tuple[str, Pipeline]] = [
        ("OLS (LinearRegression)", build_ols_pipeline()),
        (
            "RidgeCV (L2)",
            build_ridge_pipeline(
                alphas=ridge_alphas,
                cv_splits=cv_splits,
                random_state=random_state,
            ),
        ),
        (
            "LassoCV (L1)",
            build_lasso_pipeline(
                alphas=lasso_alphas,
                cv_splits=cv_splits,
                random_state=random_state,
            ),
        ),
    ]

    results: dict[str, dict[str, Any]] = {}
    metric_rows: list[dict[str, Any]] = []

    for name, pipe in model_specs:
        res = evaluate_pipeline_with_cv(
            pipeline=pipe,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            cv_splits=cv_splits,
            random_state=random_state,
        )
        results[name] = res
        metric_rows.append(
            {
                "Modelo": name,
                "Alpha óptimo": res["alpha"],
                "RMSE Train": res["train_metrics"]["RMSE"],
                "RMSE Test": res["test_metrics"]["RMSE"],
                "RMSE CV (5-Fold)": res["cv_metrics"]["RMSE_mean"],
                "RMSE CV DE": res["cv_metrics"]["RMSE_std"],
                "MAE Train": res["train_metrics"]["MAE"],
                "MAE Test": res["test_metrics"]["MAE"],
                "MAE CV (5-Fold)": res["cv_metrics"]["MAE_mean"],
                "R² Train": res["train_metrics"]["R2"],
                "R² Test": res["test_metrics"]["R2"],
                "R² CV (5-Fold)": res["cv_metrics"]["R2_mean"],
                "R² CV DE": res["cv_metrics"]["R2_std"],
                "Coefs ≠ 0": res["n_nonzero"],
            }
        )

    metrics_table = pd.DataFrame(metric_rows).set_index("Modelo")

    ols_coefs = results["OLS (LinearRegression)"]["coefficients"]
    ridge_coefs = results["RidgeCV (L2)"]["coefficients"]
    lasso_coefs = results["LassoCV (L1)"]["coefficients"]

    coefficients_table = pd.DataFrame(
        {
            "Descripción": [FEATURE_DESCRIPTIONS.get(c, c) for c in X_train.columns],
            "OLS": ols_coefs.values,
            "RidgeCV": ridge_coefs.values,
            "LassoCV": lasso_coefs.values,
            "Δ (Ridge - OLS)": (ridge_coefs - ols_coefs).values,
            "Δ (Lasso - OLS)": (lasso_coefs - ols_coefs).values,
        },
        index=pd.Index(X_train.columns, name="Variable"),
    )

    lipid_cols = [c for c in ("s1", "s2", "s3", "s4") if c in X_train.columns]
    norm_rows: list[dict[str, Any]] = []
    for name in results:
        c = results[name]["coefficients"]
        c_lipids = c.loc[lipid_cols] if lipid_cols else pd.Series(dtype=float)
        norm_rows.append(
            {
                "Modelo": name,
                "‖β̂‖₂ (Global)": float(np.linalg.norm(c.values, ord=2)),
                "‖β̂‖₁ (Global)": float(np.linalg.norm(c.values, ord=1)),
                "‖β̂_s1..s4‖₂ (Lípidos)": float(np.linalg.norm(c_lipids.values, ord=2)),
                "máx |β̂_s1..s4|": float(c_lipids.abs().max()) if not c_lipids.empty else 0.0,
                "Coefs ≠ 0": results[name]["n_nonzero"],
            }
        )
    norms_table = pd.DataFrame(norm_rows).set_index("Modelo")

    return {
        "results": results,
        "metrics_table": metrics_table,
        "coefficients_table": coefficients_table,
        "norms_table": norms_table,
    }


def compute_regularization_paths(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    ridge_alphas: Sequence[float] | np.ndarray | None = None,
    lasso_alphas: Sequence[float] | np.ndarray | None = None,
    max_iter: int = 10000,
) -> dict[str, pd.DataFrame]:
    """Calcula las trayectorias de coeficientes estandarizados para Ridge y Lasso."""
    r_alphas = (
        np.logspace(-2, 3, 120) if ridge_alphas is None else _validate_alphas(ridge_alphas)
    )
    l_alphas = (
        np.logspace(-2, 1.8, 120) if lasso_alphas is None else _validate_alphas(lasso_alphas)
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    y_arr = y_train.to_numpy(dtype=float)
    cols = list(X_train.columns)

    ridge_coefs = np.vstack(
        [Ridge(alpha=float(a)).fit(X_scaled, y_arr).coef_ for a in r_alphas]
    )
    lasso_coefs = np.vstack(
        [
            Lasso(alpha=float(a), max_iter=max_iter).fit(X_scaled, y_arr).coef_
            for a in l_alphas
        ]
    )

    ridge_path = pd.DataFrame(ridge_coefs, index=pd.Index(r_alphas, name="alpha"), columns=cols)
    lasso_path = pd.DataFrame(lasso_coefs, index=pd.Index(l_alphas, name="alpha"), columns=cols)
    return {"ridge_path": ridge_path, "lasso_path": lasso_path}


def run_sensitivity_analysis(
    df_option1: pd.DataFrame,
    df_option2: pd.DataFrame,
    target_col: str = "target",
    test_size: float = 0.2,
    cv_splits: int = 5,
    random_state: int = 42,
    ridge_alphas: Sequence[float] | np.ndarray | None = None,
    lasso_alphas: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evalúa sensibilidad del modelo comparando Opción 1, Opción 2 y exclusión por Cook.

    Compara:
    1. Opción 1 (Base — outliers clínicos conservados) evaluada en test limpio.
    2. Opción 2 (Winsorizada IQR) evaluada en su test winsorizado.
    3. Opción 2 (Winsorizada IQR) evaluada sobre el mismo test limpio intacto de Opción 1.
    4. Opción 1 excluyendo puntos de entrenamiento con distancia de Cook > 4/n_train,
       evaluada sobre el mismo test limpio intacto de Opción 1.
    """
    feature_cols = [c for c in df_option1.columns if c != target_col]
    if list(df_option1.columns) != list(df_option2.columns):
        raise ValueError("df_option1 y df_option2 deben tener exactamente las mismas columnas.")
    if len(df_option1) != len(df_option2):
        raise ValueError("df_option1 y df_option2 deben tener el mismo número de filas.")

    X1_tr, X1_te, y1_tr, y1_te = split_train_test(
        df_option1[feature_cols], df_option1[target_col], test_size=test_size, random_state=random_state
    )
    X2_tr, X2_te, y2_tr, y2_te = split_train_test(
        df_option2[feature_cols], df_option2[target_col], test_size=test_size, random_state=random_state
    )

    n_train_diff_rows = int(
        (
            ~np.isclose(
                X1_tr.to_numpy(dtype=float),
                X2_tr.to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
            )
        )
        .any(axis=1)
        .sum()
    )
    n_test_diff_rows = int(
        (
            ~np.isclose(
                X1_te.to_numpy(dtype=float),
                X2_te.to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
            )
        )
        .any(axis=1)
        .sum()
    )

    ols_sm = fit_statsmodels_ols(X1_tr, y1_tr)
    diag = run_ols_diagnostics(ols_sm["ols_result"], X1_tr, feature_cols)
    cook_threshold = diag["cook_summary"]["threshold_4_n"]
    mask_keep = ~diag["influence_df"]["supera_4_n"]
    n_influential_removed = int((~mask_keep).sum())

    X1_tr_noinfl = X1_tr.loc[mask_keep]
    y1_tr_noinfl = y1_tr.loc[mask_keep]
    min_required = max(cv_splits, len(feature_cols) + 2)
    if len(X1_tr_noinfl) < min_required:
        raise ValueError(
            f"Tras excluir puntos con Cook > 4/n quedan solo {len(X1_tr_noinfl)} filas "
            f"(se requieren al menos {min_required})."
        )

    metric_rows: list[dict[str, Any]] = []
    ols_coefs_by_scenario: dict[str, pd.Series] = {}

    def _append_scenario_rows(
        scen_name: str,
        comp: dict[str, Any],
        n_train_rows: int,
        alt_test: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> None:
        ols_coefs_by_scenario[scen_name] = comp["results"]["OLS (LinearRegression)"]["coefficients"]
        for model_name, row in comp["metrics_table"].iterrows():
            if alt_test is None:
                rmse_te = row["RMSE Test"]
                mae_te = row["MAE Test"]
                r2_te = row["R² Test"]
            else:
                X_eval, y_eval = alt_test
                pipe = comp["results"][model_name]["pipeline"]
                alt_mets = compute_regression_metrics(y_eval, pipe.predict(X_eval))
                rmse_te = alt_mets["RMSE"]
                mae_te = alt_mets["MAE"]
                r2_te = alt_mets["R2"]
            metric_rows.append(
                {
                    "Escenario": scen_name,
                    "Modelo": model_name,
                    "n_train": n_train_rows,
                    "Alpha": row["Alpha óptimo"],
                    "RMSE Test": rmse_te,
                    "MAE Test": mae_te,
                    "R² Test": r2_te,
                    "RMSE CV": row["RMSE CV (5-Fold)"],
                    "R² CV": row["R² CV (5-Fold)"],
                }
            )

    comp_opt1 = compare_regularized_models(
        X_train=X1_tr,
        y_train=y1_tr,
        X_test=X1_te,
        y_test=y1_te,
        ridge_alphas=ridge_alphas,
        lasso_alphas=lasso_alphas,
        cv_splits=cv_splits,
        random_state=random_state,
    )
    _append_scenario_rows("Opción 1 (Base — Clean)", comp_opt1, len(X1_tr))

    comp_opt2 = compare_regularized_models(
        X_train=X2_tr,
        y_train=y2_tr,
        X_test=X2_te,
        y_test=y2_te,
        ridge_alphas=ridge_alphas,
        lasso_alphas=lasso_alphas,
        cv_splits=cv_splits,
        random_state=random_state,
    )
    _append_scenario_rows("Opción 2 (Winsorizada — Test wins.)", comp_opt2, len(X2_tr))
    _append_scenario_rows(
        "Opción 2 (Winsorizada — Test limpio)",
        comp_opt2,
        len(X2_tr),
        alt_test=(X1_te, y1_te),
    )

    comp_noinfl = compare_regularized_models(
        X_train=X1_tr_noinfl,
        y_train=y1_tr_noinfl,
        X_test=X1_te,
        y_test=y1_te,
        ridge_alphas=ridge_alphas,
        lasso_alphas=lasso_alphas,
        cv_splits=cv_splits,
        random_state=random_state,
    )
    _append_scenario_rows(
        "Opción 1 sin Cook > 4/n (Test limpio)", comp_noinfl, len(X1_tr_noinfl)
    )

    metrics_table = pd.DataFrame(metric_rows)

    base_c = ols_coefs_by_scenario["Opción 1 (Base — Clean)"]
    wins_c = ols_coefs_by_scenario["Opción 2 (Winsorizada — Test limpio)"]
    nocook_c = ols_coefs_by_scenario["Opción 1 sin Cook > 4/n (Test limpio)"]

    ols_coefficients_table = pd.DataFrame(
        {
            "Descripción": [FEATURE_DESCRIPTIONS.get(c, c) for c in feature_cols],
            "Opción 1 (Base)": base_c.values,
            "Opción 2 (Winsorizada)": wins_c.values,
            "Sin Cook > 4/n": nocook_c.values,
            "Δ (Op.2 - Op.1)": (wins_c - base_c).values,
            "Δ (Sin Cook - Op.1)": (nocook_c - base_c).values,
        },
        index=pd.Index(feature_cols, name="Variable"),
    )

    return {
        "metrics_table": metrics_table,
        "ols_coefficients_table": ols_coefficients_table,
        "cook_threshold": cook_threshold,
        "n_influential_removed": n_influential_removed,
        "n_train_diff_rows": n_train_diff_rows,
        "n_test_diff_rows": n_test_diff_rows,
    }


def build_medical_impact_table(
    inference_table: pd.DataFrame,
    coefficients_table: pd.DataFrame,
    vif_table: pd.DataFrame,
    df_clean: pd.DataFrame,
    target_col: str = "target",
) -> pd.DataFrame:
    """Consolida evidencia estadística y clínica en un ranking médico de factores."""
    feature_cols = list(coefficients_table.index)
    y = df_clean[target_col].to_numpy(dtype=float)
    ci_low_col, ci_high_col, sig_col = _find_inference_columns(inference_table)
    ci_header = ci_low_col.replace(" Inf.", "") + " (OLS)"

    rows: list[dict[str, Any]] = []
    for col in feature_cols:
        x_vals = df_clean[col].to_numpy(dtype=float)
        if np.std(x_vals) > 0 and np.std(y) > 0:
            r_val = float(stats.pearsonr(x_vals, y).statistic)
        else:
            r_val = float("nan")
        inf_row = inference_table.loc[col]
        coef_row = coefficients_table.loc[col]
        vif_val = float(vif_table.loc[col, "VIF"])

        beta_ols = float(inf_row["Coef. (β̂)"])
        t_stat = float(inf_row["Estadístico t"])
        pval = float(inf_row["p-valor"])
        ci_low = float(inf_row[ci_low_col])
        ci_high = float(inf_row[ci_high_col])
        beta_ridge = float(coef_row["RidgeCV"])
        beta_lasso = float(coef_row["LassoCV"])
        is_sig = bool(inf_row[sig_col])

        sign_flip = np.isfinite(r_val) and (r_val * beta_ols < 0.0)
        lasso_zeroed = abs(beta_lasso) <= 1e-8
        severe_vif = (not np.isfinite(vif_val)) or (vif_val > 10.0)

        if severe_vif and (sign_flip or (not is_sig) or lasso_zeroed):
            clinical_role = (
                "Efecto condicionado por multicolinealidad severa (VIF > 10)"
            )
        elif is_sig and beta_ols > 0:
            clinical_role = (
                "Factor de riesgo significativo (+ progresión; VIF > 10)"
                if severe_vif
                else "Factor de riesgo significativo (+ progresión)"
            )
        elif is_sig and beta_ols < 0:
            clinical_role = (
                "Factor diferencial significativo (- progresión; VIF > 10)"
                if severe_vif
                else "Factor diferencial significativo (- progresión)"
            )
        else:
            clinical_role = "Sin significancia estadística individual"

        rows.append(
            {
                "Variable": col,
                "Descripción": FEATURE_DESCRIPTIONS.get(col, col),
                "Pearson r (bivariado)": r_val,
                "OLS β̂ (por +1σ)": beta_ols,
                "Estadístico t": t_stat,
                "p-valor (OLS)": pval,
                ci_header: f"[{ci_low:+.2f}, {ci_high:+.2f}]",
                "RidgeCV β̂": beta_ridge,
                "LassoCV β̂": beta_lasso,
                "VIF (train)": vif_val,
                "Significativo": "Sí" if is_sig else "No",
                "Rol clínico / estadístico": clinical_role,
            }
        )

    ranking_df = pd.DataFrame(rows).set_index("Variable")
    return ranking_df.reindex(
        ranking_df["Estadístico t"].abs().sort_values(ascending=False).index
    )

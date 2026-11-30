"""Utilidades de visualización para EDA, diagnóstico OLS, regularización e interpretación."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from src.data_prep import FEATURE_DESCRIPTIONS


def configure_plot_style() -> None:
    """Configura un estilo visual limpio y consistente para todas las gráficas."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def plot_univariate_distributions(
    df: pd.DataFrame,
    columns: Sequence[str],
    ncols: int = 3,
) -> plt.Figure:
    """Genera una cuadrícula de histogramas con curva KDE, media y mediana."""
    n_vars = len(columns)
    nrows = math.ceil(n_vars / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes_flat, columns):
        series = df[col].astype(float)
        is_binary = series.nunique() <= 2
        color = "#1f77b4" if col != "target" else "#d95f02"

        if is_binary:
            sns.histplot(
                series,
                bins=6,
                kde=False,
                color=color,
                edgecolor="white",
                alpha=0.8,
                ax=ax,
            )
        else:
            sns.histplot(
                series,
                bins=22,
                kde=True,
                color=color,
                edgecolor="white",
                alpha=0.65,
                line_kws={"linewidth": 2.0},
                ax=ax,
            )

        mean_val = float(series.mean())
        median_val = float(series.median())
        skew_val = float(series.skew())
        kurt_val = float(series.kurt())

        ax.axvline(
            mean_val,
            color="#c0392b",
            linestyle="--",
            linewidth=1.5,
            label=f"Media: {mean_val:.3f}",
        )
        ax.axvline(
            median_val,
            color="#1e8449",
            linestyle=":",
            linewidth=1.8,
            label=f"Mediana: {median_val:.3f}",
        )

        label = FEATURE_DESCRIPTIONS.get(col, col)
        ax.set_title(f"{label}\nγ₁ = {skew_val:+.2f} | γ₂ = {kurt_val:+.2f}")
        ax.set_xlabel("Valor")
        ax.set_ylabel("Frecuencia")
        ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8)

    for ax in axes_flat[n_vars:]:
        ax.set_visible(False)

    fig.suptitle(
        "Distribuciones Univariadas (Histogramas + KDE) — Predictores y Variable Objetivo",
        fontsize=14,
        fontweight="bold",
    )
    return fig


def plot_boxplots_grid(
    df: pd.DataFrame,
    columns: Sequence[str],
    ncols: int = 4,
) -> plt.Figure:
    """Genera una cuadrícula de diagramas de caja destacando extremos fuera de 1.5·IQR."""
    n_vars = len(columns)
    nrows = math.ceil(n_vars / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes_flat, columns):
        series = df[col].astype(float)
        box_color = "#5dade2" if col != "target" else "#f5b041"

        sns.boxplot(
            x=series,
            ax=ax,
            color=box_color,
            width=0.45,
            flierprops={
                "marker": "o",
                "markerfacecolor": "#c0392b",
                "markeredgecolor": "#78281f",
                "markersize": 5,
                "alpha": 0.85,
            },
        )
        ax.set_title(FEATURE_DESCRIPTIONS.get(col, col), fontsize=10)
        ax.set_xlabel("Valor")

    for ax in axes_flat[n_vars:]:
        ax.set_visible(False)

    fig.suptitle(
        "Diagramas de Caja (Boxplots) — Detección Visual de Valores Atípicos (1.5 × IQR)",
        fontsize=14,
        fontweight="bold",
    )
    return fig


def plot_outlier_comparison(
    df_raw: pd.DataFrame,
    df_wins: pd.DataFrame,
    columns: Sequence[str],
    ncols: int = 3,
) -> plt.Figure:
    """Compara visualmente Opción 1 (Original) vs Opción 2 (Winsorizada IQR) por variable."""
    n_vars = len(columns)
    nrows = math.ceil(n_vars / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 3.4 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    palette = {"Opción 1 (Original)": "#5dade2", "Opción 2 (Winsorizada)": "#58d68d"}

    for ax, col in zip(axes_flat, columns):
        comp_df = pd.DataFrame(
            {
                "Valor": pd.concat([df_raw[col], df_wins[col]], ignore_index=True),
                "Tratamiento": (
                    ["Opción 1 (Original)"] * len(df_raw)
                    + ["Opción 2 (Winsorizada)"] * len(df_wins)
                ),
            }
        )
        q1 = float(df_raw[col].quantile(0.25))
        q3 = float(df_raw[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        sns.boxplot(
            data=comp_df,
            y="Tratamiento",
            x="Valor",
            hue="Tratamiento",
            palette=palette,
            legend=False,
            width=0.5,
            ax=ax,
            flierprops={
                "marker": "o",
                "markerfacecolor": "#c0392b",
                "markersize": 4.5,
                "alpha": 0.85,
            },
        )
        ax.axvline(lower, color="#7f8c8d", linestyle="--", linewidth=1.2, label="Límites IQR [L, U]")
        ax.axvline(upper, color="#7f8c8d", linestyle="--", linewidth=1.2)
        ax.set_title(FEATURE_DESCRIPTIONS.get(col, col), fontsize=10)
        ax.set_ylabel("")
        ax.set_xlabel("Valor")
        ax.legend(loc="best", fontsize=8)

    for ax in axes_flat[n_vars:]:
        ax.set_visible(False)

    fig.suptitle(
        "Impacto Visual de la Winsorización IQR en Variables con Outliers Detectados",
        fontsize=14,
        fontweight="bold",
    )
    return fig


def plot_correlation_heatmaps(df: pd.DataFrame) -> plt.Figure:
    """Muestra lado a lado los mapas de calor de correlación de Pearson y Spearman."""
    corr_pearson = df.corr(method="pearson")
    corr_spearman = df.corr(method="spearman")
    mask = np.triu(np.ones_like(corr_pearson, dtype=bool), k=1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), constrained_layout=True)

    sns.heatmap(
        corr_pearson,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.82, "label": "Correlación r"},
        ax=axes[0],
    )
    axes[0].set_title("Matriz de Correlación de Pearson (r — Lineal)", fontsize=12)

    sns.heatmap(
        corr_spearman,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.82, "label": "Correlación ρ"},
        ax=axes[1],
    )
    axes[1].set_title("Matriz de Correlación de Spearman (ρ — Monótona)", fontsize=12)

    fig.suptitle(
        "Comparativa de Correlaciones Lineales (Pearson) vs. Monótonas (Spearman)",
        fontsize=14,
        fontweight="bold",
    )
    return fig


def plot_top_scatterplots(
    df: pd.DataFrame,
    target_col: str = "target",
    features: Sequence[str] = ("bmi", "s5", "bp", "s4", "s3", "s6"),
    ncols: int = 3,
) -> plt.Figure:
    """Genera gráficos de dispersión con recta de regresión OLS y métricas r / ρ."""
    n_vars = len(features)
    nrows = math.ceil(n_vars / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.1 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    y = df[target_col].to_numpy(dtype=float)

    for ax, col in zip(axes_flat, features):
        x = df[col].to_numpy(dtype=float)
        r_val, _ = stats.pearsonr(x, y)
        rho_val, _ = stats.spearmanr(x, y)

        sns.regplot(
            x=df[col],
            y=df[target_col],
            ax=ax,
            scatter_kws={"alpha": 0.55, "s": 28, "color": "#2874a6", "edgecolor": "white", "linewidths": 0.4},
            line_kws={"color": "#c0392b", "linewidth": 2.0},
            ci=95,
        )
        ax.set_title(f"{FEATURE_DESCRIPTIONS.get(col, col)} vs. target", fontsize=10.5)
        ax.set_xlabel(col)
        ax.set_ylabel("Progresión de diabetes (target)")
        ax.text(
            0.04,
            0.94,
            f"Pearson r = {r_val:+.3f}\nSpearman ρ = {rho_val:+.3f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#bdc3c7"},
        )

    for ax in axes_flat[n_vars:]:
        ax.set_visible(False)

    fig.suptitle(
        "Relación Bivariada: Principales Predictores Médicos vs. Progresión de la Diabetes (IC 95%)",
        fontsize=14,
        fontweight="bold",
    )
    return fig


def plot_vif_chart(vif_df: pd.DataFrame) -> plt.Figure:
    """Grafica el Factor de Inflación de Varianza (VIF) con umbrales en 5 y 10."""
    plot_df = vif_df.copy()
    finite_vifs = plot_df["VIF"][np.isfinite(plot_df["VIF"])]
    max_finite = float(finite_vifs.max()) if not finite_vifs.empty else 15.0
    cap_val = max(max_finite, 12.0) * 1.15
    plot_df["_vif_plot"] = np.where(np.isfinite(plot_df["VIF"]), plot_df["VIF"], cap_val)
    plot_df = plot_df.sort_values(by="_vif_plot", ascending=True).reset_index()

    colors = [
        "#c0392b" if (not np.isfinite(v) or v > 10.0) else "#f39c12" if v >= 5.0 else "#2e86c1"
        for v in plot_df["VIF"]
    ]

    fig, ax = plt.subplots(figsize=(10.8, 5.4), constrained_layout=True)
    bars = ax.barh(
        plot_df["Variable"], plot_df["_vif_plot"], color=colors, edgecolor="white", height=0.68
    )

    ax.axvline(5.0, color="#d68910", linestyle="--", linewidth=1.6, label="Umbral moderado (VIF = 5)")
    ax.axvline(10.0, color="#a93226", linestyle="-.", linewidth=1.6, label="Umbral severo (VIF = 10)")

    max_plot = max(float(plot_df["_vif_plot"].max()), 11.0)
    ax.set_xlim(0.0, max_plot * 1.32)

    for bar, vif_val, r2_val in zip(bars, plot_df["VIF"], plot_df["R² auxiliar"]):
        is_inf = not np.isfinite(vif_val)
        label_txt = (
            "VIF = ∞  (colinealidad exacta)"
            if is_inf
            else f"VIF = {vif_val:.2f}  (R² = {r2_val:.3f})"
        )
        ax.text(
            bar.get_width() + max_plot * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            label_txt,
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if (is_inf or vif_val > 10.0) else "normal",
        )

    ax.set_title(
        "Diagnóstico de Multicolinealidad — Factor de Inflación de Varianza (VIF)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel(r"$\mathrm{VIF}_j = 1 / (1 - R_j^2)$")
    ax.set_ylabel("Predictor médico")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    return fig


def plot_actual_vs_predicted(
    y_train: pd.Series | np.ndarray,
    y_train_pred: np.ndarray,
    y_test: pd.Series | np.ndarray,
    y_test_pred: np.ndarray,
    train_metrics: Mapping[str, float],
    test_metrics: Mapping[str, float],
    model_name: str = "Regresión Lineal (OLS)",
) -> plt.Figure:
    """Grafica valores reales vs. predichos en entrenamiento y prueba con identidad y = ŷ."""
    y_tr = np.asarray(y_train, dtype=float)
    y_te = np.asarray(y_test, dtype=float)
    yp_tr = np.asarray(y_train_pred, dtype=float)
    yp_te = np.asarray(y_test_pred, dtype=float)

    all_vals = np.concatenate([y_tr, y_te, yp_tr, yp_te])
    lim_min = float(np.min(all_vals)) - 10.0
    lim_max = float(np.max(all_vals)) + 10.0

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), constrained_layout=True)

    panels = [
        (axes[0], y_tr, yp_tr, train_metrics, f"Entrenamiento (n = {len(y_tr)})", "#2471a3"),
        (axes[1], y_te, yp_te, test_metrics, f"Prueba (n = {len(y_te)})", "#d35400"),
    ]

    for ax, yt, yp, mets, title, color in panels:
        ax.scatter(
            yt,
            yp,
            alpha=0.65,
            s=36,
            color=color,
            edgecolor="white",
            linewidths=0.5,
            label="Observaciones",
        )
        ax.plot(
            [lim_min, lim_max],
            [lim_min, lim_max],
            color="#c0392b",
            linestyle="--",
            linewidth=2.0,
            label=r"Identidad perfecta ($\hat{y} = y$)",
        )
        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel(r"Valor real de progresión ($y$)")
        ax.set_ylabel(r"Valor predicho ($\hat{y}$)")
        ax.text(
            0.04,
            0.95,
            (
                f"RMSE = {mets['RMSE']:.2f}\n"
                f"MAE  = {mets['MAE']:.2f}\n"
                f"R²   = {mets['R2']:.4f}"
            ),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.2,
            family="monospace",
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#bdc3c7",
            },
        )
        ax.legend(loc="lower right", frameon=True, facecolor="white")

    fig.suptitle(
        f"Evaluación Predictiva — Valores Reales vs. Predichos ({model_name})",
        fontsize=13.5,
        fontweight="bold",
    )
    return fig


def plot_ols_assumption_diagnostics(
    fitted: pd.Series | np.ndarray,
    residuals: pd.Series | np.ndarray,
    studentized_residuals: pd.Series | np.ndarray,
    bp_pvalue: float,
    sw_stat: float,
    sw_pvalue: float,
    dw_stat: float,
) -> plt.Figure:
    """Genera un panel 2x2 de diagnóstico de supuestos OLS sobre entrenamiento."""
    y_hat = np.asarray(fitted, dtype=float)
    resid = np.asarray(residuals, dtype=float)
    stud = np.asarray(studentized_residuals, dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), constrained_layout=True)

    # 1. Residuos vs Predichos (linealidad y homocedasticidad)
    ax0 = axes[0, 0]
    ax0.scatter(
        y_hat,
        resid,
        alpha=0.62,
        s=32,
        color="#2874a6",
        edgecolor="white",
        linewidths=0.4,
    )
    ax0.axhline(0.0, color="#c0392b", linestyle="--", linewidth=1.6, label=r"$e = 0$")
    if len(y_hat) >= 10 and np.std(y_hat) > 0:
        smooth = lowess(resid, y_hat, frac=0.4, return_sorted=True)
        ax0.plot(smooth[:, 0], smooth[:, 1], color="#1e8449", linewidth=2.2, label="Tendencia LOWESS")
    ax0.set_title("1. Residuos vs. Valores Predichos (Linealidad y Homocedasticidad)")
    ax0.set_xlabel(r"Valor predicho ($\hat{y}$)")
    ax0.set_ylabel(r"Residuo ($e = y - \hat{y}$)")
    ax0.margins(y=0.16)
    ax0.text(
        0.03,
        0.95,
        f"Breusch-Pagan p = {bp_pvalue:.4f}",
        transform=ax0.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#bdc3c7"},
    )
    ax0.legend(loc="lower right", frameon=True, facecolor="white")

    # 2. Scale-Location: sqrt(|r_i|) vs Predichos
    ax1 = axes[0, 1]
    sqrt_abs_stud = np.sqrt(np.abs(stud))
    ax1.scatter(
        y_hat,
        sqrt_abs_stud,
        alpha=0.62,
        s=32,
        color="#8e44ad",
        edgecolor="white",
        linewidths=0.4,
    )
    if len(y_hat) >= 10 and np.std(y_hat) > 0:
        smooth_sl = lowess(sqrt_abs_stud, y_hat, frac=0.4, return_sorted=True)
        ax1.plot(smooth_sl[:, 0], smooth_sl[:, 1], color="#d35400", linewidth=2.2, label="Tendencia LOWESS")
    ax1.set_title(r"2. Scale-Location — Dispersión de $\sqrt{|r_i|}$")
    ax1.set_xlabel(r"Valor predicho ($\hat{y}$)")
    ax1.set_ylabel(r"$\sqrt{|\mathrm{Residuo\;estudentizado}|}$")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # 3. Histograma + KDE vs Normal teórica
    ax2 = axes[1, 0]
    sns.histplot(
        resid,
        bins=22,
        stat="density",
        kde=True,
        color="#2e86c1",
        alpha=0.55,
        edgecolor="white",
        line_kws={"linewidth": 2.0, "label": "KDE empírica"},
        ax=ax2,
    )
    r_mean = float(np.mean(resid))
    r_std = float(np.std(resid, ddof=1))
    if r_std > 0:
        x_grid = np.linspace(r_mean - 3.5 * r_std, r_mean + 3.5 * r_std, 200)
        mean_lbl = "0" if abs(r_mean) < 0.05 else f"{r_mean:.1f}"
        ax2.plot(
            x_grid,
            stats.norm.pdf(x_grid, loc=r_mean, scale=r_std),
            color="#c0392b",
            linestyle="--",
            linewidth=2.0,
            label=rf"Normal $\mathcal{{N}}({mean_lbl}, {r_std:.1f}^2)$",
        )
    skew_val = float(pd.Series(resid).skew())
    kurt_val = float(pd.Series(resid).kurt())
    ax2.set_title("3. Distribución de Residuos vs. Normal Teórica")
    ax2.set_xlabel(r"Residuo ($e = y - \hat{y}$)")
    ax2.set_ylabel("Densidad")
    ax2.text(
        0.03,
        0.95,
        f"Asimetría $\\gamma_1$ = {skew_val:+.3f}\nCurtosis $\\gamma_2$  = {kurt_val:+.3f}",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#bdc3c7"},
    )
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    # 4. Q-Q Plot Normal
    ax3 = axes[1, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(stud, dist="norm")
    ax3.scatter(
        osm,
        osr,
        alpha=0.68,
        s=30,
        color="#1f618d",
        edgecolor="white",
        linewidths=0.4,
        label="Cuantiles empíricos",
    )
    ax3.plot(
        osm,
        slope * osm + intercept,
        color="#c0392b",
        linestyle="--",
        linewidth=2.0,
        label="Recta normal teórica",
    )
    ax3.set_title("4. Gráfico Q-Q Normal de Residuos Estudentizados")
    ax3.set_xlabel(r"Cuantiles teóricos $\mathcal{N}(0, 1)$")
    ax3.set_ylabel("Residuos estudentizados observados")
    ax3.text(
        0.03,
        0.95,
        f"Shapiro-Wilk W = {sw_stat:.4f} (p = {sw_pvalue:.4f})\nDurbin-Watson = {dw_stat:.4f}",
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#bdc3c7"},
    )
    ax3.legend(loc="lower right", frameon=True, facecolor="white")

    fig.suptitle(
        "Diagnóstico Visual de Supuestos Clásicos de Regresión Lineal (OLS — Entrenamiento)",
        fontsize=14,
        fontweight="bold",
    )
    return fig


def plot_influence_diagnostics(
    influence_df: pd.DataFrame,
    cook_threshold: float,
    leverage_threshold: float,
    top_n: int = 5,
) -> plt.Figure:
    """Grafica la distancia de Cook por observación y el mapa Residuo vs. Leverage."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), constrained_layout=True)

    cooks = influence_df["cook_d"].to_numpy(dtype=float)
    leverage = influence_df["leverage_hii"].to_numpy(dtype=float)
    stud = influence_df["residuo_estudentizado"].to_numpy(dtype=float)
    positions = np.arange(len(influence_df))

    top_idx = influence_df["cook_d"].nlargest(top_n).index

    # Panel izquierdo: Distancia de Cook
    ax0 = axes[0]
    colors = np.where(cooks > cook_threshold, "#c0392b", "#2874a6")
    ax0.vlines(positions, 0.0, cooks, color=colors, alpha=0.8, linewidth=1.3)
    ax0.scatter(positions, cooks, color=colors, s=18, zorder=3)
    ax0.axhline(
        cook_threshold,
        color="#d35400",
        linestyle="--",
        linewidth=1.8,
        label=f"Umbral exploratorio 4/n = {cook_threshold:.4f}",
    )

    pos_map = {idx: pos for pos, idx in enumerate(influence_df.index)}
    for idx in top_idx:
        pos = pos_map[idx]
        val = float(influence_df.loc[idx, "cook_d"])
        ax0.annotate(
            f"ID {idx}\n({val:.3f})",
            xy=(pos, val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#922b21",
        )

    max_cook = float(np.max(cooks)) if len(cooks) > 0 else 0.0
    if max_cook < 0.1:
        cook_badge = r"($\ll 0.5$ crítico)"
    elif max_cook < 0.5:
        cook_badge = r"($< 0.5$ crítico)"
    elif max_cook < 1.0:
        cook_badge = r"($\geq 0.5$ alerta)"
    else:
        cook_badge = r"($\geq 1.0$ crítico)"

    y_top = max(max_cook, cook_threshold, 1e-4) * 1.32
    ax0.set_ylim(0.0, y_top)
    ax0.set_title(r"1. Distancia de Cook ($D_i$) — Influencia Global por Observación")
    ax0.set_xlabel("Observación en conjunto de entrenamiento (orden interno)")
    ax0.set_ylabel(r"Distancia de Cook ($D_i$)")
    ax0.text(
        0.03,
        0.94,
        (
            f"máx $D_i$ = {max_cook:.4f} {cook_badge}\n"
            f"Observaciones > 4/n: {int(np.sum(cooks > cook_threshold))}"
        ),
        transform=ax0.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#bdc3c7"},
    )
    ax0.legend(loc="upper right", frameon=True, facecolor="white")

    # Panel derecho: Residuos estudentizados vs Leverage
    ax1 = axes[1]
    cook_scale = min(max_cook, 1.0) if max_cook > 0 else 1.0
    sizes = 25.0 + (4200.0 * cooks if max_cook <= 0.25 else 350.0 * (cooks / max(cook_scale, 1e-6)))
    sizes = np.clip(sizes, 25.0, 520.0)
    scatter = ax1.scatter(
        leverage,
        stud,
        s=sizes,
        c=cooks,
        cmap="YlOrRd",
        alpha=0.78,
        edgecolor="#2c3e50",
        linewidths=0.5,
    )
    ax1.axvline(
        leverage_threshold,
        color="#d35400",
        linestyle="--",
        linewidth=1.5,
        label=f"Leverage alto 2(p+1)/n = {leverage_threshold:.3f}",
    )
    ax1.axhline(0.0, color="#7f8c8d", linestyle="-", linewidth=1.0)
    ax1.axhline(2.0, color="#95a5a6", linestyle=":", linewidth=1.2, label=r"Banda $\pm 2\sigma$")
    ax1.axhline(-2.0, color="#95a5a6", linestyle=":", linewidth=1.2)
    ax1.margins(x=0.10, y=0.12)

    for idx in top_idx:
        h_val = float(influence_df.loc[idx, "leverage_hii"])
        r_val = float(influence_df.loc[idx, "residuo_estudentizado"])
        ax1.annotate(
            f"ID {idx}",
            xy=(h_val, r_val),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#78281f",
        )

    cbar = fig.colorbar(scatter, ax=ax1, shrink=0.88)
    cbar.set_label(r"Distancia de Cook ($D_i$)")
    ax1.set_title(r"2. Residuos Estudentizados vs. Leverage ($h_{ii}$)")
    ax1.set_xlabel(r"Leverage ($h_{ii}$)")
    ax1.set_ylabel("Residuo estudentizado interno")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)

    fig.suptitle(
        "Análisis de Observaciones Influyentes — Distancia de Cook y Leverage",
        fontsize=13.5,
        fontweight="bold",
    )
    return fig


def plot_regularization_comparison(coefficients_table: pd.DataFrame) -> plt.Figure:
    """Compara coeficientes estandarizados entre OLS, RidgeCV y LassoCV por predictor."""
    plot_df = coefficients_table[["OLS", "RidgeCV", "LassoCV"]].copy()
    variables = list(plot_df.index)
    y_pos = np.arange(len(variables))
    height = 0.26

    fig, ax = plt.subplots(figsize=(11.8, 6.4), constrained_layout=True)

    # Resaltar visualmente el bloque lipídico colineal s1-s4
    lipid_positions = [i for i, v in enumerate(variables) if v in ("s1", "s2", "s3", "s4")]
    if lipid_positions:
        ax.axhspan(
            min(lipid_positions) - 0.45,
            max(lipid_positions) + 0.45,
            color="#fdebd0",
            alpha=0.55,
            zorder=0,
            label="Bloque lipídico colineal (s1–s4)",
        )

    ax.barh(y_pos + height, plot_df["OLS"], height=height, color="#2471a3", label="OLS (sin regularizar)")
    ax.barh(y_pos, plot_df["RidgeCV"], height=height, color="#1e8449", label="RidgeCV (L2)")
    ax.barh(y_pos - height, plot_df["LassoCV"], height=height, color="#d35400", label="LassoCV (L1)")

    ax.axvline(0.0, color="#2c3e50", linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([FEATURE_DESCRIPTIONS.get(v, v) for v in variables])
    ax.invert_yaxis()
    ax.margins(x=0.06)
    ax.set_xlabel(r"Coeficiente estandarizado $\hat{\beta}_j$ (cambio en target por $+1\sigma$)")
    ax.set_ylabel("Predictor médico")
    ax.set_title(
        "Estabilidad de Coeficientes Estandarizados: OLS vs. RidgeCV (L2) vs. LassoCV (L1)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    return fig


def plot_regularization_paths(
    ridge_path: pd.DataFrame,
    lasso_path: pd.DataFrame,
    ridge_alpha_opt: float,
    lasso_alpha_opt: float,
) -> plt.Figure:
    """Grafica trayectorias de coeficientes estandarizados vs. log10(α) para Ridge y Lasso."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2), constrained_layout=True)

    highlight_colors = {
        "s1": "#c0392b",
        "s2": "#e67e22",
        "s3": "#27ae60",
        "s4": "#8e44ad",
        "s5": "#2980b9",
        "bmi": "#1b4f72",
        "bp": "#117864",
        "sex": "#5d6d7e",
        "age": "#aab7b8",
        "s6": "#95a5a6",
    }

    configs = [
        (axes[0], ridge_path, ridge_alpha_opt, "Trayectoria Ridge (Penalización L2)"),
        (axes[1], lasso_path, lasso_alpha_opt, "Trayectoria Lasso (Penalización L1)"),
    ]

    shared_handles: list[Any] = []
    shared_labels: list[str] = []

    for panel_idx, (ax, path_df, alpha_opt, title) in enumerate(configs):
        log_alphas = np.log10(path_df.index.to_numpy(dtype=float))
        for col in path_df.columns:
            is_lipid = col in ("s1", "s2", "s3", "s4", "s5")
            (line,) = ax.plot(
                log_alphas,
                path_df[col].to_numpy(dtype=float),
                color=highlight_colors.get(col, "#7f8c8d"),
                linewidth=2.3 if is_lipid else 1.4,
                linestyle="-" if is_lipid else "--",
                alpha=0.95 if is_lipid else 0.72,
                label=col,
            )
            if panel_idx == 0:
                shared_handles.append(line)
                shared_labels.append(col)

        ax.axhline(0.0, color="#2c3e50", linewidth=0.9, alpha=0.7)
        if np.isfinite(alpha_opt) and alpha_opt > 0.0:
            alpha_line = ax.axvline(
                np.log10(alpha_opt),
                color="#1c2833",
                linestyle=":",
                linewidth=2.0,
                label=rf"$\alpha^*$ óptimo = {alpha_opt:.3f}",
            )
            ax.legend(
                handles=[alpha_line],
                loc="upper right",
                fontsize=9.0,
                frameon=True,
                facecolor="white",
            )
        ax.margins(y=0.08)
        ax.set_title(title, fontsize=11.8)
        ax.set_xlabel(r"$\log_{10}(\alpha)$")
        ax.set_ylabel(r"Coeficiente estandarizado $\hat{\beta}_j$")

    if shared_handles:
        ncols_leg = min(5, max(1, len(shared_handles)))
        fig.legend(
            shared_handles,
            shared_labels,
            loc="outside lower center",
            ncol=ncols_leg,
            frameon=True,
            facecolor="white",
            fontsize=9.0,
            title="Predictores médicos (trazo sólido: bloque lipídico s1–s5)",
            title_fontsize=9.2,
        )

    fig.suptitle(
        "Contracción de Coeficientes ante Regularización L2 y L1",
        fontsize=13.5,
        fontweight="bold",
    )
    return fig


def plot_sensitivity_coefficients(ols_coef_sensitivity: pd.DataFrame) -> plt.Figure:
    """Compara coeficientes OLS entre Opción 1 (Base), Opción 2 (Winsorizada) y Sin Cook > 4/n."""
    cols = ["Opción 1 (Base)", "Opción 2 (Winsorizada)", "Sin Cook > 4/n"]
    plot_df = ols_coef_sensitivity[cols].copy()
    variables = list(plot_df.index)
    y_pos = np.arange(len(variables))
    height = 0.26

    fig, ax = plt.subplots(figsize=(11.8, 6.2), constrained_layout=True)

    ax.barh(y_pos + height, plot_df[cols[0]], height=height, color="#2471a3", label=cols[0])
    ax.barh(y_pos, plot_df[cols[1]], height=height, color="#27ae60", label=cols[1])
    ax.barh(y_pos - height, plot_df[cols[2]], height=height, color="#d35400", label=cols[2])

    ax.axvline(0.0, color="#2c3e50", linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([FEATURE_DESCRIPTIONS.get(v, v) for v in variables])
    ax.invert_yaxis()
    ax.margins(x=0.06)
    ax.set_xlabel(r"Coeficiente OLS estandarizado $\hat{\beta}_j$ (por $+1\sigma$)")
    ax.set_ylabel("Predictor médico")
    ax.set_title(
        "Análisis de Sensibilidad — Estabilidad de Coeficientes OLS ante Outliers y Puntos Influyentes",
        fontsize=12.8,
        fontweight="bold",
    )
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    return fig


def plot_coefficients_with_ci(
    inference_table: pd.DataFrame,
    exclude_const: bool = True,
) -> plt.Figure:
    """Grafica coeficientes OLS estandarizados con su IC destacando significancia estadística."""
    df_plot = inference_table.copy()
    if exclude_const and "const" in df_plot.index:
        df_plot = df_plot.drop(index="const")

    low_cols = [c for c in df_plot.columns if c.startswith("IC ") and c.endswith("Inf.")]
    high_cols = [c for c in df_plot.columns if c.startswith("IC ") and c.endswith("Sup.")]
    sig_cols = [c for c in df_plot.columns if c.startswith("Significativo")]
    if not (low_cols and high_cols and sig_cols):
        raise ValueError(
            "inference_table debe incluir columnas de IC ('IC ... Inf.', 'IC ... Sup.') "
            "y significancia ('Significativo ...')."
        )
    ci_low_col, ci_high_col, sig_col = low_cols[0], high_cols[0], sig_cols[0]
    ci_label = ci_low_col.replace(" Inf.", "")
    alpha_txt = sig_col.split("p<")[1].rstrip(")") if "p<" in sig_col else "0.05"

    df_plot = df_plot.sort_values(by="Coef. (β̂)", ascending=True)

    coefs = df_plot["Coef. (β̂)"].to_numpy(dtype=float)
    ci_low = df_plot[ci_low_col].to_numpy(dtype=float)
    ci_high = df_plot[ci_high_col].to_numpy(dtype=float)
    pvals = df_plot["p-valor"].to_numpy(dtype=float)
    is_sig = df_plot[sig_col].to_numpy(dtype=bool)
    y_pos = np.arange(len(df_plot))

    fig, ax = plt.subplots(figsize=(12.4, 6.8), constrained_layout=True)

    ax.axvline(0.0, color="#2c3e50", linestyle="--", linewidth=1.4, zorder=1)

    for i, (beta, low, high, pval, sig) in enumerate(zip(coefs, ci_low, ci_high, pvals, is_sig)):
        if sig and beta > 0:
            color = "#c0392b"
        elif sig and beta < 0:
            color = "#1f618d"
        else:
            color = "#7f8c8d"

        ax.errorbar(
            beta,
            y_pos[i],
            xerr=[[beta - low], [high - beta]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.2,
            capsize=4.5,
            markersize=7.5,
            zorder=3,
        )

    x_min = float(np.min(ci_low))
    x_max = float(np.max(ci_high))
    span = max(x_max - x_min, 1.0)
    ax.set_xlim(x_min - 0.08 * span, x_max + 0.30 * span)

    for i, (beta, high, pval, sig) in enumerate(zip(coefs, ci_high, pvals, is_sig)):
        p_txt = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
        star = " *" if sig else ""
        ax.text(
            high + 0.02 * span,
            y_pos[i],
            f"{beta:+.2f}  ({p_txt}){star}",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if sig else "normal",
            color="#1c2833" if sig else "#566573",
        )

    legend_handles = [
        plt.Line2D(
            [0], [0], marker="o", color="#c0392b", linewidth=2.2, markersize=7,
            label=f"Significativo positivo (p < {alpha_txt})",
        ),
        plt.Line2D(
            [0], [0], marker="o", color="#1f618d", linewidth=2.2, markersize=7,
            label=f"Significativo negativo (p < {alpha_txt})",
        ),
        plt.Line2D(
            [0], [0], marker="o", color="#7f8c8d", linewidth=2.2, markersize=7,
            label=f"No significativo (p ≥ {alpha_txt})",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        fontsize=9.2,
    )

    labels = [FEATURE_DESCRIPTIONS.get(idx, idx) for idx in df_plot.index]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(
        rf"Coeficiente OLS estandarizado $\hat{{\beta}}_j$ e Intervalo de Confianza ({ci_label}, por $+1\sigma$)"
    )
    ax.set_ylabel("Factor médico")
    ax.set_title(
        f"Impacto Estimado de Factores Médicos sobre la Progresión de la Diabetes (OLS + {ci_label})",
        fontsize=13,
        fontweight="bold",
    )
    return fig


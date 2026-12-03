# =============================================================================
# ECOGRID FORECAST  ENTRENAMIENTO FINAL REPRODUCIBLE (ETAPA 3)
# Universidad del Bio-Bio  Inteligencia Artificial 2026-2  Tema 14
# Integrantes: Josue Leal Galaz, Juan Merino Troncoso, Jose Pinilla Mercado
# =============================================================================
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
)
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150

SEED = 42
np.random.seed(SEED)

DIR_DATA = "datos"
DIR_MODELS = "modelos"
DIR_FIGS = "figuras"
for d in (DIR_DATA, DIR_MODELS, DIR_FIGS):
    os.makedirs(d, exist_ok=True)

CSV_LIMPIO = os.path.join(DIR_DATA, "datos_limpios_horarios.csv")


def cargar_o_descargar_datos() -> pd.DataFrame:
    """Carga datos_limpios_horarios.csv o lo construye desde Kaggle (PJM) + Open-Meteo."""
    if os.path.exists(CSV_LIMPIO):
        print(f"[LOG] Cargando dataset local desde {CSV_LIMPIO}...")
        return pd.read_csv(CSV_LIMPIO, parse_dates=["timestamp"], index_col="timestamp").sort_index()

    print("[LOG] Descargando PJME_hourly.csv desde Kaggle (kagglehub)...")
    import kagglehub

    ruta_ds = kagglehub.dataset_download("robikscube/hourly-energy-consumption")
    ruta_pjm = os.path.join(ruta_ds, "PJME_hourly.csv")
    df_pjm = pd.read_csv(ruta_pjm).rename(columns={"Datetime": "timestamp", "PJME_MW": "demanda_mw"})
    df_pjm["timestamp"] = pd.to_datetime(df_pjm["timestamp"])
    # Promediar marcas duplicadas por cambio de hora (DST)
    df_pjm = df_pjm.groupby("timestamp", as_index=False)["demanda_mw"].mean().sort_values("timestamp")

    f_min, f_max = df_pjm["timestamp"].min(), df_pjm["timestamp"].max()
    print(f"[LOG] Descargando clima histórico Open-Meteo ({f_min.year}-{f_max.year})...")
    bloques = []
    for anio in range(int(f_min.year), int(f_max.year) + 1):
        s_str = f"{anio}-01-01" if anio > int(f_min.year) else f_min.strftime("%Y-%m-%d")
        e_str = f"{anio}-12-31" if anio < int(f_max.year) else f_max.strftime("%Y-%m-%d")
        resp = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": 39.9526,
                "longitude": -75.1652,
                "start_date": s_str,
                "end_date": e_str,
                "hourly": "temperature_2m,relative_humidity_2m,cloud_cover,wind_speed_10m",
                "timezone": "America/New_York",
            },
            timeout=30,
        )
        resp.raise_for_status()
        h = resp.json()["hourly"]
        bloques.append(
            pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(h["time"]),
                    "temp_c": h["temperature_2m"],
                    "humedad_pct": h["relative_humidity_2m"],
                    "nubosidad_pct": h["cloud_cover"],
                    "viento_kmh": h["wind_speed_10m"],
                }
            )
        )
        time.sleep(0.15)

    df_w = pd.concat(bloques, ignore_index=True).groupby("timestamp", as_index=False).mean()
    df = pd.merge(df_pjm, df_w, on="timestamp", how="inner").set_index("timestamp").sort_index()
    df = df.interpolate(method="time", limit=6).dropna()
    df.to_csv(CSV_LIMPIO)
    print(f"[LOG] Dataset guardado en {CSV_LIMPIO} ({len(df):,} horas, 0 nulos).")
    return df


def crear_features_horarias_24h(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Genera variables para pronostico directo a horizonte de 24 horas SIN data leakage.
    Nota clave: NO usa lag_1h ni ventanas terminadas en t-1; todos los rezagos y
    ventanas moviles parten desde t-24h para que la prediccion de un dia completo (24 h)
    use unicamente informacion disponible al momento del pronostico.
    """
    d = df.copy()
    d["lag_24h"] = d["demanda_mw"].shift(24)
    d["lag_48h"] = d["demanda_mw"].shift(48)
    d["lag_168h"] = d["demanda_mw"].shift(168)

    # Ventanas moviles desplazadas 24 horas (sin fuga de informacion intradiaria)
    d["rolling_mean_24h"] = d["demanda_mw"].shift(24).rolling(24).mean()
    d["rolling_std_24h"] = d["demanda_mw"].shift(24).rolling(24).std()
    d["rolling_mean_168h"] = d["demanda_mw"].shift(24).rolling(168).mean()

    # Codificacion ciclica trigonometrica y calendario
    hora = d.index.hour
    mes = d.index.month
    d["hora_sin"] = np.sin(2 * np.pi * hora / 24.0)
    d["hora_cos"] = np.cos(2 * np.pi * hora / 24.0)
    d["mes_sin"] = np.sin(2 * np.pi * mes / 12.0)
    d["mes_cos"] = np.cos(2 * np.pi * mes / 12.0)
    d["dia_semana"] = d.index.dayofweek
    d["es_fin_semana"] = (d["dia_semana"] >= 5).astype(int)

    d = d.dropna()
    features = [
        "temp_c", "humedad_pct", "nubosidad_pct", "viento_kmh",
        "lag_24h", "lag_48h", "lag_168h",
        "rolling_mean_24h", "rolling_std_24h", "rolling_mean_168h",
        "hora_sin", "hora_cos", "mes_sin", "mes_cos", "dia_semana", "es_fin_semana",
    ]
    return d, features


def crear_features_diarias_7d(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Agrega la serie a resolucion diaria (demanda promedio diaria en MW y clima diario)
    para el objetivo secundario: pronostico a 7 dias con rezagos disponibles a t-7d.
    """
    diario = df.resample("D").agg(
        {
            "demanda_mw": "mean",
            "temp_c": "mean",
            "humedad_pct": "mean",
            "nubosidad_pct": "mean",
            "viento_kmh": "mean",
        }
    ).dropna()

    diario["temp_max"] = df["temp_c"].resample("D").max().reindex(diario.index)
    diario["temp_min"] = df["temp_c"].resample("D").min().reindex(diario.index)
    diario["lag_7d"] = diario["demanda_mw"].shift(7)
    diario["lag_14d"] = diario["demanda_mw"].shift(14)
    diario["rolling_mean_7d"] = diario["demanda_mw"].shift(7).rolling(7).mean()
    diario["mes_sin"] = np.sin(2 * np.pi * diario.index.month / 12.0)
    diario["mes_cos"] = np.cos(2 * np.pi * diario.index.month / 12.0)
    diario["dia_semana"] = diario.index.dayofweek
    diario["es_fin_semana"] = (diario["dia_semana"] >= 5).astype(int)
    diario = diario.dropna()

    features = [
        "temp_c", "temp_max", "temp_min", "humedad_pct", "nubosidad_pct", "viento_kmh",
        "lag_7d", "lag_14d", "rolling_mean_7d",
        "mes_sin", "mes_cos", "dia_semana", "es_fin_semana",
    ]
    return diario, features


def evaluar(y_real, y_pred, nombre: str) -> dict:
    return {
        "modelo": nombre,
        "mae_mw": round(float(mean_absolute_error(y_real, y_pred)), 2),
        "rmse_mw": round(float(root_mean_squared_error(y_real, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_real, y_pred) * 100.0), 2),
    }


def main():
    df = cargar_o_descargar_datos()

    # =========================================================================
    # A. MODELO PRINCIPAL: PRONOSTICO HORARIO A 24 HORAS
    # =========================================================================
    print("\n=== A. ENTRENAMIENTO HORARIO (HORIZONTE 24 HORAS SIN DATA LEAKAGE) ===")
    df_h, feat_h = crear_features_horarias_24h(df)
    corte_h = int(len(df_h) * 0.85)
    tr_h, te_h = df_h.iloc[:corte_h], df_h.iloc[corte_h:]
    X_tr, y_tr = tr_h[feat_h], tr_h["demanda_mw"]
    X_te, y_te = te_h[feat_h], te_h["demanda_mw"]

    print(f"[LOG] Horario Train/Val: {len(tr_h):,} filas | Test (15%): {len(te_h):,} filas")

    resultados_h = []
    # Baselines en el mismo horizonte (24h / 168h / Lineal)
    pred_p24 = X_te["lag_24h"].values
    pred_p168 = X_te["lag_168h"].values
    resultados_h.append(evaluar(y_te, pred_p24, "Baseline 1a: Persistencia 24h"))
    resultados_h.append(evaluar(y_te, pred_p168, "Baseline 1b: Persistencia 168h"))

    cols_lr = ["temp_c", "humedad_pct", "nubosidad_pct", "viento_kmh", "hora_sin", "hora_cos", "mes_sin", "mes_cos", "es_fin_semana"]
    lr_h = LinearRegression().fit(X_tr[cols_lr], y_tr)
    pred_lr = lr_h.predict(X_te[cols_lr])
    resultados_h.append(evaluar(y_te, pred_lr, "Baseline 2: Regresion Lineal Multiple"))

    # Dos configuraciones de LightGBM con TimeSeriesSplit (5 folds)
    tscv = TimeSeriesSplit(n_splits=5)
    configs = {
        "LightGBM Config 1 (Base)": dict(
            n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1
        ),
        "LightGBM Config 2 (Regularizado)": dict(
            n_estimators=800, learning_rate=0.03, num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=30, random_state=SEED, n_jobs=-1, verbose=-1
        ),
    }

    modelos_h = {}
    cv_scores = {}
    for nombre, params in configs.items():
        mapes_cv = []
        for tr_i, va_i in tscv.split(X_tr):
            m_cv = lgb.LGBMRegressor(**params).fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
            p_va = m_cv.predict(X_tr.iloc[va_i])
            mapes_cv.append(mean_absolute_percentage_error(y_tr.iloc[va_i], p_va) * 100.0)
        cv_mean = round(float(np.mean(mapes_cv)), 2)
        cv_scores[nombre] = cv_mean
        print(f"[LOG] {nombre} -> MAPE CV (5 folds): {cv_mean:.2f}%")

        modelo = lgb.LGBMRegressor(**params).fit(X_tr, y_tr)
        pred = modelo.predict(X_te)
        res = evaluar(y_te, pred, nombre)
        res["mape_cv_pct"] = cv_mean
        resultados_h.append(res)
        modelos_h[nombre] = (modelo, pred)

    df_res_h = pd.DataFrame(resultados_h).sort_values("mape_pct").reset_index(drop=True)
    print("\n--- TABLA COMPARATIVA HORARIA (HORIZONTE 24 H EN TEST 15%) ---")
    print(df_res_h.to_string(index=False))

    mejor_nombre_h = df_res_h.loc[0, "modelo"]
    mejor_lgb_h, mejor_pred_h = modelos_h[mejor_nombre_h]

    # Regresion Cuantilica para Banda de Confianza al 95% (percentiles 2.5% y 97.5%)
    print("\n[LOG] Entrenando modelos cuantilicos LightGBM (alpha=0.025 y alpha=0.975) para IC 95%...")
    params_q = dict(
        n_estimators=600, learning_rate=0.04, num_leaves=45, subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbose=-1
    )
    lgb_q025 = lgb.LGBMRegressor(objective="quantile", alpha=0.025, **params_q).fit(X_tr, y_tr)
    lgb_q975 = lgb.LGBMRegressor(objective="quantile", alpha=0.975, **params_q).fit(X_tr, y_tr)
    pred_low = lgb_q025.predict(X_te)
    pred_high = lgb_q975.predict(X_te)
    cobertura_95 = round(float(np.mean((y_te.values >= pred_low) & (y_te.values <= pred_high)) * 100.0), 2)
    print(f"[LOG] Cobertura empirica de la banda de confianza 95% en Test: {cobertura_95:.2f}%")

    # =========================================================================
    # B. MODELO SECUNDARIO: PRONOSTICO DIARIO A 7 DIAS
    # =========================================================================
    print("\n=== B. ENTRENAMIENTO DIARIO (HORIZONTE 7 DIAS POR AGREGACION) ===")
    df_d, feat_d = crear_features_diarias_7d(df)
    corte_d = int(len(df_d) * 0.85)
    tr_d, te_d = df_d.iloc[:corte_d], df_d.iloc[corte_d:]
    X_tr_d, y_tr_d = tr_d[feat_d], tr_d["demanda_mw"]
    X_te_d, y_te_d = te_d[feat_d], te_d["demanda_mw"]

    resultados_d = [
        evaluar(y_te_d, X_te_d["lag_7d"].values, "Baseline Diario: Persistencia 7 dias")
    ]
    lgb_d = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbose=-1
    ).fit(X_tr_d, y_tr_d)
    pred_d = lgb_d.predict(X_te_d)
    resultados_d.append(evaluar(y_te_d, pred_d, "LightGBM Diario (Horizonte 7 dias)"))

    lgb_d_q025 = lgb.LGBMRegressor(objective="quantile", alpha=0.025, n_estimators=300, learning_rate=0.04, num_leaves=23, random_state=SEED, verbose=-1).fit(X_tr_d, y_tr_d)
    lgb_d_q975 = lgb.LGBMRegressor(objective="quantile", alpha=0.975, n_estimators=300, learning_rate=0.04, num_leaves=23, random_state=SEED, verbose=-1).fit(X_tr_d, y_tr_d)

    df_res_d = pd.DataFrame(resultados_d)
    print("\n--- TABLA COMPARATIVA DIARIA (HORIZONTE 7 DIAS EN TEST 15%) ---")
    print(df_res_d.to_string(index=False))

    # =========================================================================
    # C. GUARDADO DE MODELOS, DATOS DE TEST Y METRICAS PARA STREAMLIT (app.py)
    # =========================================================================
    joblib.dump(mejor_lgb_h, os.path.join(DIR_MODELS, "lgbm_horario.pkl"))
    joblib.dump(lgb_q025, os.path.join(DIR_MODELS, "lgbm_q025.pkl"))
    joblib.dump(lgb_q975, os.path.join(DIR_MODELS, "lgbm_q975.pkl"))
    joblib.dump(lr_h, os.path.join(DIR_MODELS, "lr_baseline.pkl"))
    joblib.dump(lgb_d, os.path.join(DIR_MODELS, "lgbm_diario.pkl"))
    joblib.dump(lgb_d_q025, os.path.join(DIR_MODELS, "lgbm_diario_q025.pkl"))
    joblib.dump(lgb_d_q975, os.path.join(DIR_MODELS, "lgbm_diario_q975.pkl"))

    te_h.to_csv(os.path.join(DIR_MODELS, "test_horario.csv"))
    te_d.to_csv(os.path.join(DIR_MODELS, "test_diario.csv"))

    resumen_json = {
        "mejor_modelo_horario": mejor_nombre_h,
        "cobertura_banda_95_pct": cobertura_95,
        "features_horarias": feat_h,
        "features_lineal": cols_lr,
        "features_diarias": feat_d,
        "resultados_horarios": resultados_h,
        "resultados_diarios": resultados_d,
        "rango_test_horario": [str(te_h.index.min()), str(te_h.index.max())],
    }
    with open(os.path.join(DIR_MODELS, "metricas_finales.json"), "w", encoding="utf-8") as f:
        json.dump(resumen_json, f, ensure_ascii=False, indent=2)
    print(f"\n[LOG] Modelos y artefactos exportados en '{DIR_MODELS}/' correctamente.")

    # =========================================================================
    # D. GRAFICOS FINALES PARA EL INFORME Y PRESENTACION
    # =========================================================================
    # 1. Pronostico 7 dias horarios con Banda de Confianza 95%
    w = 168
    idx_w = y_te.index[:w]
    plt.figure(figsize=(11, 4.3))
    plt.plot(idx_w, y_te.values[:w], label="Consumo Real (PJM East)", color="#1E293B", linewidth=1.9)
    plt.plot(idx_w, mejor_pred_h[:w], label=f"{mejor_nombre_h} (24h)", color="#D97706", linewidth=1.8)
    plt.fill_between(idx_w, pred_low[:w], pred_high[:w], color="#FDE68A", alpha=0.45, label=f"IC 95% Cuantilico (Cob: {cobertura_95}%)")
    plt.plot(idx_w, pred_p24[:w], label="Baseline: Persistencia 24h", color="#64748B", linewidth=1.2, linestyle="--")
    plt.title("Pronostico Horario a 24 h con Banda de Confianza al 95% (Muestra de 7 Dias en Test)")
    plt.xlabel("Fecha")
    plt.ylabel("Demanda (MW)")
    plt.legend(ncol=2, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGS, "pronostico_24h_banda95.png"), dpi=150)
    plt.close()

    # 2. Importancia SHAP en el modelo horario sin lag_1h
    X_shap = X_te.sample(n=min(2000, len(X_te)), random_state=SEED)
    explainer = shap.TreeExplainer(mejor_lgb_h)
    shap_vals = explainer.shap_values(X_shap)
    plt.figure(figsize=(8.5, 4.8))
    shap.summary_plot(shap_vals, X_shap, plot_type="bar", show=False)
    plt.title("Importancia de Variables (SHAP)  Modelo Horario a 24 h")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGS, "shap_horario_24h.png"), dpi=150)
    plt.close()

    # 3. Error promedio (MAPE) por hora del dia (analisis de errores)
    df_err = pd.DataFrame({"real": y_te.values, "pred": mejor_pred_h, "hora": y_te.index.hour})
    df_err["ape"] = np.abs((df_err["real"] - df_err["pred"]) / df_err["real"]) * 100.0
    err_hora = df_err.groupby("hora")["ape"].mean()
    plt.figure(figsize=(9.5, 3.8))
    plt.bar(err_hora.index, err_hora.values, color="#0F3D5E")
    plt.axhline(err_hora.mean(), color="#D97706", linestyle="--", linewidth=1.5, label=f"MAPE global ({err_hora.mean():.2f}%)")
    plt.title("Analisis de Errores: MAPE Promedio por Hora del Dia (Test 15%)")
    plt.xlabel("Hora del dia (America/New_York)")
    plt.ylabel("MAPE (%)")
    plt.xticks(range(24))
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGS, "error_por_hora.png"), dpi=150)
    plt.close()

    print(f"[LOG] Graficos finales guardados en '{DIR_FIGS}/'. Proceso terminado con exito.")


if __name__ == "__main__":
    main()

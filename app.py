# =============================================================================
# ECOGRID FORECAST  INTERFAZ FINAL FUNCIONAL EN STREAMLIT (ETAPA 3)
# Universidad del Bio-Bio Inteligencia Artificial 2026-2 Tema 14
# Integrantes: Josue Leal Galaz, Juan Merino Troncoso, Jose Pinilla Mercado
# =============================================================================
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

st.set_page_config(page_title="EcoGrid Forecast UBB", layout="wide")

DIR_MODELS = "modelos"


@st.cache_resource
def cargar_artefactos():
    """Carga los modelos entrenados, metricas y conjuntos de prueba cronologicos."""
    with open(os.path.join(DIR_MODELS, "metricas_finales.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    artefactos = {
        "meta": meta,
        "lgb_h": joblib.load(os.path.join(DIR_MODELS, "lgbm_horario.pkl")),
        "q025_h": joblib.load(os.path.join(DIR_MODELS, "lgbm_q025.pkl")),
        "q975_h": joblib.load(os.path.join(DIR_MODELS, "lgbm_q975.pkl")),
        "lr_h": joblib.load(os.path.join(DIR_MODELS, "lr_baseline.pkl")),
        "lgb_d": joblib.load(os.path.join(DIR_MODELS, "lgbm_diario.pkl")),
        "q025_d": joblib.load(os.path.join(DIR_MODELS, "lgbm_diario_q025.pkl")),
        "q975_d": joblib.load(os.path.join(DIR_MODELS, "lgbm_diario_q975.pkl")),
        "te_h": pd.read_csv(os.path.join(DIR_MODELS, "test_horario.csv"), parse_dates=["timestamp"], index_col="timestamp"),
        "te_d": pd.read_csv(os.path.join(DIR_MODELS, "test_diario.csv"), parse_dates=["timestamp"], index_col="timestamp"),
    }
    return artefactos


st.title("EcoGrid Forecast  Sistema Predictivo de Demanda Electrica")
st.caption("Universidad del Bio-Bio  Ingenieria Civil en Informatica  Inteligencia Artificial (Tema 14)")

if not os.path.exists(os.path.join(DIR_MODELS, "metricas_finales.json")):
    st.error("No se encontraron los modelos entrenados en la carpeta 'modelos/'. Ejecuta primero: `python train.py`")
    st.stop()

art = cargar_artefactos()
meta = art["meta"]
te_h = art["te_h"]
te_d = art["te_d"]

# =============================================================================
# BARRA LATERAL: PARAMETROS Y SIMULADOR CLIMATICO
# =============================================================================
st.sidebar.header("1. Parametros del Pronostico")
horizonte = st.sidebar.radio("Horizonte de prediccion", ["24 Horas (Resolucion Horaria)", "7 Dias (Resolucion Diaria)"])

es_horario = horizonte.startswith("24")
if es_horario:
    modelo_base = st.sidebar.selectbox("Baseline de comparacion", ["Persistencia 24h", "Persistencia 168h", "Regresion Lineal Multiple"])
    fechas_disp = sorted(pd.Series(te_h.index.date).unique())[:-1]
    fecha_sel = st.sidebar.date_input("Fecha a pronosticar (Test 2016–2018)", value=fechas_disp[10], min_value=fechas_disp[0], max_value=fechas_disp[-1])
else:
    modelo_base = "Persistencia 7 dias"
    fechas_disp = sorted(pd.Series(te_d.index.date).unique())[:-7]
    fecha_sel = st.sidebar.date_input("Fecha de inicio (ventana de 7 dias)", value=fechas_disp[10], min_value=fechas_disp[0], max_value=fechas_disp[-1])

st.sidebar.header("2. Simulador de Escenario Climatico")
delta_temp = st.sidebar.slider("Variacion de temperatura sobre el clima real (grados Celsius)", min_value=-5.0, max_value=5.0, value=0.0, step=0.5)
st.sidebar.caption("Al mover el deslizador se recalcula en vivo la demanda pronosticada, la banda del 95% y los valores SHAP.")

# =============================================================================
# CALCULO EN VIVO DEL PRONOSTICO (REAL vs. LIGHTGBM vs. BASELINE)
# =============================================================================
if es_horario:
    mask = te_h.index.date == fecha_sel
    ventana = te_h.loc[mask].copy()
    if len(ventana) == 0:
        st.warning("No hay registros completos para la fecha seleccionada. Elige otro dia.")
        st.stop()

    feat_cols = meta["features_horarias"]
    X_orig = ventana[feat_cols].copy()
    X_sim = X_orig.copy()
    X_sim["temp_c"] = X_sim["temp_c"] + delta_temp

    y_real = ventana["demanda_mw"].values
    y_ia_orig = art["lgb_h"].predict(X_orig)
    y_ia = art["lgb_h"].predict(X_sim)
    y_low = np.minimum(art["q025_h"].predict(X_sim), y_ia)
    y_high = np.maximum(art["q975_h"].predict(X_sim), y_ia)

    if modelo_base == "Persistencia 24h":
        y_base = ventana["lag_24h"].values
    elif modelo_base == "Persistencia 168h":
        y_base = ventana["lag_168h"].values
    else:
        y_base = art["lr_h"].predict(X_sim[meta["features_lineal"]])

    modelo_shap = art["lgb_h"]
    etiquetas_x = [t.strftime("%H:%M") for t in ventana.index]
else:
    start_ts = pd.Timestamp(fecha_sel)
    end_ts = start_ts + pd.Timedelta(days=6)
    ventana = te_d.loc[(te_d.index >= start_ts) & (te_d.index <= end_ts)].copy()
    if len(ventana) == 0:
        st.warning("No hay suficientes dias en esa ventana. Elige una fecha anterior.")
        st.stop()

    feat_cols = meta["features_diarias"]
    X_orig = ventana[feat_cols].copy()
    X_sim = X_orig.copy()
    X_sim["temp_c"] = X_sim["temp_c"] + delta_temp
    X_sim["temp_max"] = X_sim["temp_max"] + delta_temp
    X_sim["temp_min"] = X_sim["temp_min"] + delta_temp

    y_real = ventana["demanda_mw"].values
    y_ia_orig = art["lgb_d"].predict(X_orig)
    y_ia = art["lgb_d"].predict(X_sim)
    y_low = np.minimum(art["q025_d"].predict(X_sim), y_ia)
    y_high = np.maximum(art["q975_d"].predict(X_sim), y_ia)
    y_base = ventana["lag_7d"].values

    modelo_shap = art["lgb_d"]
    etiquetas_x = [t.strftime("%d-%b") for t in ventana.index]

# Métricas en la ventana seleccionada
mape_ia = float(np.mean(np.abs((y_real - y_ia_orig) / y_real)) * 100.0)
rmse_ia = float(np.sqrt(np.mean((y_real - y_ia_orig) ** 2)))
mape_base = float(np.mean(np.abs((y_real - y_base) / y_real)) * 100.0)

idx_pico = int(np.argmax(y_ia))
pico_mw = float(y_ia[idx_pico])
delta_pico_mw = float(pico_mw - np.max(y_ia_orig))

# Alerta operativa de horario punta
umbral_alto = 42000.0
umbral_mod = 36000.0
nivel_alerta = "ALTA" if pico_mw >= umbral_alto else ("MODERADA" if pico_mw >= umbral_mod else "NORMAL")

# =============================================================================
# PANEL SUPERIOR: KPIs EN VIVO
# =============================================================================
c1, c2, c3 = st.columns(3)
c1.metric(
    "Demanda Punta Pronosticada",
    f"{pico_mw:,.0f} MW",
    f"{delta_pico_mw:+,.0f} MW por clima ({etiquetas_x[idx_pico]})" if delta_temp != 0 else f"Pico en {etiquetas_x[idx_pico]}",
)
c2.metric(
    "Error en Ventana (MAPE IA vs. Baseline)",
    f"{mape_ia:.2f} %",
    f"Baseline {modelo_base}: {mape_base:.2f}% | RMSE: {rmse_ia:,.0f} MW",
)
c3.metric(
    "Alerta de Demanda Punta (18:00–22:00)",
    nivel_alerta,
    f"Ajuste térmico aplicado: {delta_temp:+.1f} °C",
)

# =============================================================================
# PANEL CENTRAL
# =============================================================================
tab_curva, tab_shap, tab_tabla, tab_resumen = st.tabs(
    ["Curva de Pronostico", "Explicabilidad (SHAP)", "Tabla y Exportacion CSV", "Metricas Globales (Test 15%)"]
)

with tab_curva:
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.plot(etiquetas_x, y_real, label="Consumo Real (PJM East)", color="#1E293B", linewidth=2.2, marker="o", markersize=4)
    ax.plot(etiquetas_x, y_ia, label=f"Pronostico LightGBM ({delta_temp:+.1f} °C)", color="#D97706", linewidth=2.2, marker="s", markersize=4)
    ax.fill_between(etiquetas_x, y_low, y_high, color="#FDE68A", alpha=0.45, label="Banda de Confianza 95% (Cuantilica)")
    ax.plot(etiquetas_x, y_base, label=f"Baseline: {modelo_base}", color="#64748B", linewidth=1.5, linestyle="--")
    ax.set_ylabel("Demanda (MW)")
    ax.set_xlabel("Hora" if es_horario else "Dia")
    ax.set_title(f"Pronostico vs. Consumo Real  {fecha_sel}")
    if es_horario:
        ax.set_xticks(range(0, len(etiquetas_x), 2))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)

with tab_shap:
    explainer = shap.TreeExplainer(modelo_shap)
    shap_vals = explainer.shap_values(X_sim)
    imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=feat_cols).sort_values(ascending=True)
    fig_s, ax_s = plt.subplots(figsize=(9.0, 4.4))
    ax_s.barh(imp.index[-10:], imp.values[-10:], color="#0F3D5E")
    ax_s.set_xlabel("Impacto medio absoluto en la prediccion (MW)")
    ax_s.set_title("Top 10 Variables Mas Influyentes en esta Ventana (SHAP)")
    ax_s.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig_s)

with tab_tabla:
    df_out = pd.DataFrame(
        {
            "Fecha / Hora": [str(t) for t in ventana.index],
            "Temp. Escenario (C)": np.round(X_sim["temp_c"].values, 1),
            "Real (MW)": np.round(y_real, 1),
            "Pronostico IA (MW)": np.round(y_ia, 1),
            "IC 95% Inf (MW)": np.round(y_low, 1),
            "IC 95% Sup (MW)": np.round(y_high, 1),
            f"Baseline {modelo_base} (MW)": np.round(y_base, 1),
        }
    )
    st.dataframe(df_out, width="stretch")
    st.download_button(
        "Descargar pronostico en CSV",
        df_out.to_csv(index=False).encode("utf-8"),
        file_name=f"pronostico_ecogrid_{fecha_sel}.csv",
        mime="text/csv",
    )

with tab_resumen:
    st.subheader("Resultados Globales en el 15% Cronologico de Prueba")
    st.write("**Horizonte 24 Horas (Resolucion Horaria):**")
    st.dataframe(pd.DataFrame(meta["resultados_horarios"]), width="stretch")
    st.write(f"Cobertura empirica de la banda de confianza al 95% (regresion cuantilica): **{meta['cobertura_banda_95_pct']}%**")
    st.write("**Horizonte 7 Dias (Resolucion Diaria):**")
    st.dataframe(pd.DataFrame(meta["resultados_diarios"]), width="stretch")

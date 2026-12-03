# EcoGrid Forecast — Predicción de Demanda de Energía Eléctrica (Tema 14)

**Universidad del Bío-Bío** · Facultad de Ciencias Empresariales · Ingeniería Civil en Informática (Sede Chillán)  
**Asignatura:** Inteligencia Artificial (2026-2) · **Docente:** Danelys Brito  
**Integrantes:** Josue Leal Galaz · Juan Merino Troncoso · José Pinilla Mercado

## Descripción del Proyecto
Sistema de aprendizaje automático supervisado para pronosticar la demanda de energía eléctrica en horizontes de **24 horas (resolución horaria)** y **7 días (resolución diaria)** integrando series históricas de consumo (**PJM East**, `PJME_hourly.csv`) y variables meteorológicas (**Open-Meteo Historical Weather API**).

- **Técnica principal:** LightGBM Regressor (comparación de 2 configuraciones de hiperparámetros con `TimeSeriesSplit` de 5 folds, sin fuga de datos).
- **Incertidumbre:** Banda de confianza al 95% estimada mediante regresión cuantílica (`alpha = 0.025` y `0.975`).
- **Explicabilidad:** Valores SHAP (`shap.TreeExplainer`) por horizonte y ventana seleccionada.
- **Baselines:** Persistencia Estacional (24 h, 168 h y 7 días) y Regresión Lineal Múltiple.

## Estructura del Repositorio
```text
.
├── train.py               # Pipeline reproducible: descarga, limpieza, entrenamiento, evaluación y gráficos
├── app.py                 # Interfaz web interactiva en Streamlit conectada a los modelos .pkl
├── requirements.txt       # Dependencias exactas de Python
├── README.md              # Instrucciones de reproducción paso a paso
├── datos/                 # Dataset limpio generado (datos_limpios_horarios.csv)
├── modelos/               # Modelos exportados (.pkl), métricas JSON y splits de prueba
└── figuras/               # Gráficos generados para el informe y la presentación
```

## Instrucciones de Reproducción (Desde Cero)

1. **Clonar el repositorio o descomprimir el ZIP** y abrir una terminal en la carpeta del proyecto.
2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Ejecutar el entrenamiento reproducible** (semilla fija `SEED = 42`; descarga automáticamente `PJME_hourly.csv` desde Kaggle y el clima horario desde Open-Meteo si no existe `datos/datos_limpios_horarios.csv`):
   ```bash
   python train.py
   ```
   Al finalizar, se crearán las carpetas `modelos/` (con los `.pkl` y `metricas_finales.json`) y `figuras/`.
4. **Lanzar la interfaz gráfica funcional en Streamlit:**
   ```bash
   python -m streamlit run app.py
   ```
   Se abrirá automáticamente en `http://localhost:8501`.

## Fuentes de Datos y Licencias
- **PJM Hourly Energy Consumption (`PJME_hourly.csv`):** Kaggle (`robikscube/hourly-energy-consumption`, licencia CC0: Public Domain).
- **Open-Meteo Historical Weather API:** Datos meteorológicos horarios ERA5 (`https://open-meteo.com/en/docs/historical-weather-api`, licencia CC BY 4.0 para uso no comercial/académico).

<div align="center">

# Preprocesado de datos financieros para machine learning

**Pipeline de López de Prado sobre BTC/USDT a 1 minuto (2023–2026): dollar bars, diferenciación fraccional con d = 0,4 (correlación 0,99 con el precio y estacionaria), limpieza de covarianza con Marchenko–Pastur, triple barrera y validación cruzada con purga y embargo**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![Estado](https://img.shields.io/badge/estado-entregado-2B6CB0)

Máster MIAX · Bloque 3 · Marzo 2026<br>
Mateo Santos García · Óscar Romero Quincoces

[**Notebook principal**](PREPROCESADO_DATOS_FINANCIEROS_.ipynb) · [Defensa oral](docs/DEFENSA_ORAL.md) · [Guion del vídeo](docs/GUIA_VIDEO_PREPROCESADO.md) · [Enunciado (PDF)](docs/ENUNCIADO_TAREA.pdf)

</div>

> **EN** — Financial data preprocessing pipeline following López de Prado on 3 years of 1-minute BTC/USDT: tick/volume/dollar bars,
> fixed-width fractional differencing (d = 0.4, ADF p = 0.013, 0.99 correlation), Marchenko–Pastur covariance denoising, triple-barrier labels and purged/embargoed CV.

---

<p align="center"><img src="docs/img/memoria_vs_d_fracdiff.png" width="90%" alt="Correlación con la serie original según el grado de diferenciación d"></p>
<p align="center"><sub>Memoria conservada frente al grado de diferenciación: con d = 0,4 la serie ya es estacionaria (ADF p = 0,013) y mantiene una correlación de 0,990 con el precio original.</sub></p>

## En una frase

> Se transforman 1,58 millones de velas de 1 minuto de BTC/USDT en **128.613 dollar bars**, se busca el menor grado de
> **diferenciación fraccional** que hace la serie estacionaria sin borrar su memoria, se **limpia la covarianza** de
> 10 criptomonedas con teoría de matrices aleatorias, se **etiquetan** los eventos con triple barrera y se diseñan
> particiones de **validación cruzada con purga y embargo**. Cada técnica vale un 20 % de la nota.

## Resultados

Ventana del 28/02/2023 al 28/02/2026 (dataset de Kaggle `mczielinski/bitcoin-historical-data`). Las cifras salen de las
salidas del notebook principal y describen los datos; no hay modelo predictivo ni resultados fuera de muestra.

**1. Barras alternativas** (referencia: velas temporales de 1 minuto)

| Tipo de barra | Barras | Curtosis de los retornos | Asimetría |
|---|---:|---:|---:|
| Temporal 1 min (referencia) | 1.578.520 | 48,48 | −0,170 |
| Tick bars (10 velas) | 157.852 | 23,57 | −0,261 |
| Volume bars (10 BTC) | 137.729 | 5,14 | −0,023 |
| **Dollar bars (750.000 $)** | **128.613** | **5,20** | **−0,020** |

**2. Diferenciación fraccional (FFD)** (referencia: d = 0 y d = 1)

| d | p-valor ADF | ¿Estacionaria? | Correlación con el precio |
|---:|---:|:---:|---:|
| 0,0 | 0,276 | No | 1,000 |
| 0,2 | 0,120 | No | 0,999 |
| **0,4** | **0,013** | **Sí** | **0,990** |
| 0,6 | 0,0001 | Sí | 0,955 |
| 0,8 | < 0,0001 | Sí | 0,779 |
| 1,0 | < 0,0001 | Sí | 0,001 |

**3. Limpieza de la covarianza** (10 criptomonedas, velas de 5 minutos, 581.488 retornos): solo el primer autovalor
supera el límite de Marchenko–Pastur (1,0083); el resto se sustituye por su media. El número de condición baja de
100,19 a 55,17.

**4. Triple barrera** (ventana de 20 barras, 128.573 eventos)

| Umbral | −1 | 0 | +1 |
|---|---:|---:|---:|
| **Fijo 1 % (elegido)** | 21,5 % | 57,0 % | 21,5 % |
| Fijo 2 % | 4,7 % | 90,7 % | 4,6 % |
| Dinámico (volatilidad × 1,5) | 49,2 % | 1,3 % | 49,5 % |

**5. Validación cruzada:** `KFold` con 3, 5 y 10 particiones, con purga antes y embargo después de cada bloque de test.

<table>
<tr>
<td width="50%"><img src="docs/img/espectro_marchenko_pastur.png" alt="Espectro de autovalores antes y después de la limpieza"><br><sub><b>Marchenko–Pastur.</b> Autovalores de la correlación original y limpia; solo el factor de mercado queda por encima del límite.</sub></td>
<td width="50%"><img src="docs/img/etiquetas_triple_barrera.png" alt="Distribución de etiquetas por esquema de umbral"><br><sub><b>Triple barrera.</b> Distribución de etiquetas con umbral fijo del 1 %, del 2 % y dinámico.</sub></td>
</tr>
</table>

**Claves**

- Las dollar bars reducen la curtosis de los retornos de 48,5 (1 minuto) a 5,2 y casi eliminan la asimetría.
- d = 0,4 es el menor grado que pasa el test ADF al 5 % y conserva el 99 % de la correlación; con d = 1 la memoria
  desaparece (0,001).
- Las 10 criptomonedas se mueven juntas: un único factor de mercado explica la señal y el resto es ruido.
- El umbral del 1 % da el reparto de clases más equilibrado; el del 2 % deja el 90,7 % de eventos sin señal.

## Cómo funciona

```mermaid
flowchart LR
    A["0 · Datos<br/>BTC/USDT 1 min<br/>Kaggle, 3 años"] --> B["1 · Barras<br/>tick, volume, dollar<br/>→ dollar bars"]
    B --> C["2 · FFD<br/>d de 0 a 1, ADF<br/>→ d = 0,4"]
    P["Parquet<br/>10 criptos, 5 min"] --> D["3 · Covarianza<br/>Marchenko–Pastur,<br/>constant residual"]
    B --> E["4 · Triple barrera<br/>1 %, 2 %, dinámico<br/>→ 1 %"]
    E --> F["5 · CV temporal<br/>KFold + purga<br/>+ embargo"]
```

1. **Datos:** descarga con `kagglehub`, índice `datetime`, columnas OHLCV normalizadas, filtro de 3 años y control
   de nulos y duplicados (no hay).
2. **Barras alternativas:** funciones propias con bucle explícito para tick, volume y dollar bars; se comparan número
   de barras, series de cierre, distribución de retornos, ACF y PACF. Se elige `df_bars = df_dollar`.
3. **Diferenciación fraccional:** pesos FFD con umbral 10⁻⁴; para cada d se calcula el test ADF y la correlación con
   el precio. Se toma el menor d estacionario.
4. **Covarianza:** retornos logarítmicos de `data/datos_crypto_limpios.parquet`, autovalores de la correlación, umbral
   de Marchenko–Pastur y sustitución de los autovalores de ruido por su media (*constant residual*). La covarianza
   limpia se reconstruye con las volatilidades originales.
5. **Triple barrera:** barreras de beneficio y pérdida a ±umbral y barrera temporal de 20 barras; la etiqueta es la
   primera barrera tocada.
6. **Validación cruzada:** particiones `KFold` sobre el orden temporal con purga y embargo explícitos; se visualizan
   configuraciones de 3, 5 y 10 particiones y otra con proporciones fijas de purga y embargo.

## Reproducir

```bash
pip install kagglehub numpy pandas scipy statsmodels scikit-learn matplotlib seaborn pyarrow jupyterlab
jupyter lab PREPROCESADO_DATOS_FINANCIEROS_.ipynb
```

- El notebook descarga el CSV de BTC/USDT de Kaggle con `kagglehub` (puede requerir credenciales de Kaggle).
- La fase de covarianza lee `data/datos_crypto_limpios.parquet`, incluido en el repositorio; se ejecuta desde la raíz.
- `data/VISUALIZACION_DATOS_CRYPTO_LIMPIOS.ipynb` explora ese parquet (precios, retornos, correlaciones, drawdowns).

## Estructura

```
financial-data-preprocessing/
├── PREPROCESADO_DATOS_FINANCIEROS_.ipynb      # notebook entregado, con todas las salidas
├── data/
│   ├── datos_crypto_limpios.parquet           # precios de 10 criptos a 5 minutos (2020–2026)
│   └── VISUALIZACION_DATOS_CRYPTO_LIMPIOS.ipynb
├── docs/
│   ├── img/                                   # figuras del README (extraídas del notebook)
│   ├── ENUNCIADO_TAREA.pdf                    # enunciado del taller
│   ├── DEFENSA_ORAL.md                        # guion de la defensa oral
│   ├── GUIA_VIDEO_PREPROCESADO.md             # guion del vídeo (≤ 5 minutos)
│   └── BACKUPVERSION_2.ipynb                  # versión anterior del notebook
└── LICENSE
```

## Créditos y licencia

Mateo Santos García y Óscar Romero Quincoces. Enunciado del máster MIAX. Bibliografía: López de Prado, M. (2018),
*Advances in Financial Machine Learning*, y López de Prado, M. (2020), *Machine Learning for Asset Managers*.
Licencia MIT.

<details>
<summary>Notas de la entrega</summary>

**Enunciado.** Taller B3-T1, «Preprocesado de datos financieros para ML». Grupos de 2 estudiantes, sesión de
laboratorio de 2,5 horas, entrega antes del taller (19 de marzo, 18:00) a través del aula virtual, en un único
notebook con resultados y comentarios breves en Markdown. Cada técnica cuenta un 20 % y se evalúan la gráfica y la
explicación.

**Objetivo.** Entender distintas técnicas de preprocesado financiero siguiendo las recomendaciones de MLdP en [1] y [2].

**Flujo original del notebook (resumen textual).**

```text
0. Setup, parámetros y carga inicial de datos
   ├─ Definir entorno, rutas, fechas, semilla
   ├─ Cargar CSV desde Kaggle y filtrar ventana de 3 años
   └─ Explorar dataset crudo (integridad, tipos, NaNs)
      ↓
1. Construcción y comparación de barras alternativas
   ├─ Motivar el uso de barras no temporales
   ├─ Definir y construir tick bars, volume bars y dollar bars
   ├─ Comparar propiedades estadísticas y visuales
   └─ Seleccionar dollar bars como representación base
      ↓
2. Diferenciación fraccional de la serie de precios
   ├─ Introducir concepto y motivación de diferenciación fraccional
   ├─ Calcular series para varios valores de d (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
   ├─ Evaluar memoria vs estacionariedad (ACF, varianza, etc.)
   └─ Elegir valor de d y añadir la serie diferenciada al dataframe
      ↓
3. Construcción y limpieza de la matriz de covarianza
   ├─ Cargar precios wide desde `data/datos_crypto_limpios.parquet` (índice 5-min) con 10 cryptos (p=10)
   ├─ Construir X como retornos log por activo: `X = np.log(prices).diff().dropna(how="any")`
   ├─ Estandarizar (StandardScaler) y estimar covarianza empírica en los últimos 3 años por fecha
   ├─ Analizar espectro con Marchenko–Pastur (p=10, usando los parámetros efectivos del bulk; umbral MP `e_max`)
   ├─ Denoising con “Constant Residual” (López de Prado): ruido (λ ≤ e_max) → `noise_replacement = media_ruido` (promedio del bulk ruidoso)
   └─ Comparar covarianza original vs limpia
      ↓
4. Etiquetado de eventos mediante triple barrera
   ├─ Introducir triple barrera (take profit, stop loss, barrera temporal)
   ├─ Aplicar thresholds fijos (±1 %, ±2 %)
   ├─ Aplicar thresholds dinámicos basados en volatilidad rolling
   ├─ Generar y comparar distribuciones de etiquetas
   └─ Seleccionar esquema(s) de etiquetado para modelado
      ↓
5. Validación cruzada temporal y definición de splits
   ├─ Discutir limitaciones de la validación cruzada aleatoria
   ├─ Definir splits 70/30, 80/20, 90/10 respetando el tiempo
   ├─ Visualizar train/test sobre la serie de barras etiquetada
   └─ Dejar definidos los índices de train/test para futuros modelos
```

**Nota sobre las cifras.** `docs/DEFENSA_ORAL.md` recoge algunas cifras de una ejecución anterior (umbral de dollar bars
de 500.000 $ y otra distribución de etiquetas). Las de este README salen de la versión final del notebook
(umbral de 750.000 $).

</details>

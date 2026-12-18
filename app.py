"""App de Streamlit de MetroPT-3.

Estructura: cada página es una función y se registra en PAGINAS. Páginas: datos, modelos
(resultados de 5.5 a 5.7 y coste de los errores) y predicción (llama a la API de BentoML).

La página de datos lee solo ficheros de la carpeta data/, que genera el notebook (no el CSV):
- data/resumen_hora.parquet   (notebook 4.7)  resumen por hora de las señales
- data/features.parquet       (notebook 4.1)  ventanas de 10 minutos con sus 32 características
- data/features_5min.parquet y data/features_15min.parquet (notebook 4.4)
- data/resultados_*.parquet y data/curva_costes.parquet (notebook 5.x): página de modelos
- data/demo_lecturas.parquet, valvula_serie.parquet y valvula_semanal.parquet (notebook 5.9):
  página de predicción

Para arrancarla:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from features import COLUMNAS_CARACT, COLUMNAS_CONTEXTO, COLUMNAS_SELECCION, FALLOS_INTERVALOS, SENALES
from modeling import coste_por_umbral

DATOS = Path(__file__).parent / "data"
COLORES = {"normal": "#9AA0A6", "preaviso": "#C44E52"}
ARCHIVOS = {"resumen": DATOS / "resumen_hora.parquet",
            5: DATOS / "features_5min.parquet",
            10: DATOS / "features.parquet",
            15: DATOS / "features_15min.parquet"}

st.set_page_config(page_title="MetroPT-3", layout="wide")


# ---------------------------------------------------------------------------
# Carga de datos (con caché, para que no se relean en cada clic)
# ---------------------------------------------------------------------------
@st.cache_data
def cargar_resumen():
    return pd.read_parquet(ARCHIVOS["resumen"])


@st.cache_data
def cargar_ventanas(minutos):
    return pd.read_parquet(ARCHIVOS[minutos])


def fallos():
    return pd.DataFrame(FALLOS_INTERVALOS, columns=["fallo", "inicio", "fin"]).astype(
        {"inicio": "datetime64[ns]", "fin": "datetime64[ns]"})


def tramos(horas):
    """Junta las horas seguidas en tramos (inicio, fin). Dibujar un tramo es una sola figura:
    dibujar hora a hora tarda decenas de segundos."""
    h = pd.Series(sorted(horas))
    if h.empty:
        return []
    grupo = (h.diff() != pd.Timedelta(hours=1)).cumsum()
    return [(g.iloc[0], g.iloc[-1] + pd.Timedelta(hours=1)) for _, g in h.groupby(grupo)]


def auc(x, y):
    """Probabilidad de que una ventana de preaviso tenga un valor mayor que una normal
    (0,5 = no las separa; 1 = el preaviso siempre mayor; 0 = siempre menor)."""
    rangos = x.rank()
    n1 = y.sum()
    n0 = len(y) - n1
    return (rangos[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


@st.cache_data
def tabla_auc(minutos):
    """AUC de cada característica en cada bloque con fallo (2, 3 y 4), como en 4.3 del notebook."""
    v = cargar_ventanas(minutos)
    columnas = {}
    for b in [2, 3, 4]:
        s = v[v["bloque"] == b]
        y = (s["etiqueta"] == "preaviso").astype(int)
        columnas[f"bloque {b}"] = {c: auc(s[c], y) for c in COLUMNAS_CARACT}
    t = pd.DataFrame(columnas)
    t["separación media"] = (t - 0.5).abs().mean(axis=1) * 2
    return t.sort_values("separación media", ascending=False)


@st.cache_data
def ajustar_pca():
    """PCA exploratorio con todas las ventanas de 10 minutos (el definitivo se ajusta dentro de
    cada partición de validación, ver 4.5 del notebook)."""
    v = cargar_ventanas(10)
    z = StandardScaler().fit_transform(v[COLUMNAS_CARACT])
    pca = PCA().fit(z)
    return pca.explained_variance_ratio_, pd.DataFrame(pca.components_[:3].T, index=COLUMNAS_CARACT,
                                                       columns=["PC1", "PC2", "PC3"])


# ---------------------------------------------------------------------------
# Página de datos
# ---------------------------------------------------------------------------
def pagina_datos():
    st.title("MetroPT-3: los datos")
    st.caption("Compresor de aire (APU) de un metro, del 1 de febrero al 1 de septiembre de 2020, "
               "con 4 fallos por fugas de aire.")
    faltan = [str(p.name) for p in ARCHIVOS.values() if not p.exists()]
    if faltan:
        st.error("Faltan ficheros en data/: " + ", ".join(faltan) + ". Se generan ejecutando el "
                 "notebook proyecto.ipynb (apartados 4.1, 4.4 y 4.7).")
        return

    pestanas = st.tabs(["Señales", "Ventanas y características", "PCA", "Estadísticos y correlaciones"])
    with pestanas[0]:
        seccion_senales()
    with pestanas[1]:
        seccion_ventanas()
    with pestanas[2]:
        seccion_pca()
    with pestanas[3]:
        seccion_estadisticos()


# ---------------------------------------------------------------------------
# Estadísticos y correlaciones
# ---------------------------------------------------------------------------
def seccion_estadisticos():
    st.markdown("Estadísticos descriptivos y correlaciones de las variables. Elige sobre qué datos y qué "
                "variables mirar.")
    origen = st.radio("Datos", ["Señales (media por hora)", "Características de las ventanas"],
                      horizontal=True)
    if origen.startswith("Señales"):
        datos = cargar_resumen()
        opciones = SENALES + ["pct_carga"]
        por_defecto = SENALES
        etiquetas = None
    else:
        minutos = st.radio("Tamaño de la ventana", [5, 10, 15], index=1, horizontal=True,
                           format_func=lambda m: f"{m} min", key="minutos_estadisticos")
        datos = cargar_ventanas(minutos)
        opciones = COLUMNAS_CARACT + COLUMNAS_CONTEXTO
        por_defecto = ["pct_carga", "TP3_media", "H1_media", "Oil_temperature_media", "Motor_current_media",
                       "DV_pressure_media"]
        etiquetas = st.radio("Ventanas", ["todas", "normal", "preaviso"], horizontal=True,
                             help="Preaviso: las 2 horas anteriores a cada fallo.")
        if etiquetas != "todas":
            datos = datos[datos["etiqueta"] == etiquetas]
    elegidas = st.multiselect("Variables", opciones, default=[c for c in por_defecto if c in opciones])
    if len(elegidas) < 1:
        st.warning("Elige al menos una variable.")
        return
    st.markdown("**Estadísticos descriptivos**")
    tabla = datos[elegidas].describe().T
    tabla["faltan (%)"] = datos[elegidas].isna().mean() * 100
    st.dataframe(tabla.round(3), width="stretch")
    st.caption(f"{len(datos):,} filas.")
    if len(elegidas) < 2:
        st.info("Elige al menos dos variables para ver la correlación.")
        return
    metodo = st.radio("Correlación", ["pearson", "spearman"], horizontal=True,
                      format_func=lambda m: "Pearson (lineal)" if m == "pearson" else "Spearman (por rangos)")
    corr = datos[elegidas].corr(method=metodo)
    fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f", aspect="auto")
    fig.update_layout(height=max(380, 38 * len(elegidas)), margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Cerca de 1 o -1: las dos variables se mueven juntas (o al revés). Cerca de 0: no hay "
               "relación. Variables muy correlacionadas aportan información repetida, que es la razón de "
               "quitar 6 características en 4.6.")


def seccion_senales():
    r = cargar_resumen()
    f = fallos()
    c1, c2, c3 = st.columns(3)
    c1.metric("Lecturas", f"{int(r['lecturas'].sum()):,}".replace(",", "."))
    c2.metric("Horas con datos", f"{len(r):,}".replace(",", "."))
    c3.metric("Fallos", len(f))

    elegidas = st.multiselect("Señales", SENALES, default=["Oil_temperature", "Motor_current"])
    desde, hasta = r["hora"].min().date(), r["hora"].max().date()
    rango = st.date_input("Rango de fechas", (desde, hasta), min_value=desde, max_value=hasta)
    a, b, c = st.columns(3)
    ver_fallos = a.checkbox("Marcar los fallos", value=True)
    ver_congelado = b.checkbox("Marcar las horas con lecturas congeladas", value=False)
    ver_dudoso = c.checkbox("Marcar los episodios dudosos (con 24 h de margen)", value=False)
    if len(rango) != 2 or not elegidas:
        st.info("Elige al menos una señal y un rango de fechas completo.")
        return

    ini, fin = pd.Timestamp(rango[0]), pd.Timestamp(rango[1]) + pd.Timedelta(days=1)
    s = r[(r["hora"] >= ini) & (r["hora"] < fin)]
    fig = make_subplots(rows=len(elegidas), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=elegidas)
    for i, nombre in enumerate(elegidas, start=1):
        fig.add_trace(go.Scatter(x=s["hora"], y=s[nombre], mode="lines", line=dict(width=1),
                                 showlegend=False, connectgaps=False), row=i, col=1)
    if ver_fallos:
        for _, fa in f.iterrows():
            if fa["fin"] >= ini and fa["inicio"] <= fin:
                # un fallo corto sería invisible a esta escala: le damos al menos 6 horas de ancho
                x1 = max(fa["fin"], fa["inicio"] + pd.Timedelta(hours=6))
                fig.add_vrect(x0=fa["inicio"], x1=x1, fillcolor="#C44E52", opacity=0.35, line_width=0,
                              annotation_text=f"F{fa['fallo']}", annotation_position="top left")
    if ver_congelado:
        for a, b in tramos(s.loc[s["pct_congelado"] >= 50, "hora"]):
            fig.add_vrect(x0=a, x1=b, fillcolor="#4C72B0", opacity=0.15, line_width=0)
    if ver_dudoso:
        # horas en las que al menos la mitad de las lecturas son de un episodio dudoso o de su margen
        for a, b in tramos(s.loc[s["pct_dudoso"] >= 50, "hora"]):
            fig.add_vrect(x0=a, x1=b, fillcolor="#DD8452", opacity=0.2, line_width=0)
    fig.update_layout(height=230 * len(elegidas) + 60, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Cada punto es la media de una hora, sin contar las lecturas congeladas. Los huecos "
               "son horas sin datos (el 17,8 % del periodo) o con todas las lecturas congeladas. "
               "Los episodios dudosos son rachas de carga continua sin fallo documentado: quedan "
               "fuera del entrenamiento y de las métricas (apartado 3.1 del notebook).")


def seccion_ventanas():
    st.markdown("Cada **ventana** resume los últimos minutos de lecturas con 32 características "
                "(media, desviación, mínimo, máximo y tendencia de 6 señales, más el % de tiempo en "
                "carga y los inicios de carga). Se crea una por minuto.")
    minutos = st.radio("Tamaño de la ventana", [5, 10, 15], index=1, horizontal=True,
                       format_func=lambda m: f"{m} minutos")
    v = cargar_ventanas(minutos)
    n_pre = int((v["etiqueta"] == "preaviso").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Ventanas", f"{len(v):,}".replace(",", "."))
    c2.metric("De preaviso", n_pre)
    c3.metric("Normales por cada preaviso", f"{(len(v) - n_pre) / n_pre:.0f}")

    caract = st.selectbox("Característica", COLUMNAS_CARACT + COLUMNAS_CONTEXTO,
                          index=COLUMNAS_CARACT.index("pct_carga"))
    bloque = st.radio("Bloque", ["todos", 2, 3, 4], horizontal=True,
                      format_func=lambda b: "todos" if b == "todos" else f"bloque {b} (fallo {b})")
    s = v if bloque == "todos" else v[v["bloque"] == bloque]
    normales = s[s["etiqueta"] == "normal"]
    normales = normales.sample(min(len(normales), 20000), random_state=0)
    muestra = pd.concat([normales, s[s["etiqueta"] == "preaviso"]])
    fig = px.box(muestra, x="etiqueta", y=caract, color="etiqueta", color_discrete_map=COLORES,
                 category_orders={"etiqueta": ["normal", "preaviso"]})
    fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("¿Qué características separan el preaviso de lo normal?")
    t = tabla_auc(minutos)
    solo_sel = st.checkbox("Mostrar solo las 26 de la selección provisional", value=False)
    if solo_sel:
        t = t.loc[[c for c in t.index if c in COLUMNAS_SELECCION]]
    top = t.head(16)[["bloque 2", "bloque 3", "bloque 4"]]
    fig = px.imshow(top, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=0, zmax=1,
                    aspect="auto", labels=dict(color="AUC"))
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("AUC: 0,5 = la característica no separa preaviso de normal; 1 o 0 = separa del todo. "
               "Solo el fallo 4 se distingue antes de empezar; en los fallos 2 y 3 no hay cambio "
               "antes del inicio real (apartado 4.3 del notebook).")


def seccion_pca():
    st.markdown("El **PCA** resume las 32 características en pocos componentes que combinan las "
                "originales. Aquí se ajusta con todas las ventanas de 10 minutos, solo para explorar.")
    varianza, pesos = ajustar_pca()
    acumulada = varianza.cumsum()
    c = st.columns(4)
    for col, objetivo in zip(c, [0.80, 0.90, 0.95, 0.99]):
        col.metric(f"Para el {objetivo:.0%}", f"{int((acumulada >= objetivo).argmax()) + 1} comp.")
    fig = go.Figure()
    fig.add_bar(x=list(range(1, len(varianza) + 1)), y=varianza * 100, name="de cada componente")
    fig.add_scatter(x=list(range(1, len(varianza) + 1)), y=acumulada * 100, name="acumulada",
                    mode="lines+markers")
    fig.update_layout(xaxis_title="Número de componente", yaxis_title="Varianza explicada (%)",
                      height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    comp = st.radio("Componente", ["PC1", "PC2", "PC3"], horizontal=True)
    top = pesos[comp].reindex(pesos[comp].abs().sort_values(ascending=False).index).head(8)
    st.write(f"Las 8 características con más peso en {comp}:")
    st.dataframe(top.round(2).rename("peso"), width="stretch")


# ---------------------------------------------------------------------------
# Página de modelos
# ---------------------------------------------------------------------------
LIMITE_MIN = 60          # los mismos supuestos que 5.7 del notebook
ORDEN_MODELOS = ["regla T = 30", "logística", "bosque", "boosting", "MLP", "Isolation Forest",
                 "bosque + regla", "boosting + regla", "MLP + regla"]


@st.cache_data
def cargar_resultados(nombre):
    return pd.read_parquet(DATOS / f"{nombre}.parquet")


def pagina_modelos():
    st.title("Modelos")
    archivos = ["resultados_deteccion", "resultados_hibrido", "resultados_modelos", "curva_costes"]
    faltan = [a for a in archivos if not (DATOS / f"{a}.parquet").exists()]
    if faltan:
        st.error("Faltan ficheros en data/: " + ", ".join(faltan) + ". Se generan ejecutando el "
                 "notebook proyecto.ipynb (apartados 5.x).")
        return
    pestanas = st.tabs(["Detección del fallo en curso", "Coste de los errores", "Anticipación",
                        "Entrenar y comparar"])
    with pestanas[0]:
        seccion_deteccion()
    with pestanas[1]:
        seccion_costes()
    with pestanas[2]:
        seccion_anticipacion()
    with pestanas[3]:
        seccion_entrenar()


def seccion_deteccion():
    st.markdown("Ningún modelo avisa con horas de antelación (ver la pestaña *Anticipación*), así que "
                "la tarea es **detectar el fallo en cuanto empieza**: cada fallo se evalúa con un modelo "
                "entrenado con los otros tres. La métrica es la **latencia**: minutos desde el inicio "
                "real hasta la primera alarma. Las combinaciones con *regla* saltan si el modelo "
                "o la regla de 30 minutos seguidos en carga lo hacen.")
    r = pd.concat([cargar_resultados("resultados_deteccion"), cargar_resultados("resultados_hibrido")])
    r["experimento"] = pd.Categorical(r["experimento"], ORDEN_MODELOS, ordered=True)
    lat = r.pivot(index="experimento", columns="fallo", values="latencia (min)")
    lat.columns = [f"F{c}" for c in lat.columns]
    lat = lat.dropna(how="all")
    fa = r.groupby("experimento", observed=True).agg(fa=("falsas alarmas", "sum"), sem=("semanas normales", "sum"))
    tabla = lat.copy()
    tabla["detecta"] = (r.groupby("experimento", observed=True)["detecta"].sum().astype(int)
                        .astype(str) + " de 4").reindex(tabla.index)
    tabla["falsas alarmas"] = fa["fa"].reindex(tabla.index).astype(int)
    tabla["falsas alarmas/semana"] = (fa["fa"] / fa["sem"]).reindex(tabla.index).round(2)
    c1, c2 = st.columns([3, 2])
    with c1:
        largo = lat.reset_index().melt("experimento", var_name="fallo", value_name="latencia (min)")
        fig = px.bar(largo.dropna(), x="experimento", y="latencia (min)", color="fallo", barmode="group")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10), xaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with c2:
        mostrar = tabla.copy()
        mostrar[lat.columns] = mostrar[lat.columns].round(1)
        st.dataframe(mostrar, width="stretch")
    st.caption("Latencia vacía = no detecta ese fallo. Las falsas alarmas se cuentan en las semanas "
               "normales de cada partición (10 + 1,7 + 2,1 + 7,4). El umbral de cada modelo sale de "
               "0,5 falsas alarmas por semana en entrenamiento (apartados 5.5 y 5.6 del notebook).")


def seccion_costes():
    st.markdown("¿A partir de qué umbral conviene que el modelo avise? Depende de lo que cueste cada "
                "error. Unidad: **una falsa alarma = 1**. Un fallo no detectado a tiempo (en menos "
                "de 60 minutos) cuesta `C_FN`, y cada minuto de retraso suma el coste por minuto.")
    c = cargar_resultados("curva_costes")
    a, b = st.columns(2)
    cfn = a.slider("Coste de un fallo no detectado (C_FN)", 1, 100, 10)
    cmin = b.slider("Coste por minuto de retraso", 0.0, 0.2, 0.05, step=0.01)
    fig = go.Figure()
    filas = []
    for det, sub in c.groupby("detector"):
        g = coste_por_umbral(sub, cfn, 1, cmin)
        fig.add_scatter(x=g.index, y=g["coste"], mode="lines+markers", name=det)
        mejor = g["coste"].idxmin()
        filas.append({"detector": det, "umbral óptimo": round(mejor, 3),
                      "fallos no detectados": int(g.loc[mejor, "no_detectados"]),
                      "falsas alarmas": int(g.loc[mejor, "falsas_alarmas"]),
                      "retraso total (min)": round(g.loc[mejor, "retraso_total_min"], 1),
                      "coste": round(g.loc[mejor, "coste"], 1)})
    fig.update_layout(xaxis_title="umbral del modelo", yaxis_title="coste total", height=380,
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(filas).set_index("detector"), width="stretch")
    st.caption("Predicciones fuera de muestra (cada fallo con el modelo entrenado sin él). Los "
               "supuestos de 60 minutos y coste por minuto son nuestros (apartado 5.7 del notebook).")


def seccion_anticipacion():
    st.markdown("Antes de reformular el problema se intentó **avisar horas antes** del inicio del fallo, "
                "con varios modelos y conjuntos de variables (apartados 5.1 a 5.4).")
    r = pd.concat([cargar_resultados("resultados_modelos"), cargar_resultados("resultados_modelos_ctx")])
    avisan = r[r["avisa antes"]]
    c = st.columns(3)
    c[0].metric("Filas probadas (modelo x fallo)", len(r))
    c[1].metric("Avisan antes del inicio", len(avisan))
    if len(avisan):
        c[2].metric("Mayor antelación", f"{avisan['antelación (h)'].max() * 60:.0f} min")
        a = avisan.iloc[0]
        st.success(f"Solo avisa antes: **{a['experimento']}** en el fallo {int(a['fallo'])}, "
                   f"{a['antelación (h)'] * 60:.0f} minutos antes del inicio. En los fallos 2 y 3 "
                   "ningún modelo ve señal antes de empezar.")
    tabla = r.pivot_table(index="experimento", columns="fallo", values="AUC", sort=False)
    tabla.columns = [f"AUC F{int(c)}" for c in tabla.columns]
    st.markdown("**AUC por modelo y fallo** (0,5 = no separa lo previo de lo normal):")
    st.dataframe(tabla.round(2), width="stretch")
    with st.expander("Tabla completa"):
        cols = [c for c in ["experimento", "fallo", "AUC", "falsas alarmas/semana", "avisa antes",
                            "antelación (h)"] if c in r.columns]
        st.dataframe(r[cols].round(3), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Entrenar y comparar modelos (interactivo)
# ---------------------------------------------------------------------------
ALGORITMOS_APP = {"Regresión logística": "logistica", "Random Forest": "bosque",
                  "Boosting (HistGradientBoosting)": "hgb", "Red neuronal (MLP)": "mlp",
                  "Isolation Forest (sin etiquetas)": "iforest"}
CONJUNTOS = {"26 características seleccionadas": "todas",
             "Sin aceite ni presión de la válvula DV": "sin_dia",
             "Solo carga del compresor": "carga",
             "Elegir a mano": "manual"}
SOLO_CARGA = ["pct_carga", "inicios_carga", "min_carga_seguida"]


@st.cache_data
def cargar_ventanas_det():
    return pd.read_parquet(DATOS / "ventanas_deteccion.parquet")


def _columnas_conjunto(clave, manual):
    if clave == "todas":
        return list(COLUMNAS_SELECCION)
    if clave == "sin_dia":
        return [c for c in COLUMNAS_SELECCION if not c.startswith(("Oil_temperature", "DV_pressure"))]
    if clave == "carga":
        return SOLO_CARGA
    return list(manual)


def _capas(texto):
    return tuple(int(x) for x in texto.strip("()").split(",") if x.strip())


def _hiperparametros(alg):
    """Controles de los hiperparámetros del algoritmo elegido. Devuelve el dict `params`."""
    if alg == "logistica":
        return {"C": st.select_slider("C (más alto = menos regularización)",
                                      [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)}
    if alg == "bosque":
        return {"n_estimators": st.slider("Número de árboles", 20, 300, 100, 20),
                "max_depth": st.slider("Profundidad máxima", 2, 14, 8)}
    if alg == "hgb":
        return {"max_depth": st.slider("Profundidad máxima", 2, 8, 4),
                "learning_rate": st.select_slider("Tasa de aprendizaje", [0.01, 0.03, 0.05, 0.1, 0.3],
                                                  value=0.05)}
    if alg == "mlp":
        capas = st.selectbox("Capas ocultas", ["(16,)", "(32, 16)", "(64, 32)"], index=1)
        return {"hidden_layer_sizes": _capas(capas),
                "alpha": st.select_slider("Regularización alpha", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], value=1e-3)}
    return {"n_estimators": st.slider("Número de árboles", 50, 300, 100, 50)}


def _entrenar_y_puntuar(alg, columnas, pca, ratio, params, k):
    """Entrena con los otros tres fallos (más 24 h de margen) y puntúa el bloque `k`."""
    from modeling import Especificacion, entrenar, particion, puntuar
    v = cargar_ventanas_det()
    esp = Especificacion("app", algoritmo=alg, columnas=tuple(columnas),
                         pca=0.95 if pca else None, ratio=ratio)
    entrena_m, prueba_m = particion(v, k)
    entrenamiento = v[entrena_m & (v["etiqueta"] != "preaviso")]
    prueba = v[prueba_m].sort_values("timestamp").reset_index(drop=True)
    modelo = entrenar(esp, entrenamiento, 0, positiva="fallo", params=params)
    if modelo is None:
        return esp, None, prueba, None
    return esp, modelo, prueba, puntuar(modelo, prueba, esp)


def _importancias(modelo, columnas, pca):
    if pca:
        return None
    clf = modelo.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        return pd.Series(clf.feature_importances_, index=columnas)
    if hasattr(clf, "coef_"):
        return pd.Series(np.abs(clf.coef_[0]), index=columnas)
    return None


def _umbral_f1(prueba, p, probabilidad):
    """Umbral inicial: el que da mejor F1 por ventana (el usuario lo puede mover después)."""
    from sklearn.metrics import precision_recall_curve
    ok = (prueba["etiqueta"] != "preaviso").to_numpy()
    y = (prueba["etiqueta"] == "fallo").to_numpy()[ok]
    pr, rc, th = precision_recall_curve(y, p[ok])
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    mejor = float(th[int(np.argmax(f1))]) if len(th) else 0.5
    return round(mejor, 2) if probabilidad else mejor


def _metricas(ejec, umbral, con_regla):
    """Métricas de una ejecución con un umbral: por ventana (matriz de confusión) y por evento."""
    from modeling import evaluar_deteccion, inicios_alarma
    prueba, p = ejec["prueba"], ejec["puntuacion"]
    ok = (prueba["etiqueta"] != "preaviso").to_numpy()
    y = (prueba["etiqueta"] == "fallo").to_numpy()[ok]
    pred = p[ok] >= umbral
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    extra = None
    if con_regla:
        extra = inicios_alarma(prueba["timestamp"], (prueba["min_carga_seguida"] >= 30).to_numpy(), 1)
    ev = evaluar_deteccion(prueba, p, umbral, ejec["inicio"], ejec["fin"], 3, 12, extra)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precisión": prec, "recall": rec, "F1": f1, **ev}


def _curvas(ejec):
    """ROC y precisión-recall de la ejecución (se calculan una vez y se guardan)."""
    if "curvas" not in ejec:
        from sklearn.metrics import precision_recall_curve, roc_curve
        prueba, p = ejec["prueba"], ejec["puntuacion"]
        ok = (prueba["etiqueta"] != "preaviso").to_numpy()
        y = (prueba["etiqueta"] == "fallo").to_numpy()[ok]
        fpr, tpr, _ = roc_curve(y, p[ok])
        pr, rc, _ = precision_recall_curve(y, p[ok])
        a, b = max(len(fpr) // 400, 1), max(len(pr) // 400, 1)
        ejec["curvas"] = (fpr[::a], tpr[::a], rc[::b], pr[::b])
    return ejec["curvas"]


def seccion_entrenar():
    import time
    if not (DATOS / "ventanas_deteccion.parquet").exists():
        st.info("Falta `data/ventanas_deteccion.parquet`. Se genera ejecutando la celda «Datos para la "
                "app» del notebook (apartado 5.9).")
        return
    st.markdown("Entrena aquí tu propio detector del **fallo en curso**: eliges el algoritmo, las "
                "características y los hiperparámetros, y se entrena con tres fallos para probarlo en el "
                "cuarto (el mismo método del notebook, con 24 h de margen). Después puedes mover el umbral "
                "sin volver a entrenar y comparar varias pruebas.")
    if "ejecuciones" not in st.session_state:
        st.session_state["ejecuciones"] = []

    c1, c2 = st.columns(2)
    with c1:
        nombre_alg = st.selectbox("Algoritmo", list(ALGORITMOS_APP))
        alg = ALGORITMOS_APP[nombre_alg]
        k = st.selectbox("Fallo que se deja para probar", [1, 2, 3, 4], index=3,
                         format_func=lambda x: f"Fallo {x} (se entrena con los otros tres)")
        conjunto = CONJUNTOS[st.selectbox("Características", list(CONJUNTOS))]
        manual = []
        if conjunto == "manual":
            manual = st.multiselect("Elige las características", list(COLUMNAS_SELECCION) + ["min_carga_seguida"],
                                    default=["pct_carga", "TP3_media", "H1_media"])
        pca = st.checkbox("Reducir con PCA (95 % de la varianza)", value=False)
    with c2:
        st.markdown("**Hiperparámetros**")
        params = _hiperparametros(alg)
        ratio = 50
        if alg != "iforest":
            ratio = st.slider("Ventanas normales por cada ventana de fallo (submuestreo)", 5, 100, 50, 5)

    columnas = _columnas_conjunto(conjunto, manual)
    if not columnas:
        st.warning("Elige al menos una característica.")
    elif st.button("Entrenar y evaluar", type="primary"):
        t0 = time.time()
        with st.spinner("Entrenando..."):
            esp, modelo, prueba, p = _entrenar_y_puntuar(alg, columnas, pca, ratio, params, k)
        if modelo is None:
            st.error("No hay ventanas para entrenar con esta partición.")
        else:
            f = fallos().set_index("fallo")
            probabilidad = alg != "iforest"
            umbral = _umbral_f1(prueba, p, probabilidad)
            ejecs = st.session_state["ejecuciones"]
            ejecs.append({"id": len(ejecs) + 1, "modelo": nombre_alg, "alg": alg, "fallo": k,
                          "n_car": len(columnas), "pca": pca, "params": params, "ratio": ratio,
                          "prueba": prueba, "puntuacion": p, "inicio": f.loc[k, "inicio"],
                          "fin": f.loc[k, "fin"], "segundos": time.time() - t0,
                          "imp": _importancias(modelo, columnas, pca), "probabilidad": probabilidad,
                          "umbral": umbral})
            st.session_state["ver"] = ejecs[-1]["id"]

    ejecs = st.session_state["ejecuciones"]
    if not ejecs:
        return
    st.divider()
    ids = [x["id"] for x in ejecs]
    ver = st.selectbox("Prueba que se muestra", ids[::-1], key="ver",
                       format_func=lambda i: f"#{i} · {ejecs[i-1]['modelo']} · fallo {ejecs[i-1]['fallo']}")
    e = ejecs[ver - 1]
    st.caption(f"Entrenada en {e['segundos']:.0f} s · {e['n_car']} características"
               f"{' + PCA' if e['pca'] else ''} · {e['params']}")

    p = e["puntuacion"]
    if e["probabilidad"]:
        lo, hi, paso = 0.0, 1.0, 0.01
        ayuda = "Probabilidad mínima para que una ventana cuente como fallo. El detector final usa 0,99."
    else:
        lo, hi = float(np.min(p)), float(np.max(p))
        paso = (hi - lo) / 200
        ayuda = "Puntuación de anomalía: cuanto más alta, más rara es la ventana."
    u = st.slider("Umbral", lo, hi, float(min(max(e["umbral"], lo), hi)), paso, help=ayuda,
                  key=f"umbral_{ver}")
    e["umbral"] = u
    con_regla = st.checkbox("Añadir la regla de 30 min seguidos en carga (detector combinado)",
                            key=f"regla_{ver}")
    m = _metricas(e, u, con_regla)

    a, b, c, d = st.columns(4)
    a.metric("Precisión", f"{m['precisión']:.2f}")
    b.metric("Recall", f"{m['recall']:.2f}")
    c.metric("F1", f"{m['F1']:.2f}")
    d.metric("AUC", f"{m['AUC']:.3f}")
    st.caption("Precisión, recall y F1 son por ventana de 10 min (fallo frente a normal; las ventanas de "
               "preaviso no cuentan). Las alarmas reales exigen 3 ventanas seguidas por encima del umbral.")
    a, b, c = st.columns(3)
    lat = m["latencia (min)"]
    a.metric("Latencia (min)", "no detecta" if np.isnan(lat) else f"{lat:.1f}")
    b.metric("Falsas alarmas / semana", f"{m['falsas alarmas/semana']:.2f}")
    c.metric("Falsas alarmas (total)", f"{m['falsas alarmas']}")

    izq, der = st.columns(2)
    with izq:
        conf = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                            index=["Real: normal", "Real: fallo"], columns=["Pred.: normal", "Pred.: fallo"])
        fig = px.imshow(conf, text_auto=",", color_continuous_scale="Blues", aspect="auto",
                        title="Matriz de confusión (ventanas)")
        fig.update_layout(coloraxis_showscale=False, height=330, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with der:
        fig = go.Figure()
        for x in ejecs:
            fpr, tpr, _, _ = _curvas(x)
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"#{x['id']} {x['modelo']} (F{x['fallo']})",
                            line=dict(width=3 if x["id"] == ver else 1.2))
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="gray"),
                        showlegend=False)
        fig.update_layout(title="Curva ROC (todas las pruebas)", xaxis_title="Falsos positivos (tasa)",
                          yaxis_title="Recall", height=330, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    izq, der = st.columns(2)
    with izq:
        _, _, rc, pr = _curvas(e)
        fig = go.Figure(go.Scatter(x=rc, y=pr, mode="lines"))
        fig.update_layout(title=f"Precisión-recall de la prueba #{ver}", xaxis_title="Recall",
                          yaxis_title="Precisión", height=330, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with der:
        if e["imp"] is not None:
            top = e["imp"].sort_values().tail(10)
            fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h"))
            fig.update_layout(title="Características más usadas (10 primeras)", height=330,
                              margin=dict(t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("Este modelo no da importancia de características (con PCA, boosting, red "
                       "neuronal o Isolation Forest).")

    st.markdown("**Comparación de pruebas** (cada una con su umbral actual):")
    filas = []
    for x in ejecs:
        mx = _metricas(x, x["umbral"], st.session_state.get(f"regla_{x['id']}", False))
        filas.append({"#": x["id"], "modelo": x["modelo"], "fallo probado": x["fallo"],
                      "características": str(x["n_car"]) + (" + PCA" if x["pca"] else ""),
                      "umbral": round(x["umbral"], 3), "AUC": mx["AUC"], "AP": mx["AP"],
                      "precisión": mx["precisión"], "recall": mx["recall"], "F1": mx["F1"],
                      "latencia (min)": mx["latencia (min)"],
                      "falsas alarmas/semana": mx["falsas alarmas/semana"], "segundos": x["segundos"]})
    st.dataframe(pd.DataFrame(filas).round(3), width="stretch", hide_index=True)
    if st.button("Borrar las pruebas"):
        st.session_state["ejecuciones"] = []
        st.session_state.pop("ver", None)
        st.rerun()


# ---------------------------------------------------------------------------
# Página de predicción (llama a la API de BentoML)
# ---------------------------------------------------------------------------
MINUTOS_INICIALES = {1: 120, 2: 45, 3: 45, 4: 45}   # F1 no tiene lecturas válidas justo después de empezar
ESCENARIOS = {"Fallo 1": 1, "Fallo 2": 2, "Fallo 3": 3, "Fallo 4": 4, "Hora normal (junio)": 0}
NORMAL_FIN = pd.Timestamp("2020-06-22 00:00")


@st.cache_data
def cargar_demo():
    return pd.read_parquet(DATOS / "demo_lecturas.parquet")


def llamar_api(url, endpoint, lecturas):
    """POST a la API. Devuelve (respuesta, error)."""
    d = lecturas.copy()
    d["timestamp"] = d["timestamp"].astype(str)
    try:
        r = requests.post(f"{url.rstrip('/')}/{endpoint}", json={"lecturas": d.to_dict("records")}, timeout=180)
    except requests.exceptions.ConnectionError:
        return None, ("No se puede conectar con la API. Arráncala en otra terminal con: "
                      "`bentoml serve service:APU`")
    if r.status_code != 200:
        return None, f"La API responde {r.status_code}: {r.text}"
    return r.json(), None


def pagina_prediccion():
    st.title("Predicción")
    faltan = [a for a in ["demo_lecturas", "valvula_serie", "valvula_semanal"]
              if not (DATOS / f"{a}.parquet").exists()]
    if faltan:
        st.error("Faltan ficheros en data/: " + ", ".join(faltan) + ". Se generan ejecutando el "
                 "notebook proyecto.ipynb (apartado 5.9).")
        return
    url = st.sidebar.text_input("URL de la API", "http://localhost:3000")
    st.caption("Las lecturas salen de data/demo_lecturas.parquet (alrededor de cada fallo y 10 días "
               "normales) y se envían a la API, que devuelve la decisión.")
    pestanas = st.tabs(["Detector de averías", "Válvula DV", "Subir tus lecturas"])
    with pestanas[0]:
        seccion_detector(url)
    with pestanas[1]:
        seccion_valvula(url)
    with pestanas[2]:
        seccion_subida(url)


def seccion_detector(url):
    demo = cargar_demo()
    f = fallos().set_index("fallo")
    escenario = st.selectbox("Escenario", list(ESCENARIOS))
    k = ESCENARIOS[escenario]
    if k:
        minutos = st.slider("Minutos desde el inicio real del fallo", -120, 180, MINUTOS_INICIALES[k], step=5,
                            key=f"minutos_{k}")
        instante = f.loc[k, "inicio"] + pd.Timedelta(minutes=minutos)
        st.write(f"Instante evaluado: **{instante}** (el fallo empieza a las {f.loc[k, 'inicio']}).")
    else:
        dia = st.slider("Día", pd.Timestamp("2020-06-13").date(), pd.Timestamp("2020-06-21").date(),
                        pd.Timestamp("2020-06-20").date())
        hora = st.slider("Hora", 0, 23, 12)
        instante = pd.Timestamp(dia) + pd.Timedelta(hours=hora)
        st.write(f"Instante evaluado: **{instante}**.")
    lecturas = demo[(demo["timestamp"] > instante - pd.Timedelta(minutes=60)) & (demo["timestamp"] <= instante)]
    cubierto = (lecturas["timestamp"].max() - lecturas["timestamp"].min()) / pd.Timedelta("1min") if len(lecturas) else 0
    if cubierto < 59:
        st.warning(f"En ese instante solo hay {cubierto:.0f} minutos de lecturas válidas en la última hora "
                   "(hay huecos o lecturas congeladas, que se descartan). La API necesita 60: prueba con "
                   "otro instante.")
        resp, error = None, None
    else:
        resp, error = llamar_api(url, "detectar", lecturas)
    if resp is None and error is None:
        pass
    elif error:
        st.error(error)
    else:
        if resp["alarma"]:
            st.error("ALARMA: avería detectada")
        else:
            st.success("Sin alarma")
        c = st.columns(4)
        c[0].metric("Probabilidad del modelo", f"{resp['probabilidad']:.4f}", help=f"Umbral {resp['umbral']}")
        c[1].metric("Ventanas seguidas sobre el umbral", resp["ventanas_seguidas_sobre_umbral"],
                    help="Hacen falta 3")
        c[2].metric("Minutos seguidos en carga", f"{resp['minutos_en_carga']:.0f}", help="La regla salta a los 30")
        c[3].metric("Alarma del modelo / de la regla",
                    f"{'sí' if resp['alarma_modelo'] else 'no'} / {'sí' if resp['alarma_regla'] else 'no'}")
        with st.expander("Respuesta de la API"):
            st.json(resp)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=["Corriente del motor", "Compresor (COMP: 0 = en carga)"])
    fig.add_scatter(x=lecturas["timestamp"], y=lecturas["Motor_current"], mode="lines", showlegend=False, row=1, col=1)
    fig.add_scatter(x=lecturas["timestamp"], y=lecturas["COMP"], mode="lines", line_shape="hv",
                    showlegend=False, row=2, col=1)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Última hora de lecturas que recibe la API. Un fallo de aire se nota en que el compresor "
               "no deja de cargar.")


def seccion_valvula(url):
    st.markdown("Aviso de mantenimiento a escala de **semanas**: mientras el compresor carga, la presión "
                "de la válvula DV debe ser 0. El indicador se enciende con 3 ciclos de carga con la DV "
                "abierta en 7 días, o con algún mini-episodio con la DV abierta (apartado 5.8).")
    demo = cargar_demo()
    f = fallos().set_index("fallo")
    escenario = st.selectbox("Escenario", list(ESCENARIOS), key="escenario_valvula")
    k = ESCENARIOS[escenario]
    instante = f.loc[k, "inicio"] if k else NORMAL_FIN
    st.write(f"Instante evaluado: **{instante}**. La API recibe los 7 días anteriores.")
    lecturas = demo[(demo["timestamp"] > instante - pd.Timedelta(days=7)) & (demo["timestamp"] <= instante)]
    resp, error = llamar_api(url, "valvula", lecturas[["timestamp", "COMP", "DV_pressure"]])
    if error:
        st.error(error)
    else:
        if resp["encendido"]:
            st.error("Indicador ENCENDIDO: revisar la válvula DV")
        else:
            st.success("Indicador apagado")
        c = st.columns(3)
        c[0].metric("Ciclos con la DV abierta (7 días)", resp["ciclos_con_dv"])
        c[1].metric("Mini-episodios con la DV abierta", resp["mini_episodios_con_dv"])
        c[2].metric("Días de lecturas recibidas", resp["dias_cubiertos"])
    serie = cargar_resultados("valvula_serie")
    semanal = cargar_resultados("valvula_semanal")
    fig = go.Figure()
    fig.add_bar(x=semanal["semana"], y=semanal["pct"], marker_color="#C44E52", name="% ciclos con DV abierta")
    for a, b in tramos(serie.loc[serie["encendido"], "hora"]):
        fig.add_vrect(x0=a, x1=b, fillcolor="#DD8452", opacity=0.2, line_width=0)
    for _, fa in fallos().iterrows():
        fig.add_vline(x=fa["inicio"], line_dash="dash", line_color="black",
                      annotation_text=f"F{fa['fallo']}")
    fig.update_layout(height=340, yaxis_title="% de ciclos con la DV abierta", showlegend=False,
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Barras: porcentaje semanal de ciclos normales con la DV abierta. Zona naranja: el "
               "indicador está encendido. Líneas: inicio de cada fallo. Los fallos 1 a 3 y los episodios "
               "sin documentar son una misma avería de la válvula; el fallo 4 no se anticipa por aquí.")


COLUMNAS_API = ["timestamp", "TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current", "COMP"]


@st.cache_data
def csv_ejemplo():
    """Unos 70 minutos del fallo 3 (a los 45 min de empezar), para probar la subida."""
    demo = cargar_demo()
    inicio = fallos().set_index("fallo").loc[3, "inicio"] + pd.Timedelta(minutes=45)
    t = demo[(demo["timestamp"] > inicio - pd.Timedelta(minutes=70)) & (demo["timestamp"] <= inicio)]
    return t.to_csv(index=False).encode()


def seccion_subida(url):
    st.markdown("Sube un CSV con **tus propias lecturas** y envíalas a la API. Columnas necesarias: "
                + ", ".join(f"`{c}`" for c in COLUMNAS_API) + ". Se evalúa en la **última lectura** del "
                "fichero (el CSV original del dataset también vale).")
    st.download_button("Descargar un CSV de ejemplo", csv_ejemplo(), "ejemplo_lecturas.csv", "text/csv")
    archivo = st.file_uploader("Fichero CSV", type="csv")
    modo = st.radio("Qué quieres comprobar", ["Detector de averías (última hora)",
                                              "Indicador de la válvula DV (últimos 7 días)"], horizontal=True)
    if archivo is None:
        return
    try:
        d = pd.read_csv(archivo)
    except Exception as e:  # fichero que no es un CSV legible
        st.error(f"No se puede leer el fichero: {e}")
        return
    faltan = [c for c in COLUMNAS_API if c not in d.columns]
    if modo.startswith("Indicador"):
        faltan = [c for c in faltan if c in ("timestamp", "COMP", "DV_pressure")]
    if faltan:
        st.error("Faltan columnas: " + ", ".join(faltan))
        return
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.dropna(subset=[c for c in COLUMNAS_API if c in d.columns]).sort_values("timestamp")
    if d.empty:
        st.error("No quedan lecturas válidas (revisa el formato de `timestamp` y los valores vacíos).")
        return
    d["COMP"] = d["COMP"].round().astype(int)
    fin = d["timestamp"].max()
    st.write(f"{len(d):,} lecturas, del {d['timestamp'].min()} al {fin}. Se evalúa en **{fin}**.")
    if modo.startswith("Detector"):
        lecturas = d[d["timestamp"] > fin - pd.Timedelta(minutes=60)][COLUMNAS_API]
        cubierto = (lecturas["timestamp"].max() - lecturas["timestamp"].min()) / pd.Timedelta("1min")
        if cubierto < 59:
            st.warning(f"En la última hora solo hay {cubierto:.0f} minutos de lecturas. La API necesita 60.")
            return
        resp, error = llamar_api(url, "detectar", lecturas)
        if error:
            st.error(error)
            return
        if resp["alarma"]:
            st.error("ALARMA: avería detectada")
        else:
            st.success("Sin alarma")
        c = st.columns(4)
        c[0].metric("Probabilidad del modelo", f"{resp['probabilidad']:.4f}", help=f"Umbral {resp['umbral']}")
        c[1].metric("Ventanas seguidas sobre el umbral", resp["ventanas_seguidas_sobre_umbral"])
        c[2].metric("Minutos seguidos en carga", f"{resp['minutos_en_carga']:.0f}")
        c[3].metric("Alarma del modelo / de la regla",
                    f"{'sí' if resp['alarma_modelo'] else 'no'} / {'sí' if resp['alarma_regla'] else 'no'}")
    else:
        lecturas = d[d["timestamp"] > fin - pd.Timedelta(days=7)][["timestamp", "COMP", "DV_pressure"]]
        resp, error = llamar_api(url, "valvula", lecturas)
        if error:
            st.error(error)
            return
        if resp["encendido"]:
            st.error("Indicador ENCENDIDO: revisar la válvula DV")
        else:
            st.success("Indicador apagado")
        c = st.columns(3)
        c[0].metric("Ciclos con la DV abierta (7 días)", resp["ciclos_con_dv"])
        c[1].metric("Mini-episodios con la DV abierta", resp["mini_episodios_con_dv"])
        c[2].metric("Días de lecturas recibidas", resp["dias_cubiertos"])
    with st.expander("Respuesta de la API"):
        st.json(resp)


# ---------------------------------------------------------------------------
# Navegación
# ---------------------------------------------------------------------------
PAGINAS = {
    "Datos": pagina_datos,
    "Modelos": pagina_modelos,
    "Predicción": pagina_prediccion,
}

elegida = st.sidebar.radio("Página", list(PAGINAS))
PAGINAS[elegida]()

"""App de Streamlit de MetroPT-3.

Estructura: cada página es una función y se registra en PAGINAS. Esta versión tiene la página
de datos (rol A); las páginas del modelo y de la predicción las añadirán los roles B y C.

La página de datos lee solo ficheros de la carpeta data/, que genera el notebook (no el CSV):
- data/resumen_hora.parquet   (notebook 4.7)  resumen por hora de las señales
- data/features.parquet       (notebook 4.1)  ventanas de 10 minutos con sus 32 características
- data/features_5min.parquet y data/features_15min.parquet (notebook 4.4)

Para arrancarla:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from features import COLUMNAS_CARACT, COLUMNAS_CONTEXTO, COLUMNAS_SELECCION, FALLOS_INTERVALOS, SENALES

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

    pestanas = st.tabs(["Señales", "Ventanas y características", "PCA"])
    with pestanas[0]:
        seccion_senales()
    with pestanas[1]:
        seccion_ventanas()
    with pestanas[2]:
        seccion_pca()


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
# Navegación
# ---------------------------------------------------------------------------
def pagina_pendiente(nombre):
    def _pagina():
        st.title(nombre)
        st.info("Pendiente: la añade otro rol del equipo.")
    return _pagina


PAGINAS = {
    "Datos": pagina_datos,
    "Modelos": pagina_pendiente("Modelos"),
    "Predicción": pagina_pendiente("Predicción"),
}

elegida = st.sidebar.radio("Página", list(PAGINAS))
PAGINAS[elegida]()

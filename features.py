"""Ventanas y características de MetroPT-3.

Este módulo lo usan el notebook, la app de Streamlit y la API de BentoML, para que las
características se calculen siempre de la misma forma.

- construir_ventanas(): calcula las características de todas las ventanas de un DataFrame
  (rápido; se usa para crear la tabla de entrenamiento).
- caracteristicas_ventana(): calcula las de una sola ventana de lecturas (es lo que recibirá la API).
"""
import numpy as np
import pandas as pd

# Señales analógicas que usamos. Reservoirs se descarta: es casi idéntica a TP3 (apartado 2.4).
SENALES = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current"]
ESTADISTICOS = ["media", "std", "min", "max", "tendencia"]
COLUMNAS_CARACT = ([f"{s}_{e}" for s in SENALES for e in ESTADISTICOS]
                   + ["pct_carga", "inicios_carga"])

# Selección provisional del apartado 4.6: se quitan las 6 características redundantes
# (correlación >= 0,90 con otra de mayor importancia). Las 32 siguen en data/features.parquet.
QUITADAS = ["TP2_media", "H1_media", "H1_max", "DV_pressure_max",
            "Oil_temperature_media", "Oil_temperature_tendencia"]
COLUMNAS_SELECCION = [c for c in COLUMNAS_CARACT if c not in QUITADAS]

LECTURAS_POR_MINUTO = 6          # una lectura cada 10 s
MINIMO_LECTURAS = 0.9            # una ventana necesita al menos el 90 % de las lecturas esperadas


def _pendiente(t, x):
    """Pendiente de la recta que mejor ajusta x frente a t (unidades de x por minuto)."""
    t_c = t - t.mean()
    return float((t_c * (x - x.mean())).sum() / (t_c ** 2).sum())


def caracteristicas_ventana(v):
    """Características de UNA ventana. `v` es un DataFrame con timestamp, COMP y las SENALES."""
    t = (v["timestamp"] - v["timestamp"].iloc[0]).dt.total_seconds().to_numpy() / 60
    car = {}
    for s in SENALES:
        x = v[s].to_numpy(dtype=float)
        car[f"{s}_media"] = float(x.mean())
        car[f"{s}_std"] = float(x.std(ddof=1))
        car[f"{s}_min"] = float(x.min())
        car[f"{s}_max"] = float(x.max())
        car[f"{s}_tendencia"] = _pendiente(t, x)
    carga = 1 - v["COMP"].to_numpy()
    car["pct_carga"] = float(carga.mean() * 100)
    car["inicios_carga"] = int(((carga[1:] == 1) & (carga[:-1] == 0)).sum())
    return car


def construir_ventanas(df, minutos, paso_min=1):
    """Una fila por ventana de `minutos` minutos que avanza `paso_min` minutos.

    `df` debe tener: timestamp, segmento, congelado, etiqueta, COMP y las SENALES
    (y, si existe, la columna bloque). Cada ventana se calcula dentro de un segmento.
    Se descartan las ventanas incompletas y las que contienen lecturas congeladas o de fallo.
    La etiqueta de la ventana es la de su última lectura.
    """
    extras = [c for c in ["bloque"] if c in df.columns]
    d = df[["timestamp", "segmento", "congelado", "etiqueta", "COMP"] + SENALES + extras].copy()
    d = d.reset_index(drop=True)

    # Columnas auxiliares
    d["en_carga"] = (1 - d["COMP"]).astype(float)
    mismo_seg = d["segmento"] == d["segmento"].shift()
    d["inicio_carga"] = ((d["en_carga"] == 1) & (d["en_carga"].shift() == 0) & mismo_seg).astype(float)
    d["malo"] = (d["congelado"] | (d["etiqueta"] == "fallo")).astype(float)
    d["uno"] = 1.0
    # Tiempo en minutos desde el inicio del segmento (para la pendiente)
    d["t"] = (d["timestamp"] - d.groupby("segmento")["timestamp"].transform("min")).dt.total_seconds() / 60
    d["t2"] = d["t"] ** 2
    for s in SENALES:
        d[f"{s}_xt"] = d[s] * d["t"]

    columnas = (SENALES + ["en_carga", "inicio_carga", "malo", "uno", "t", "t2"]
                + [f"{s}_xt" for s in SENALES])
    rodante = d.set_index("timestamp").groupby("segmento")[columnas].rolling(f"{minutos}min")

    media = rodante.mean().reset_index(drop=True)
    desv = rodante[SENALES].std().reset_index(drop=True)
    minimo = rodante[SENALES].min().reset_index(drop=True)
    maximo = rodante[SENALES].max().reset_index(drop=True)
    suma = rodante[["inicio_carga", "uno"]].sum().reset_index(drop=True)
    malo = rodante[["malo"]].max().reset_index(drop=True)

    # Una ventana cada `paso_min` minutos, y solo si está completa y limpia
    paso = LECTURAS_POR_MINUTO * paso_min
    esperadas = minutos * LECTURAS_POR_MINUTO
    valida = ((d.index % paso == 0)
              & (suma["uno"] >= MINIMO_LECTURAS * esperadas)
              & (malo["malo"] == 0)
              & d["etiqueta"].isin(["normal", "preaviso"]))

    salida = d.loc[valida, ["timestamp", "segmento"] + extras + ["etiqueta"]].copy()
    salida["ventana_min"] = minutos
    for s in SENALES:
        varianza_t = media["t2"] - media["t"] ** 2
        salida[f"{s}_media"] = media.loc[valida, s]
        salida[f"{s}_std"] = desv.loc[valida, s]
        salida[f"{s}_min"] = minimo.loc[valida, s]
        salida[f"{s}_max"] = maximo.loc[valida, s]
        covarianza = media[f"{s}_xt"] - media[s] * media["t"]
        salida[f"{s}_tendencia"] = (covarianza / varianza_t)[valida]
    salida["pct_carga"] = media.loc[valida, "en_carga"] * 100
    # Inicios de carga dentro de la ventana: no contamos el de su primera lectura, porque depende
    # de la lectura anterior, que queda fuera de la ventana (así coincide con caracteristicas_ventana)
    n_lecturas = suma["uno"].to_numpy().astype(int)
    primera = np.arange(len(d)) - n_lecturas + 1
    inicio_primera = d["inicio_carga"].to_numpy()[np.clip(primera, 0, None)]
    inicios = suma["inicio_carga"].to_numpy() - inicio_primera
    salida["inicios_carga"] = inicios[valida.to_numpy()].round().astype(int)
    return salida.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Datos para la app de Streamlit (parte de datos)
# ---------------------------------------------------------------------------
# Intervalos de los 4 fallos de aire (los publica el dataset): inicio y fin
FALLOS_INTERVALOS = [
    (1, "2020-04-18 00:00", "2020-04-18 23:59"),
    (2, "2020-05-29 23:30", "2020-05-30 06:00"),
    (3, "2020-06-05 10:00", "2020-06-07 14:30"),
    (4, "2020-07-15 14:30", "2020-07-15 19:00"),
]


def resumen_por_hora(df):
    """Resumen de las lecturas por hora, para que la app no necesite el CSV (que pesa mucho).

    `df` debe tener timestamp, COMP, congelado, etiqueta y las SENALES. Devuelve una fila por
    hora con la media de cada señal, el % de tiempo en carga, el % de lecturas congeladas y el
    % de lecturas dentro de un fallo. Las medias de las señales ignoran las lecturas congeladas."""
    d = df[["timestamp", "COMP", "congelado", "etiqueta"] + SENALES].copy()
    d["hora"] = d["timestamp"].dt.floor("h")
    d["en_carga"] = (1 - d["COMP"]).astype(float) * 100
    d["congelado"] = d["congelado"].astype(float) * 100
    d["fallo"] = (d["etiqueta"] == "fallo").astype(float) * 100
    # las lecturas congeladas repiten el último valor: no entran en las medias de las señales
    d.loc[d["congelado"] > 0, SENALES] = np.nan
    salida = d.groupby("hora").agg({**{s: "mean" for s in SENALES},
                                    "en_carga": "mean", "congelado": "mean", "fallo": "mean",
                                    "timestamp": "size"})
    return salida.rename(columns={"en_carga": "pct_carga", "congelado": "pct_congelado",
                                  "fallo": "pct_fallo", "timestamp": "lecturas"}).reset_index()

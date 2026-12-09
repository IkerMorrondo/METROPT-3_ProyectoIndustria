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
QUITADAS = ["TP2_media", "TP2_std", "H1_std", "H1_max",
            "Oil_temperature_media", "Oil_temperature_tendencia"]

# Característica de contexto (apartado 4.8): minutos que lleva el compresor en carga continua al
# final de la ventana, con tope. Mira más atrás que la ventana, así que la API necesitaría
# MIN_HISTORIA_MIN minutos de lecturas anteriores. Va aparte de las 32 de COLUMNAS_CARACT (que son
# las del análisis de 4.3 a 4.6) y no está en la selección: no ayuda a anticipar los fallos (4.8).
MAX_CARGA_SEGUIDA_MIN = 60
MIN_HISTORIA_MIN = MAX_CARGA_SEGUIDA_MIN   # minutos de lecturas anteriores que necesita la API
COLUMNAS_CONTEXTO = ["min_carga_seguida", "ctx_carga"]

# Característica de contexto del apartado 4.9: cuánto más tiempo ha estado el compresor en carga en la
# última hora que en las CTX_REF_H horas anteriores (en puntos porcentuales de tiempo en carga). Se
# calcula solo si hay lecturas suficientes en los dos tramos (al menos la mitad de lo esperado) y
# sin contar las lecturas congeladas, de fallo ni dudosas. La API necesitaría MIN_HISTORIA_CTX_MIN
# minutos de lecturas anteriores a la ventana (unas 13 horas).
CTX_RECIENTE_MIN = 60
CTX_REF_H = 12
CTX_MIN_FRACCION = 0.5
MIN_HISTORIA_CTX_MIN = CTX_RECIENTE_MIN + CTX_REF_H * 60
COLUMNAS_SELECCION = [c for c in COLUMNAS_CARACT if c not in QUITADAS]

LECTURAS_POR_MINUTO = 6          # una lectura cada 10 s
MINIMO_LECTURAS = 0.9            # una ventana necesita al menos el 90 % de las lecturas esperadas


def _pendiente(t, x):
    """Pendiente de la recta que mejor ajusta x frente a t (unidades de x por minuto)."""
    t_c = t - t.mean()
    return float((t_c * (x - x.mean())).sum() / (t_c ** 2).sum())


def _minutos_en_carga(v):
    """Minutos que lleva el compresor en carga (COMP = 0) al final de `v`, con tope."""
    carga = (1 - v["COMP"].to_numpy()) == 1
    if not carga[-1]:
        return 0.0
    n = len(carga)
    k = n - 1
    while k > 0 and carga[k - 1]:
        k -= 1
    minutos = (v["timestamp"].iloc[-1] - v["timestamp"].iloc[k]).total_seconds() / 60
    return float(min(minutos, MAX_CARGA_SEGUIDA_MIN))


def _ctx_carga(todas):
    """`ctx_carga` al final de `todas` (lecturas seguidas del mismo tramo, ordenadas por tiempo).

    Devuelve NaN si no hay lecturas suficientes. Si `todas` trae las columnas `congelado` o
    `etiqueta`, no cuenta las lecturas congeladas, de fallo ni dudosas (como `construir_ventanas`).
    """
    t_fin = todas["timestamp"].iloc[-1]
    carga = (1 - todas["COMP"].to_numpy(dtype=float)) * 100
    util = np.ones(len(todas), dtype=bool)
    if "congelado" in todas.columns:
        util &= ~todas["congelado"].to_numpy(dtype=bool)
    if "etiqueta" in todas.columns:
        util &= ~todas["etiqueta"].isin(["fallo", "dudoso"]).to_numpy()
    edad = (t_fin - todas["timestamp"]).dt.total_seconds().to_numpy() / 60
    reciente = util & (edad < CTX_RECIENTE_MIN)
    previa = util & (edad >= CTX_RECIENTE_MIN) & (edad < MIN_HISTORIA_CTX_MIN)
    if (reciente.sum() < CTX_MIN_FRACCION * CTX_RECIENTE_MIN * LECTURAS_POR_MINUTO
            or previa.sum() < CTX_MIN_FRACCION * CTX_REF_H * 60 * LECTURAS_POR_MINUTO):
        return float("nan")
    return float(carga[reciente].mean() - carga[previa].mean())


def caracteristicas_ventana(v, historia=None):
    """Características de UNA ventana. `v` es un DataFrame con timestamp, COMP y las SENALES.

    `historia` son las lecturas anteriores a la ventana, seguidas y del mismo tramo: solo sirven
    para las dos columnas de contexto (`min_carga_seguida` mira hasta MAX_CARGA_SEGUIDA_MIN minutos
    atrás y `ctx_carga` hasta MIN_HISTORIA_CTX_MIN). Sin historia, la primera solo ve la ventana y
    la segunda sale NaN.
    """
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
    todas = v if historia is None or len(historia) == 0 else pd.concat([historia, v])
    car["min_carga_seguida"] = _minutos_en_carga(todas)
    car["ctx_carga"] = _ctx_carga(todas)
    return car


def construir_ventanas(df, minutos, paso_min=1, incluir_fallo=False):
    """Una fila por ventana de `minutos` minutos que avanza `paso_min` minutos.

    `df` debe tener: timestamp, segmento, congelado, etiqueta, COMP y las SENALES
    (y, si existe, la columna bloque). Cada ventana se calcula dentro de un segmento.
    Se descartan las ventanas incompletas y las que contienen lecturas congeladas, de fallo o
    dudosas (episodios de carga larga sin documentar y su margen, apartado 3.1 del notebook).
    La etiqueta de la ventana es la de su última lectura.
    Con `incluir_fallo=True` las lecturas de fallo ya no se descartan: salen ventanas con
    etiqueta `fallo` (las que acaban dentro de un fallo), para detectar el fallo ya en curso (5.5).
    Por defecto es False y todo queda igual que antes.
    """
    malos = ["dudoso"] if incluir_fallo else ["fallo", "dudoso"]
    admitidas = ["normal", "preaviso", "fallo"] if incluir_fallo else ["normal", "preaviso"]
    extras = [c for c in ["bloque"] if c in df.columns]
    d = df[["timestamp", "segmento", "congelado", "etiqueta", "COMP"] + SENALES + extras].copy()
    d = d.reset_index(drop=True)

    # Columnas auxiliares
    d["en_carga"] = (1 - d["COMP"]).astype(float)
    mismo_seg = d["segmento"] == d["segmento"].shift()
    d["inicio_carga"] = ((d["en_carga"] == 1) & (d["en_carga"].shift() == 0) & mismo_seg).astype(float)
    d["malo"] = (d["congelado"] | d["etiqueta"].isin(["fallo", "dudoso"])).astype(float)
    d["malo_ventana"] = (d["congelado"] | d["etiqueta"].isin(malos)).astype(float)
    d["es_fallo"] = (d["etiqueta"] == "fallo").astype(float)
    d["uno"] = 1.0
    # Minutos seguidos en carga hasta cada lectura (se reinicia al cambiar de segmento)
    nueva_racha = (d["en_carga"] != d["en_carga"].shift()) | ~mismo_seg
    inicio_racha = d.groupby(nueva_racha.cumsum())["timestamp"].transform("min")
    d["min_carga_seguida"] = np.where(d["en_carga"] == 1,
                                      (d["timestamp"] - inicio_racha).dt.total_seconds() / 60, 0.0)
    d["min_carga_seguida"] = d["min_carga_seguida"].clip(upper=MAX_CARGA_SEGUIDA_MIN)
    # Contexto de carga: última hora menos las CTX_REF_H horas anteriores, sin contar lecturas malas
    util = d["malo"] == 0
    d["carga_util"] = np.where(util, d["en_carga"] * 100, 0.0)
    d["util"] = util.astype(float)
    ctx = d.set_index("timestamp").groupby("segmento")[["carga_util", "util"]]
    rec_suma = ctx.rolling(f"{CTX_RECIENTE_MIN}min").sum().reset_index(drop=True)
    tot_suma = ctx.rolling(f"{MIN_HISTORIA_CTX_MIN}min").sum().reset_index(drop=True)
    n_rec = rec_suma["util"]
    n_prev = tot_suma["util"] - n_rec
    ctx_carga = (rec_suma["carga_util"] / n_rec.replace(0, np.nan)
                 - (tot_suma["carga_util"] - rec_suma["carga_util"]) / n_prev.replace(0, np.nan))
    ctx_valido = ((n_rec >= CTX_MIN_FRACCION * CTX_RECIENTE_MIN * LECTURAS_POR_MINUTO)
                  & (n_prev >= CTX_MIN_FRACCION * CTX_REF_H * 60 * LECTURAS_POR_MINUTO))
    d["ctx_carga"] = ctx_carga.where(ctx_valido).to_numpy()
    # Tiempo en minutos desde el inicio del segmento (para la pendiente)
    d["t"] = (d["timestamp"] - d.groupby("segmento")["timestamp"].transform("min")).dt.total_seconds() / 60
    d["t2"] = d["t"] ** 2
    for s in SENALES:
        d[f"{s}_xt"] = d[s] * d["t"]

    columnas = (SENALES + ["en_carga", "inicio_carga", "malo_ventana", "es_fallo", "uno", "t", "t2"]
                + [f"{s}_xt" for s in SENALES])
    rodante = d.set_index("timestamp").groupby("segmento")[columnas].rolling(f"{minutos}min")

    media = rodante.mean().reset_index(drop=True)
    desv = rodante[SENALES].std().reset_index(drop=True)
    minimo = rodante[SENALES].min().reset_index(drop=True)
    maximo = rodante[SENALES].max().reset_index(drop=True)
    suma = rodante[["inicio_carga", "uno"]].sum().reset_index(drop=True)
    malo = rodante[["malo_ventana", "es_fallo"]].max().reset_index(drop=True)

    # Una ventana cada `paso_min` minutos, y solo si está completa y limpia
    paso = LECTURAS_POR_MINUTO * paso_min
    esperadas = minutos * LECTURAS_POR_MINUTO
    valida = ((d.index % paso == 0)
              & (suma["uno"] >= MINIMO_LECTURAS * esperadas)
              & (malo["malo_ventana"] == 0)
              # con incluir_fallo, una ventana que acaba fuera del fallo no puede contener lecturas de fallo
              & ((d["etiqueta"] == "fallo") | (malo["es_fallo"] == 0))
              & d["etiqueta"].isin(admitidas))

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
    salida["min_carga_seguida"] = d.loc[valida, "min_carga_seguida"]
    salida["ctx_carga"] = d.loc[valida, "ctx_carga"]
    return salida.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Datos para la app de Streamlit (parte de datos)
# ---------------------------------------------------------------------------
# Intervalos de los 4 fallos de aire con su inicio y fin REALES (apartado 1.10 del notebook): el
# compresor entra en carga continua antes de la hora del informe en F2, F3 y F4, y en F1 y F3
# sigue cargado después de la hora de fin del informe
FALLOS_INTERVALOS = [
    (1, "2020-04-18 00:00:00", "2020-04-19 01:55:36"),
    (2, "2020-05-29 23:14:56", "2020-05-30 06:00:00"),
    (3, "2020-06-05 09:48:30", "2020-06-08 13:07:12"),
    (4, "2020-07-15 14:25:23", "2020-07-15 19:00:00"),
]


def resumen_por_hora(df):
    """Resumen de las lecturas por hora, para que la app no necesite el CSV (que pesa mucho).

    `df` debe tener timestamp, COMP, congelado, etiqueta y las SENALES. Devuelve una fila por
    hora con la media de cada señal, el % de tiempo en carga, el % de lecturas congeladas, el %
    dentro de un fallo y el % dudoso. En los tramos congelados el sistema repite el último valor
    de las señales analógicas y `COMP` cambia sin sentido (82 veces por hora, frente a 5 en el
    resto), así que esas lecturas no entran en ninguna media, ni en `pct_carga`."""
    d = df[["timestamp", "COMP", "congelado", "etiqueta"] + SENALES].copy()
    d["hora"] = d["timestamp"].dt.floor("h")
    d["en_carga"] = (1 - d["COMP"]).astype(float) * 100
    d["pct_congelado"] = d["congelado"].astype(float) * 100
    d["pct_fallo"] = (d["etiqueta"] == "fallo").astype(float) * 100
    d["pct_dudoso"] = (d["etiqueta"] == "dudoso").astype(float) * 100
    d.loc[d["congelado"], SENALES + ["en_carga"]] = np.nan
    salida = d.groupby("hora").agg({**{s: "mean" for s in SENALES}, "en_carga": "mean",
                                    "pct_congelado": "mean", "pct_fallo": "mean",
                                    "pct_dudoso": "mean", "timestamp": "size"})
    return salida.rename(columns={"en_carga": "pct_carga", "timestamp": "lecturas"}).reset_index()


# ---------------------------------------------------------------------------
# Indicador de la válvula DV (aviso de mantenimiento, a escala de semanas)
# ---------------------------------------------------------------------------
# Mientras el compresor carga, la presión de la DV debe ser 0. Los fallos 1 a 3 y los episodios sin
# documentar son una misma avería: la válvula se abre durante la carga y se escapa aire (informe de
# Igor, `pruebas/Igor_pruebas`). El indicador solo cuenta ciclos de carga con la DV abierta, sin entrenar.
DV_ABIERTA_BAR = 0.3         # presión en la DV por encima de la cual se considera abierta
DV_MIN_LECTURAS = 2          # lecturas (de 10 s) con la DV abierta para contar un ciclo: 20 s o más
CICLO_NORMAL_MAX_MIN = 10    # un ciclo de carga normal dura hasta 10 minutos
MINI_EPISODIO_MAX_MIN = 60   # entre 10 y 60 minutos es un mini-episodio; más, un episodio
INDICADOR_MIN_CICLOS = 3     # el indicador se enciende con 3 ciclos con DV abierta ...
INDICADOR_DIAS = 7           # ... en los últimos 7 días, o con algún mini-episodio con DV abierta


def ciclos_carga_dv(df):
    """Un ciclo de carga por fila, con cuántas lecturas tuvo la DV abierta.

    `df` necesita timestamp, COMP y DV_pressure (y segmento y congelado, si existen). La última
    lectura de cada carga no cuenta: al acabar la carga la DV se abre siempre un instante.
    Devuelve inicio, fin, lecturas_dv, minutos, con_dv y tipo (`ciclo`, `mini` o `largo`).
    """
    d = df[["timestamp", "COMP", "DV_pressure"] + [c for c in ("segmento", "congelado") if c in df.columns]]
    d = d.sort_values("timestamp")
    if "congelado" in d.columns:
        d = d[~d["congelado"].astype(bool)]
    d = d.reset_index(drop=True)
    seg = d["segmento"] if "segmento" in d.columns else (d["timestamp"].diff().dt.total_seconds() > 60).cumsum()
    carga = d["COMP"] == 0
    d["id"] = ((carga != carga.shift()) | (seg != seg.shift())).cumsum()
    c = d[carga].copy()
    c["ultima"] = c["id"] != c["id"].shift(-1)
    c["dv"] = (c["DV_pressure"] > DV_ABIERTA_BAR) & ~c["ultima"]
    ciclos = c.groupby("id").agg(inicio=("timestamp", "first"), fin=("timestamp", "last"),
                                 lecturas_dv=("dv", "sum")).reset_index(drop=True)
    ciclos["minutos"] = (ciclos["fin"] - ciclos["inicio"]).dt.total_seconds() / 60
    ciclos["con_dv"] = ciclos["lecturas_dv"] >= DV_MIN_LECTURAS
    ciclos["tipo"] = np.select([ciclos["minutos"] <= CICLO_NORMAL_MAX_MIN, ciclos["minutos"] < MINI_EPISODIO_MAX_MIN],
                               ["ciclo", "mini"], "largo")
    return ciclos


def indicador_valvula(ciclos, ahora, dias=INDICADOR_DIAS, min_ciclos=INDICADOR_MIN_CICLOS):
    """Estado del indicador en el instante `ahora`, con los ciclos de `ciclos_carga_dv`."""
    ahora = pd.Timestamp(ahora)
    r = ciclos[ciclos["con_dv"] & (ciclos["inicio"] > ahora - pd.Timedelta(days=dias)) & (ciclos["inicio"] <= ahora)]
    n_ciclos, n_mini = int((r["tipo"] == "ciclo").sum()), int((r["tipo"] == "mini").sum())
    return {"ciclos_con_dv": n_ciclos, "mini_episodios_con_dv": n_mini,
            "encendido": bool(n_ciclos >= min_ciclos or n_mini >= 1)}


def indicador_valvula_serie(ciclos, instantes, dias=INDICADOR_DIAS, min_ciclos=INDICADOR_MIN_CICLOS):
    """El mismo indicador en muchos instantes a la vez (serie booleana indexada por `instantes`)."""
    t = pd.DatetimeIndex(instantes).to_numpy()
    ventana = np.timedelta64(dias, "D")

    def cuenta(tipo):
        a = np.sort(ciclos.loc[ciclos["con_dv"] & (ciclos["tipo"] == tipo), "inicio"].to_numpy())
        return np.searchsorted(a, t, side="right") - np.searchsorted(a, t - ventana, side="right")
    return pd.Series((cuenta("ciclo") >= min_ciclos) | (cuenta("mini") >= 1), index=pd.DatetimeIndex(instantes))

"""modeling.py: código reutilizable de la sección 5 (modelado).

Lo usan el notebook, la app de Streamlit y la API, igual que features.py.

Ideas de diseño (ver sección 5 del notebook):
- Validación leave-one-failure-out en las 3 particiones de 3.2 (bloques 2, 3 y 4) con margen de 24 h.
- Escalador, PCA y modelo se ajustan SOLO con el entrenamiento de cada partición (Pipeline).
- El umbral de decisión NO se elige mirando la prueba: se elige con predicciones "fuera de muestra"
  sobre los bloques de entrenamiento (validación interna por bloques), para que el nivel de
  falsas alarmas sea el objetivo (por defecto el de la regla base, 0,5 por semana). Las horas de
  la zona de anticipación (previas a cada fallo) no cuentan como falsas alarmas al elegirlo.
- Las métricas se dan por fallo y por evento: AUC y AP por ventana, falsas alarmas por semana y
  antelación en horas (positiva = avisa antes de que empiece el fallo).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import COLUMNAS_SELECCION

PURGA_H = 24                  # margen entre entrenamiento y prueba (3.2)
BLOQUES_PRUEBA = (2, 3, 4)    # el fallo 1 no tiene preaviso utilizable
MIN_POR_SEMANA = 7 * 24 * 60  # las ventanas salen una por minuto


# ----------------------------------------------------------------------------------------------
# Especificación de un experimento
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Especificacion:
    """Un experimento = algoritmo + características + PCA + forma de tratar el desbalanceo."""
    nombre: str
    algoritmo: str = "logistica"        # "logistica", "bosque" o "hgb"
    columnas: tuple = tuple(COLUMNAS_SELECCION)
    pca: float | None = None            # fracción de varianza a conservar (p. ej. 0.95); None = sin PCA
    desbalanceo: str = "submuestreo"    # "pesos" (class_weight) o "submuestreo" (de las normales)
    ratio: int = 50                     # normales por cada preaviso si hay submuestreo


def sin_columnas(columnas, prefijos):
    """Quita las características cuyo nombre empieza por alguno de los prefijos."""
    return tuple(c for c in columnas if not any(c.startswith(p) for p in prefijos))


def crear_modelo(esp, semilla=0):
    """Pipeline sin ajustar: escalador, PCA opcional y clasificador."""
    peso = "balanced" if esp.desbalanceo == "pesos" else None
    if esp.algoritmo == "logistica":
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight=peso, random_state=semilla)
    elif esp.algoritmo == "bosque":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=20, n_jobs=-1, random_state=semilla,
            class_weight="balanced_subsample" if peso else None)
    elif esp.algoritmo == "hgb":
        clf = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
            class_weight=peso, random_state=semilla)
    else:
        raise ValueError(f"Algoritmo desconocido: {esp.algoritmo}")
    pasos = [("escala", StandardScaler())]
    if esp.pca:
        pasos.append(("pca", PCA(n_components=esp.pca, random_state=semilla)))
    pasos.append(("clf", clf))
    return Pipeline(pasos)


# ----------------------------------------------------------------------------------------------
# Particiones y entrenamiento
# ----------------------------------------------------------------------------------------------
def _purgar(df, ini, fin, horas):
    """True para las ventanas a menos de `horas` del intervalo [ini, fin]."""
    m = pd.Timedelta(hours=horas)
    return (df["timestamp"] >= ini - m) & (df["timestamp"] <= fin + m)


def _en_zona(ts, inicios, zona_h):
    """True para los instantes que caen en las `zona_h` horas anteriores al inicio de algún fallo."""
    ts = pd.DatetimeIndex(ts)
    dentro = np.zeros(len(ts), dtype=bool)
    for ini in inicios:
        dentro |= (ts >= ini - pd.Timedelta(hours=zona_h)) & (ts < ini)
    return dentro


def particion(ventanas, k, purga_h=PURGA_H):
    """Máscaras (entrenamiento, prueba) de la partición del fallo k, igual que en 3.2."""
    prueba = ventanas["bloque"] == k
    ini, fin = ventanas.loc[prueba, "timestamp"].min(), ventanas.loc[prueba, "timestamp"].max()
    entrena = ~prueba & ~_purgar(ventanas, ini, fin, purga_h)
    return entrena, prueba


def _submuestrear(entrenamiento, ratio, semilla):
    """Todas las ventanas de preaviso y `ratio` normales por cada una (al azar)."""
    pos = entrenamiento[entrenamiento["etiqueta"] == "preaviso"]
    neg = entrenamiento[entrenamiento["etiqueta"] == "normal"]
    n = min(len(neg), ratio * len(pos))
    return pd.concat([pos, neg.sample(n, random_state=semilla)])


def entrenar(esp, entrenamiento, semilla=0):
    """Ajusta el pipeline con el entrenamiento (nunca con la prueba). Devuelve None si no hay preaviso."""
    if (entrenamiento["etiqueta"] == "preaviso").sum() == 0:
        return None
    datos = (_submuestrear(entrenamiento, esp.ratio, semilla)
             if esp.desbalanceo == "submuestreo" else entrenamiento)
    modelo = crear_modelo(esp, semilla)
    modelo.fit(datos[list(esp.columnas)], datos["etiqueta"] == "preaviso")
    return modelo


def puntuar(modelo, df, esp):
    """Probabilidad de preaviso de cada ventana."""
    return modelo.predict_proba(df[list(esp.columnas)])[:, 1]


# ----------------------------------------------------------------------------------------------
# Alarmas por evento
# ----------------------------------------------------------------------------------------------
def inicios_alarma(ts, activa, persistencia=1):
    """Instantes en que salta cada alarma.

    Una alarma salta cuando hay `persistencia` ventanas seguidas (una por minuto, sin huecos) con
    puntuación >= umbral, y no vuelve a saltar hasta que la racha se corta. `ts` debe ir ordenado.
    """
    ts = pd.DatetimeIndex(ts)
    activa = np.asarray(activa, dtype=bool)
    n = len(ts)
    if n == 0:
        return ts[:0]
    pasos = np.diff(ts.values).astype("timedelta64[s]").astype(int)
    contiguo = np.r_[False, pasos <= 90]
    previa_activa = np.r_[False, activa[:-1]]
    nuevo = activa & ~(previa_activa & contiguo)
    inicio_racha = np.flatnonzero(nuevo)
    id_racha = np.cumsum(nuevo) - 1
    pos = np.arange(n) - inicio_racha[np.clip(id_racha, 0, None)] if len(inicio_racha) else np.zeros(n, int)
    return ts[activa & (pos == persistencia - 1)]


def elegir_umbral(ts, puntuacion, objetivo_fa_semana, persistencia, minutos_normales):
    """Umbral más bajo cuyas falsas alarmas por semana no superan el objetivo (sobre datos normales)."""
    orden = np.argsort(ts.values if hasattr(ts, "values") else ts)
    ts = pd.DatetimeIndex(np.asarray(ts)[orden])
    p = np.asarray(puntuacion)[orden]
    semanas = minutos_normales / MIN_POR_SEMANA
    candidatos = np.unique(np.quantile(p, np.r_[np.linspace(0.5, 0.99, 50), np.linspace(0.99, 0.99999, 200)]))
    for u in candidatos:
        if len(inicios_alarma(ts, p >= u, persistencia)) / semanas <= objetivo_fa_semana:
            return float(u)
    return float(p.max() + 1e-9)   # ninguna alarma posible con ese objetivo


def umbral_por_oof(entrenamiento, esp, objetivo_fa_semana=0.5, persistencia=3, semilla=0,
                   purga_h=PURGA_H, inicios=(), zona_h=0):
    """Elige el umbral SOLO con el entrenamiento: validación interna por bloques (leave-one-block-out).

    Para cada bloque del entrenamiento se ajusta el modelo con los demás (con margen de 24 h) y se
    puntúan las ventanas normales del bloque excluido. El umbral es el que da `objetivo_fa_semana`
    falsas alarmas por semana sobre esas puntuaciones fuera de muestra.

    Las ventanas de las `zona_h` horas anteriores al inicio de cada fallo (`inicios`) no cuentan: al
    evaluar, una alarma ahí es un aviso y no una falsa alarma, así que aquí tampoco puede serlo.
    """
    ts_all, p_all = [], []
    for b in sorted(entrenamiento["bloque"].unique()):
        fuera = entrenamiento["bloque"] == b
        ini, fin = entrenamiento.loc[fuera, "timestamp"].min(), entrenamiento.loc[fuera, "timestamp"].max()
        interno = entrenamiento[~fuera & ~_purgar(entrenamiento, ini, fin, purga_h)]
        modelo = entrenar(esp, interno, semilla)
        if modelo is None:
            continue
        normales = entrenamiento[fuera & (entrenamiento["etiqueta"] == "normal")]
        if zona_h and len(inicios):
            normales = normales[~_en_zona(normales["timestamp"], inicios, zona_h)]
        if len(normales) == 0:
            continue
        ts_all.append(normales["timestamp"].to_numpy())
        p_all.append(puntuar(modelo, normales, esp))
    if not ts_all:
        raise ValueError("No hay datos suficientes para elegir el umbral dentro del entrenamiento")
    ts, p = np.concatenate(ts_all), np.concatenate(p_all)
    return elegir_umbral(ts, p, objetivo_fa_semana, persistencia, len(ts))


# ----------------------------------------------------------------------------------------------
# Evaluación por fallo
# ----------------------------------------------------------------------------------------------
def evaluar_prueba(prueba, puntuacion, umbral, inicio_fallo, persistencia=3, zona_h=24):
    """Métricas de un bloque de prueba (un fallo).

    - AUC y AP: ventanas `normal` frente a `preaviso`, como en 4.3.
    - Zona de anticipación: las `zona_h` horas anteriores al inicio real. Una alarma ahí cuenta como
      aviso (no como falsa alarma), aunque la ventana esté etiquetada `normal` (el preaviso solo
      etiqueta las 2 h previas). Antelación = horas desde la primera alarma hasta el inicio.
    - Falsas alarmas por semana: alarmas fuera de la zona, sobre ventanas `normal`.
    """
    prueba = prueba.assign(_p=puntuacion).sort_values("timestamp")
    y = prueba["etiqueta"] == "preaviso"
    out = {
        "AUC": roc_auc_score(y, prueba["_p"]) if y.any() else np.nan,
        "AP": average_precision_score(y, prueba["_p"]) if y.any() else np.nan,
        "AP azar": float(y.mean()),
    }
    alarmas = inicios_alarma(prueba["timestamp"], prueba["_p"].to_numpy() >= umbral, persistencia)
    zona = (prueba["timestamp"] >= inicio_fallo - pd.Timedelta(hours=zona_h)) & (prueba["timestamp"] < inicio_fallo)
    en_zona = alarmas[(alarmas >= inicio_fallo - pd.Timedelta(hours=zona_h)) & (alarmas < inicio_fallo)]
    fuera = alarmas[(alarmas < inicio_fallo - pd.Timedelta(hours=zona_h)) | (alarmas >= inicio_fallo)]
    normales_fuera = ((prueba["etiqueta"] == "normal") & ~zona).sum()
    sem = max(normales_fuera / MIN_POR_SEMANA, 1e-9)
    # alarmas fuera de zona que caen en ventanas normales (las únicas posibles fuera de la zona)
    out.update({
        "umbral": umbral,
        "falsas alarmas/semana": len(fuera) / sem,
        "falsas alarmas": len(fuera),
        "semanas normales": normales_fuera / MIN_POR_SEMANA,
        "avisa antes": len(en_zona) > 0,
        "antelación (h)": (inicio_fallo - en_zona.min()).total_seconds() / 3600 if len(en_zona) else np.nan,
    })
    return out


def validar(ventanas, fallos, esp, objetivo_fa_semana=0.5, persistencia=3, zona_h=24, semilla=0):
    """Valida un experimento en las 3 particiones. Devuelve una fila por fallo."""
    filas = []
    inicios = dict(zip(fallos["fallo"], fallos["inicio"]))
    for k in BLOQUES_PRUEBA:
        entrena_m, prueba_m = particion(ventanas, k)
        entrenamiento, prueba = ventanas[entrena_m], ventanas[prueba_m]
        umbral = umbral_por_oof(entrenamiento, esp, objetivo_fa_semana, persistencia, semilla,
                                inicios=list(inicios.values()), zona_h=zona_h)
        modelo = entrenar(esp, entrenamiento, semilla)
        fila = {"experimento": esp.nombre, "fallo": k}
        fila.update(evaluar_prueba(prueba, puntuar(modelo, prueba, esp), umbral, inicios[k],
                                   persistencia, zona_h))
        filas.append(fila)
    return pd.DataFrame(filas)


def validar_regla(ventanas, fallos, columna, objetivo_fa_semana=0.5, persistencia=3, zona_h=24,
                  nombre=None):
    """Regla sin entrenar: alarma cuando `columna` supera un umbral (más valor = más riesgo).

    No aprende de los fallos: el umbral se elige solo con las ventanas `normal` del entrenamiento
    de cada partición (sin las `zona_h` horas previas a cada fallo), para que den
    `objetivo_fa_semana` falsas alarmas por semana. Solo usa las ventanas donde `columna` tiene valor.
    """
    v = ventanas.dropna(subset=[columna])
    inicios = dict(zip(fallos["fallo"], fallos["inicio"]))
    filas = []
    for k in BLOQUES_PRUEBA:
        entrena_m, prueba_m = particion(v, k)
        entrenamiento, prueba = v[entrena_m], v[prueba_m]
        normales = entrenamiento[entrenamiento["etiqueta"] == "normal"]
        normales = normales[~_en_zona(normales["timestamp"], list(inicios.values()), zona_h)]
        umbral = elegir_umbral(normales["timestamp"].to_numpy(), normales[columna].to_numpy(),
                               objetivo_fa_semana, persistencia, len(normales))
        fila = {"experimento": nombre or f"regla {columna}", "fallo": k}
        fila.update(evaluar_prueba(prueba, prueba[columna].to_numpy(), umbral, inicios[k],
                                   persistencia, zona_h))
        filas.append(fila)
    return pd.DataFrame(filas)


def comparar(ventanas, fallos, especificaciones, **kw):
    """Valida varios experimentos y junta los resultados (una fila por experimento y fallo)."""
    return pd.concat([validar(ventanas, fallos, e, **kw) for e in especificaciones], ignore_index=True)


def latencia_en_fallo(modelo, esp, ventanas_fallo, umbral, inicio_fallo, persistencia=3):
    """Minutos desde el inicio real del fallo hasta la primera alarma, con ventanas DENTRO del fallo.

    `ventanas_fallo` debe tener las mismas columnas que `ventanas` pero calculadas sobre las
    lecturas del fallo (que `construir_ventanas` descarta hoy). Devuelve NaN si no salta ninguna.
    """
    v = ventanas_fallo.sort_values("timestamp")
    al = inicios_alarma(v["timestamp"], puntuar(modelo, v, esp) >= umbral, persistencia)
    al = al[al >= inicio_fallo]
    return (al.min() - inicio_fallo).total_seconds() / 60 if len(al) else np.nan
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
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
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
    algoritmo: str = "logistica"        # "logistica", "bosque", "hgb", "mlp" o "iforest"
    columnas: tuple = tuple(COLUMNAS_SELECCION)
    pca: float | None = None            # fracción de varianza a conservar (p. ej. 0.95); None = sin PCA
    desbalanceo: str = "submuestreo"    # "pesos" (class_weight) o "submuestreo" (de las normales)
    ratio: int = 50                     # normales por cada preaviso si hay submuestreo


def sin_columnas(columnas, prefijos):
    """Quita las características cuyo nombre empieza por alguno de los prefijos."""
    return tuple(c for c in columnas if not any(c.startswith(p) for p in prefijos))


def crear_modelo(esp, semilla=0, params=None):
    """Pipeline sin ajustar: escalador, PCA opcional y clasificador.

    `params` (opcional) cambia hiperparámetros del clasificador respecto a los de por defecto, por
    ejemplo `{"max_depth": 5}`; lo usa el panel de entrenamiento de la app. Sin `params`, todo
    queda igual que en el notebook.
    """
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
    elif esp.algoritmo == "mlp":
        # red pequeña; sin pesos (MLPClassifier no los admite), por eso se usa con submuestreo
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=300,
                            early_stopping=True, random_state=semilla)
    elif esp.algoritmo == "iforest":
        # detector de anomalías: no usa etiquetas, se ajusta solo con ventanas normales
        clf = IsolationForest(n_estimators=200, max_samples=1024, random_state=semilla, n_jobs=-1)
    else:
        raise ValueError(f"Algoritmo desconocido: {esp.algoritmo}")
    if params:
        clf.set_params(**params)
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


def _submuestrear(entrenamiento, ratio, semilla, positiva="preaviso"):
    """Todas las ventanas positivas y `ratio` normales por cada una (al azar)."""
    pos = entrenamiento[entrenamiento["etiqueta"] == positiva]
    neg = entrenamiento[entrenamiento["etiqueta"] == "normal"]
    n = min(len(neg), ratio * len(pos))
    return pd.concat([pos, neg.sample(n, random_state=semilla)])


def entrenar(esp, entrenamiento, semilla=0, positiva="preaviso", params=None):
    """Ajusta el pipeline con el entrenamiento (nunca con la prueba). Devuelve None si no hay positivas.

    `positiva` es la etiqueta que se quiere detectar: `preaviso` (anticipar, 5.2-5.4) o `fallo`
    (detectar el fallo ya en curso, 5.5). `params` cambia hiperparámetros del clasificador (app).
    """
    if esp.algoritmo == "iforest":
        # sin etiquetas: solo ventanas normales (hasta 60.000, al azar, para ir rápido)
        normales = entrenamiento[entrenamiento["etiqueta"] == "normal"]
        if len(normales) == 0:
            return None
        datos = normales.sample(min(len(normales), 60000), random_state=semilla)
        modelo = crear_modelo(esp, semilla, params)
        modelo.fit(datos[list(esp.columnas)])
        return modelo
    if (entrenamiento["etiqueta"] == positiva).sum() == 0:
        return None
    datos = (_submuestrear(entrenamiento, esp.ratio, semilla, positiva)
             if esp.desbalanceo == "submuestreo" else entrenamiento)
    modelo = crear_modelo(esp, semilla, params)
    modelo.fit(datos[list(esp.columnas)], datos["etiqueta"] == positiva)
    return modelo


def puntuar(modelo, df, esp):
    """Probabilidad de preaviso de cada ventana (en el Isolation Forest, su puntuación de anomalía)."""
    if esp.algoritmo == "iforest":
        return -modelo.score_samples(df[list(esp.columnas)])   # más alto = más raro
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
                   purga_h=PURGA_H, inicios=(), zona_h=0, positiva="preaviso"):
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
        modelo = entrenar(esp, interno, semilla, positiva)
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


# ----------------------------------------------------------------------------------------------
# Detección del fallo en curso (5.5)
# ----------------------------------------------------------------------------------------------
BLOQUES_DETECCION = (1, 2, 3, 4)   # aquí los 4 fallos sirven de prueba: todos tienen ventanas dentro


def evaluar_deteccion(prueba, puntuacion, umbral, inicio, fin, persistencia=3, zona_h=12, extra=None):
    """Métricas de la detección de un fallo (`prueba` con ventanas normal, preaviso y fallo).

    - AUC y AP: ventanas `fallo` frente a `normal`.
    - Latencia (min): desde el inicio real hasta la primera alarma DENTRO del fallo (NaN si no salta).
    - Antelación (h): si salta una alarma en las `zona_h` horas previas al inicio (solo F4 la tiene).
    - Falsas alarmas por semana: alarmas fuera de la zona y del fallo, sobre ventanas `normal`.
    - `extra`: instantes de alarma de otra regla que se suman a las del modelo (detector combinado).
    """
    prueba = prueba.assign(_p=puntuacion).sort_values("timestamp")
    y = prueba["etiqueta"] == "fallo"
    ok = prueba["etiqueta"].isin(["normal", "fallo"])
    out = {"AUC": roc_auc_score(y[ok], prueba.loc[ok, "_p"]) if y.any() else np.nan,
           "AP": average_precision_score(y[ok], prueba.loc[ok, "_p"]) if y.any() else np.nan}
    alarmas = inicios_alarma(prueba["timestamp"], prueba["_p"].to_numpy() >= umbral, persistencia)
    if extra is not None:
        alarmas = alarmas.union(pd.DatetimeIndex(extra))
    z0 = inicio - pd.Timedelta(hours=zona_h)
    dentro = alarmas[(alarmas >= inicio) & (alarmas <= fin)]
    antes = alarmas[(alarmas >= z0) & (alarmas < inicio)]
    fuera = alarmas[(alarmas < z0) | (alarmas > fin)]
    t = prueba["timestamp"]
    normales = ((prueba["etiqueta"] == "normal") & ~((t >= z0) & (t < inicio))).sum()
    sem = max(normales / MIN_POR_SEMANA, 1e-9)
    out.update({
        "umbral": umbral,
        "detecta": len(dentro) > 0 or len(antes) > 0,
        "latencia (min)": (dentro.min() - inicio).total_seconds() / 60 if len(dentro) else np.nan,
        "avisa antes": len(antes) > 0,
        "antelación (h)": (inicio - antes.min()).total_seconds() / 3600 if len(antes) else np.nan,
        "falsas alarmas": len(fuera),
        "semanas normales": normales / MIN_POR_SEMANA,
        "falsas alarmas/semana": len(fuera) / sem,
    })
    return out


def _alarmas_regla(prueba, regla_min):
    """Alarmas de la regla base (4.8): `regla_min` minutos seguidos en carga al final de la ventana."""
    pr = prueba.sort_values("timestamp")
    return inicios_alarma(pr["timestamp"], (pr["min_carga_seguida"] >= regla_min).to_numpy(), 1)


def validar_deteccion(ventanas, fallos, esp, objetivo_fa_semana=0.5, persistencia=3, zona_h=12,
                      semilla=0, regla_min=None):
    """Valida la detección del fallo en curso con leave-one-failure-out (los 4 fallos).

    `ventanas` viene de `construir_ventanas(..., incluir_fallo=True)`. Se entrena con `normal`
    frente a `fallo` (las de `preaviso` quedan fuera del entrenamiento: no son normales ni fallo).
    El umbral sale solo del entrenamiento, como en `validar`. Devuelve una fila por fallo.
    Con `regla_min` (p. ej. 30) el detector es combinado: salta si lo hace el modelo O la regla de
    `regla_min` minutos seguidos en carga.
    """
    inicios = dict(zip(fallos["fallo"], fallos["inicio"]))
    fines = dict(zip(fallos["fallo"], fallos["fin"]))
    filas = []
    for k in BLOQUES_DETECCION:
        entrena_m, prueba_m = particion(ventanas, k)
        entrenamiento = ventanas[entrena_m & (ventanas["etiqueta"] != "preaviso")]
        prueba = ventanas[prueba_m]
        umbral = umbral_por_oof(entrenamiento, esp, objetivo_fa_semana, persistencia, semilla,
                                inicios=list(inicios.values()), zona_h=zona_h, positiva="fallo")
        modelo = entrenar(esp, entrenamiento, semilla, positiva="fallo")
        fila = {"experimento": esp.nombre, "fallo": k}
        extra = _alarmas_regla(prueba, regla_min) if regla_min else None
        fila.update(evaluar_deteccion(prueba, puntuar(modelo, prueba, esp), umbral, inicios[k],
                                      fines[k], persistencia, zona_h, extra))
        filas.append(fila)
    return pd.DataFrame(filas)


def validar_regla_deteccion(ventanas, fallos, regla_min=30, persistencia=3, zona_h=12):
    """La regla base sola, evaluada con las mismas ventanas y métricas que `validar_deteccion`."""
    inicios = dict(zip(fallos["fallo"], fallos["inicio"]))
    fines = dict(zip(fallos["fallo"], fallos["fin"]))
    filas = []
    for k in BLOQUES_DETECCION:
        prueba = ventanas[ventanas["bloque"] == k]
        fila = {"experimento": f"regla T = {regla_min}", "fallo": k}
        fila.update(evaluar_deteccion(prueba, np.zeros(len(prueba)), 1.0, inicios[k], fines[k],
                                      persistencia, zona_h, _alarmas_regla(prueba, regla_min)))
        filas.append(fila)
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# Coste de los errores (5.7)
# ----------------------------------------------------------------------------------------------
def curva_costes(ventanas, fallos, esp, umbrales, persistencia=3, zona_h=12, semilla=0, regla_min=None,
                 limite_min=60):
    """Fallos no detectados y falsas alarmas para cada umbral, con predicciones fuera de muestra.

    Para cada fallo se entrena con los demás (como en `validar_deteccion`) y se puntúa el bloque
    de prueba UNA vez; después se cuentan las alarmas con cada umbral. Un fallo cuenta como
    detectado **a tiempo** si salta alguna alarma entre `zona_h` horas antes de su inicio y
    `limite_min` minutos después (avisar tarde equivale a no avisar: es un supuesto nuestro). Las
    alarmas fuera de la zona y del fallo son falsas. Devuelve una fila por umbral y fallo.
    """
    inicios = dict(zip(fallos["fallo"], fallos["inicio"]))
    fines = dict(zip(fallos["fallo"], fallos["fin"]))
    puntuaciones = {}
    for k in BLOQUES_DETECCION:
        entrena_m, prueba_m = particion(ventanas, k)
        entrenamiento = ventanas[entrena_m & (ventanas["etiqueta"] != "preaviso")]
        modelo = entrenar(esp, entrenamiento, semilla, positiva="fallo")
        prueba = ventanas[prueba_m].sort_values("timestamp")
        puntuaciones[k] = (prueba, puntuar(modelo, prueba, esp))
    filas = []
    for u in umbrales:
        for k, (prueba, p) in puntuaciones.items():
            alarmas = inicios_alarma(prueba["timestamp"], p >= u, persistencia)
            if regla_min:
                alarmas = alarmas.union(_alarmas_regla(prueba, regla_min))
            z0 = inicios[k] - pd.Timedelta(hours=zona_h)
            dentro = (alarmas >= z0) & (alarmas <= fines[k])
            a_tiempo = (alarmas >= z0) & (alarmas <= inicios[k] + pd.Timedelta(minutes=limite_min))
            t = prueba["timestamp"]
            normales = ((prueba["etiqueta"] == "normal") & ~((t >= z0) & (t < inicios[k]))).sum()
            primera = alarmas[(alarmas >= z0) & (alarmas <= fines[k])]
            # una alarma anterior al inicio (aviso con antelación) no tiene retraso: cuenta 0
            retraso = max((primera.min() - inicios[k]).total_seconds() / 60, 0.0) if len(primera) else np.nan
            filas.append({"umbral": float(u), "fallo": k, "detectado": bool(a_tiempo.any()),
                          "retraso (min)": min(retraso, limite_min) if retraso == retraso else limite_min,
                          "falsas alarmas": int((~dentro).sum()),
                          "semanas normales": normales / MIN_POR_SEMANA})
    return pd.DataFrame(filas)


def coste_por_umbral(curva, coste_fn, coste_fp, coste_minuto=0.0):
    """Coste total por umbral: `coste_fn` por fallo no detectado a tiempo, `coste_fp` por falsa
    alarma y `coste_minuto` por cada minuto de retraso en detectar (con tope en `limite_min`)."""
    g = curva.groupby("umbral").agg(no_detectados=("detectado", lambda x: int((~x).sum())),
                                    falsas_alarmas=("falsas alarmas", "sum"),
                                    retraso_total_min=("retraso (min)", "sum"),
                                    semanas_normales=("semanas normales", "sum"))
    g["coste"] = (coste_fn * g["no_detectados"] + coste_fp * g["falsas_alarmas"]
                  + coste_minuto * g["retraso_total_min"])
    return g

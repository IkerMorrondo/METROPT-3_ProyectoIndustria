"""detector.py: el detector final (MLP + regla de 30 minutos) y el indicador de la válvula DV.

Lo usan la API de BentoML (`service.py`) y la app de Streamlit, igual que features.py y modeling.py.

- Detector (alarma principal, 5.5 a 5.7): salta si el MLP supera el umbral durante 3 ventanas
  seguidas, O si el compresor lleva 30 minutos seguidos en carga (la regla de 4.8).
- Indicador de la válvula (aviso de mantenimiento, 5.8): 3 ciclos de carga con la DV abierta en
  7 días, o algún mini-episodio con la DV abierta.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import LECTURAS_POR_MINUTO, SENALES, ciclos_carga_dv, construir_ventanas, indicador_valvula
from modeling import Especificacion, entrenar, puntuar

NOMBRE_MODELO = "detector_apu"
ARCHIVO_MODELO = Path(__file__).parent / "models" / "detector_apu.joblib"   # copia que viaja en el zip
ESPECIFICACION = Especificacion("MLP", algoritmo="mlp")   # 26 características de COLUMNAS_SELECCION
UMBRAL = 0.99                 # el que sale de 5.7 (óptimo en los tres escenarios de coste)
PERSISTENCIA = 3              # ventanas seguidas (una por minuto) por encima del umbral
VENTANA_MIN = 10              # minutos de cada ventana
REGLA_MIN = 30                # minutos seguidos en carga que activan la regla de 4.8
MIN_MINUTOS_DETECTOR = 60     # la API necesita lecturas que cubran al menos 60 minutos
COLUMNAS_DETECTOR = ["timestamp"] + SENALES + ["COMP"]
COLUMNAS_VALVULA = ["timestamp", "COMP", "DV_pressure"]


def entrenar_detector(ventanas_det, semilla=0):
    """Ajusta el MLP con TODAS las ventanas (normales y de fallo; las de preaviso quedan fuera).

    `ventanas_det` viene de `construir_ventanas(..., incluir_fallo=True)`, como en 5.5.
    """
    entrenamiento = ventanas_det[ventanas_det["etiqueta"] != "preaviso"]
    return entrenar(ESPECIFICACION, entrenamiento, semilla, positiva="fallo")


def _racha_final(ts, activa):
    """Cuántas ventanas seguidas (sin huecos) llevan activas hasta la última."""
    n, previa = 0, None
    for t, a in zip(reversed(list(ts)), reversed(list(activa))):
        if not a or (previa is not None and (previa - t).total_seconds() > 90):
            break
        n, previa = n + 1, t
    return n


def _preparar(lecturas, columnas):
    faltan = [c for c in columnas if c not in lecturas.columns]
    if faltan:
        raise ValueError(f"Faltan columnas: {faltan}")
    d = lecturas[columnas].copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    return d.sort_values("timestamp").reset_index(drop=True)


def evaluar_lecturas(modelo, lecturas, umbral=UMBRAL, persistencia=PERSISTENCIA, regla_min=REGLA_MIN):
    """Estado del detector con las últimas lecturas (al menos 60 minutos).

    `lecturas` necesita timestamp, las 6 señales y COMP. Se calculan las ventanas de 10 minutos,
    una por minuto, con las mismas funciones que el entrenamiento (features.py).
    """
    d = _preparar(lecturas, COLUMNAS_DETECTOR)
    cubiertos = (d["timestamp"].iloc[-1] - d["timestamp"].iloc[0]).total_seconds() / 60
    if cubiertos < MIN_MINUTOS_DETECTOR - 1:
        raise ValueError(f"Hacen falta lecturas de al menos {MIN_MINUTOS_DETECTOR} minutos; cubren {cubiertos:.0f}")
    # features.py calcula una ventana cada 6 lecturas contando desde la primera: alineamos para que la
    # última lectura recibida cierre una ventana
    d = d.iloc[(len(d) - 1) % LECTURAS_POR_MINUTO:].reset_index(drop=True)
    d["segmento"] = (d["timestamp"].diff().dt.total_seconds() > 60).cumsum()   # un hueco > 1 min corta
    d["congelado"] = False
    d["etiqueta"] = "normal"
    v = construir_ventanas(d, VENTANA_MIN).sort_values("timestamp").reset_index(drop=True)
    if v.empty:
        raise ValueError("No hay ventanas completas: faltan lecturas o hay huecos en los últimos minutos")
    p = puntuar(modelo, v, ESPECIFICACION)
    racha = _racha_final(v["timestamp"], p >= umbral)
    minutos_carga = float(v["min_carga_seguida"].iloc[-1])
    alarma_modelo = racha >= persistencia
    alarma_regla = minutos_carga >= regla_min
    return {"instante": str(v["timestamp"].iloc[-1]),
            "probabilidad": float(p[-1]), "umbral": float(umbral),
            "ventanas_seguidas_sobre_umbral": int(racha), "alarma_modelo": bool(alarma_modelo),
            "minutos_en_carga": minutos_carga, "alarma_regla": bool(alarma_regla),
            "alarma": bool(alarma_modelo or alarma_regla)}


def estado_valvula(lecturas):
    """Estado del indicador de la válvula con las lecturas de los últimos 7 días.

    `lecturas` necesita timestamp, COMP y DV_pressure. Si cubren menos de 7 días, el indicador
    puede estar apagado simplemente por falta de datos (campo `dias_cubiertos`).
    """
    d = _preparar(lecturas, COLUMNAS_VALVULA)
    if len(d) < 2:
        raise ValueError("Hacen falta lecturas de los últimos 7 días")
    ciclos = ciclos_carga_dv(d)
    ahora = d["timestamp"].iloc[-1]
    estado = indicador_valvula(ciclos, ahora)
    estado.update({"instante": str(ahora),
                   "dias_cubiertos": round((ahora - d["timestamp"].iloc[0]) / pd.Timedelta("1D"), 2)})
    return estado


def guardar_modelo(modelo, ventanas_det=None):
    """Guarda el modelo en el almacén de BentoML (`bentoml.sklearn.save_model`) y una copia en models/.

    Devuelve la etiqueta de BentoML.
    """
    import bentoml
    ARCHIVO_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(modelo, ARCHIVO_MODELO)
    meta = {"umbral": UMBRAL, "persistencia": PERSISTENCIA, "ventana_min": VENTANA_MIN, "regla_min": REGLA_MIN}
    if ventanas_det is not None:
        meta["ventanas_entrenamiento"] = int((ventanas_det["etiqueta"] != "preaviso").sum())
    return bentoml.sklearn.save_model(NOMBRE_MODELO, modelo, signatures={"predict_proba": {"batchable": False}},
                                      metadata=meta)


def cargar_modelo():
    """Carga el modelo del almacén de BentoML; si no está, lo importa de models/detector_apu.joblib."""
    import bentoml
    try:
        return bentoml.sklearn.load_model(f"{NOMBRE_MODELO}:latest")
    except bentoml.exceptions.NotFound:
        modelo = joblib.load(ARCHIVO_MODELO)
        guardar_modelo(modelo)
        return modelo

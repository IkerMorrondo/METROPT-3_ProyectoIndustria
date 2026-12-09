"""API de BentoML: detector de averías del compresor (MetroPT-3) e indicador de la válvula DV.

Antes de servirla hay que generar el modelo (celda 5.9 del notebook): se guarda en BentoML y en models/.
    bentoml serve service:APU
"""
import bentoml
import pandas as pd
from bentoml.exceptions import InvalidArgument
from pydantic import BaseModel

import detector


class Lectura(BaseModel):
    """Una lectura del compresor (una cada 10 s)."""
    timestamp: str
    TP2: float
    TP3: float
    H1: float
    DV_pressure: float
    Oil_temperature: float
    Motor_current: float
    COMP: int


class LecturaValvula(BaseModel):
    """Lo que necesita el indicador de la válvula."""
    timestamp: str
    COMP: int
    DV_pressure: float


@bentoml.service(name="apu_metropt3", traffic={"timeout": 60})
class APU:
    def __init__(self):
        self.modelo = detector.cargar_modelo()

    @bentoml.api
    def info(self) -> dict:
        """Qué hay cargado y cuántas lecturas necesita cada endpoint."""
        return {"modelo": detector.NOMBRE_MODELO, "umbral": detector.UMBRAL,
                "ventanas_seguidas": detector.PERSISTENCIA, "regla_minutos_en_carga": detector.REGLA_MIN,
                "minutos_minimos_detectar": detector.MIN_MINUTOS_DETECTOR,
                "dias_valvula": 7}

    @bentoml.api
    def detectar(self, lecturas: list[Lectura]) -> dict:
        """Alarma principal (MLP o regla de 30 minutos en carga) con las últimas lecturas (60 minutos o más)."""
        try:
            return detector.evaluar_lecturas(self.modelo, pd.DataFrame([x.model_dump() for x in lecturas]))
        except ValueError as e:
            raise InvalidArgument(str(e))

    @bentoml.api
    def valvula(self, lecturas: list[LecturaValvula]) -> dict:
        """Aviso de mantenimiento de la válvula DV con las lecturas de los últimos 7 días."""
        try:
            return detector.estado_valvula(pd.DataFrame([x.model_dump() for x in lecturas]))
        except ValueError as e:
            raise InvalidArgument(str(e))

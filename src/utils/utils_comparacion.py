"""
Created on 10/12/2026
@author: Eric Medina

Agregación de métricas por folds y ranking de experimentos comparativos.
"""

from collections import Counter
from statistics import mean, stdev

import numpy as np

from models.mod_metricas_clasificacion import DEFINICIONES_METRICAS


def _estadisticas(valores: list[float | None]) -> dict:
    validos = [valor for valor in valores if valor is not None]
    return {
        "valores_folds": valores,
        "media": mean(validos) if validos else None,
        "desviacion_estandar": stdev(validos) if len(validos) > 1 else None,
        "minimo": min(validos, default=None), "maximo": max(validos, default=None), "folds_validos": len(validos),
    }


def agregarMetricas(folds: list[dict], habilitadas: tuple[str, ...], vocabulario: tuple[str, ...]) -> dict:
    agregadas = {}
    for metrica in habilitadas:
        por_fold = [fold.get("metricas", {}).get(metrica, {}) for fold in folds]
        definicion = DEFINICIONES_METRICAS[metrica]
        agregado = {}
        if definicion.escalar:
            agregado.update(_estadisticas([definicion.reducir(valor) for valor in por_fold]))
        if any("por_clase" in valor for valor in por_fold):
            agregado["por_clase"] = {
                clase: _estadisticas([valor.get("por_clase", {}).get(clase) for valor in por_fold])
                for clase in vocabulario
            }
        matrices = [valor["absoluta"] for valor in por_fold if "absoluta" in valor]
        if matrices:
            agregado.update({"absoluta": np.sum(matrices, axis=0).tolist(), "folds_validos": len(matrices)})
        agregadas[metrica] = agregado
    return agregadas


def claveRanking(resultado: dict, metrica: str, campo_id: str = "id_configuracion") -> tuple:
    media = resultado["resultados_agregados"][metrica]["media"]
    orden = -media if DEFINICIONES_METRICAS[metrica].direccion == "maximizar" else media
    return orden, resultado[campo_id]


def ordenarRankingComparativo(resultados: list[dict], metrica: str, campo_id: str) -> list[dict]:
    """Asigna posiciones y registra empates exactos entre candidatos comparables."""
    validos = sorted(
        (resultado for resultado in resultados if resultado["valida_ranking"]),
        key=lambda resultado: claveRanking(resultado, metrica, campo_id),
    )
    medias = Counter(resultado["resultados_agregados"][metrica]["media"] for resultado in validos)
    for posicion, resultado in enumerate(validos, 1):
        media = resultado["resultados_agregados"][metrica]["media"]
        resultado.update(posicion_global=posicion, empate_metrica_seleccion=medias[media] > 1)
    return validos

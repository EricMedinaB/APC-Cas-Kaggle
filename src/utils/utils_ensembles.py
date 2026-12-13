"""
Created on 10/12/2026
@author: Eric Medina

Votación uniforme y diversidad descriptiva sobre predicciones alineadas.
"""

from itertools import combinations, combinations_with_replacement
from statistics import mean

import numpy as np

from src.utils.utils_predicciones import validarProbabilidades


def softVotingUniforme(miembros: list[np.ndarray]) -> np.ndarray:
    """Calcula la media por clase en float64, sin modificar los arrays de entrada."""
    if len(miembros) < 2:
        raise ValueError("El soft voting requiere al menos dos miembros")
    total = np.zeros(miembros[0].shape, dtype=np.float64)
    for miembro in miembros:
        if miembro.shape != total.shape:
            raise ValueError("Las probabilidades de los miembros deben tener las mismas dimensiones")
        validarProbabilidades(miembro)
        total += miembro
    return total / len(miembros)


def matricesDiversidad(
    probabilidades: dict[str, np.ndarray], reales: np.ndarray, vocabulario: tuple[str, ...],
) -> dict:
    """Calcula desacuerdo, Pearson por clase y double-fault sobre todas las filas OOF."""
    ids = list(probabilidades)
    for id_, valores in probabilidades.items():
        if valores.shape != (len(reales), len(vocabulario)) or reales.ndim != 1:
            raise ValueError(f"{id_}: probabilidades y etiquetas sin alinear para el cálculo de diversidad")
        validarProbabilidades(valores)
    clases = {id_: probabilidades[id_].argmax(axis=1) for id_ in ids}
    errores = {id_: predicciones != reales for id_, predicciones in clases.items()}
    tipificadas, constantes = {}, {}
    for id_, valores in probabilidades.items():
        valores = valores.astype(np.float64, copy=False)
        constantes[id_] = np.ptp(valores, axis=0) == 0
        centradas = valores - valores.mean(axis=0)
        escala = np.max(np.abs(centradas), axis=0)
        np.divide(centradas, escala, out=centradas, where=escala != 0)
        norma = np.linalg.norm(centradas, axis=0)
        tipificadas[id_] = np.divide(centradas, norma, out=np.zeros_like(centradas), where=norma != 0)

    n = len(ids)
    desacuerdo = [[None] * n for _ in ids]
    coincidencia = [[None] * n for _ in ids]
    correlacion = [[None] * n for _ in ids]
    correlacion_clases = {clase: [[None] * n for _ in ids] for clase in vocabulario}
    for i, j in combinations_with_replacement(range(n), 2):
        a, b = ids[i], ids[j]
        desacuerdo[i][j] = desacuerdo[j][i] = float(np.mean(clases[a] != clases[b]))
        coincidencia[i][j] = coincidencia[j][i] = float(np.mean(errores[a] & errores[b]))
        coeficientes = np.clip(np.sum(tipificadas[a] * tipificadas[b], axis=0), -1, 1)
        validas = []
        for k, clase in enumerate(vocabulario):
            if not (constantes[a][k] or constantes[b][k]):
                valor = float(coeficientes[k])
                correlacion_clases[clase][i][j] = correlacion_clases[clase][j][i] = valor
                validas.append(valor)
        correlacion[i][j] = correlacion[j][i] = mean(validas) if validas else None
    return {
        "predictores": ids, "desacuerdo": desacuerdo, "coincidencia_errores": coincidencia,
        "correlacion_probabilidades": correlacion, "correlacion_probabilidades_por_clase": correlacion_clases,
    }


def resumirDiversidad(matrices: dict, miembros: tuple[str, ...]) -> dict:
    """Promedia las celdas definidas de los pares no ordenados de miembros distintos."""
    indices = {id_: i for i, id_ in enumerate(matrices["predictores"])}
    pares = list(combinations((indices[id_] for id_ in miembros), 2))
    resumen = {"numero_pares": len(pares)}
    for origen, destino in (
        ("desacuerdo", "desacuerdo_medio"),
        ("correlacion_probabilidades", "correlacion_media"),
        ("coincidencia_errores", "coincidencia_errores_media"),
    ):
        valores = [matrices[origen][i][j] for i, j in pares if matrices[origen][i][j] is not None]
        resumen[destino] = mean(valores) if valores else None
        if origen == "correlacion_probabilidades":
            resumen["pares_correlacion_valida"] = len(valores)
    return resumen

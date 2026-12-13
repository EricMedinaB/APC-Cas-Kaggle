"""Métricas por imagen para el vocabulario canónico de BRISC."""

import numpy as np

from src.utils.utils_brisc import DIAGNOSTICOS
from src.utils.utils_evaluacion import calcularMetricas
from src.utils.utils_predicciones import validarProbabilidades

BMC = "balanced_misclassification_cost"
ESCENARIOS_COSTE = (1, 2, 5, 10)
COSTE_PRINCIPAL = 5
SIN_TUMOR = DIAGNOSTICOS.index("no_tumor")
TUMORES = tuple(i for i, d in enumerate(DIAGNOSTICOS) if d != "no_tumor")
SECUNDARIAS = ("accuracy", "balanced_accuracy", "f1", "precision", "recall", "auroc", "especificidad")
ESCALARES = (BMC, "accuracy", "balanced_accuracy", "f1_macro", "f2_macro", "precision_macro",
             "recall_macro", "auroc_macro", "especificidad_macro", "sensibilidad_tumoral",
             "sensibilidad_tumoral_macro", "especificidad_binaria", "proporcion_no_detectados")


def matrizCostes(penalizacion: int = COSTE_PRINCIPAL) -> np.ndarray:
    costes = np.ones((len(DIAGNOSTICOS), len(DIAGNOSTICOS)), dtype=float)
    np.fill_diagonal(costes, 0)
    costes[list(TUMORES), SIN_TUMOR] = penalizacion
    return costes


def calcularBMC(matriz, costes=None, vocabulario=DIAGNOSTICOS) -> dict:
    """Promedia los costes por clase real. Los grupos sin alguna clase no tienen BMC comparable."""
    if tuple(vocabulario) != DIAGNOSTICOS:
        raise ValueError(f"BMC requiere el vocabulario y orden {DIAGNOSTICOS}")
    matriz = np.asarray(matriz)
    costes = matrizCostes() if costes is None else np.asarray(costes, dtype=float)
    forma = (len(DIAGNOSTICOS),) * 2
    if (costes.shape != forma or not np.isfinite(costes).all()
            or (costes < 0).any() or np.any(costes.diagonal() != 0)):
        raise ValueError("Matriz de costes BMC inválida: se requieren costes finitos, no negativos y diagonal cero")
    if matriz.shape != forma or matriz.dtype.kind not in "iu" or (matriz < 0).any():
        raise ValueError("La matriz de confusión debe contener recuentos enteros no negativos")
    reales = matriz.sum(axis=1)
    if np.any(reales == 0):
        ausentes = [d for d, n in zip(DIAGNOSTICOS, reales, strict=True) if n == 0]
        raise ValueError(f"BMC indefinida: faltan clases reales {ausentes}")
    por_celda = costes * matriz / reales[:, None]
    return {
        "valor": float(por_celda.sum() / len(DIAGNOSTICOS)),
        "por_clase": dict(zip(DIAGNOSTICOS, por_celda.sum(axis=1).tolist(), strict=True)),
        "contribuciones": (por_celda / len(DIAGNOSTICOS)).tolist(),
    }


def matrizConfusionBRISC(reales, predichas) -> np.ndarray:
    reales, predichas = np.asarray(reales), np.asarray(predichas)
    if (reales.shape != predichas.shape or reales.ndim != 1
            or any(a.dtype.kind not in "iu" or (a < 0).any() or (a >= len(DIAGNOSTICOS)).any()
                   for a in (reales, predichas))):
        raise ValueError("Etiquetas desconocidas o dimensiones incompatibles con el vocabulario BRISC")
    return np.bincount(reales.astype(int) * len(DIAGNOSTICOS) + predichas.astype(int),
                       minlength=len(DIAGNOSTICOS) ** 2).reshape(len(DIAGNOSTICOS), -1)


def _deteccionTumoral(matriz, normalizada) -> dict:
    no_detectados = matriz[list(TUMORES), SIN_TUMOR]
    n_tumores = int(matriz[list(TUMORES)].sum())
    n_no_detectados = int(no_detectados.sum())
    falsas_alarmas = int(matriz[SIN_TUMOR, list(TUMORES)].sum())
    verdaderos_negativos = int(matriz[SIN_TUMOR, SIN_TUMOR])
    n_sanos = verdaderos_negativos + falsas_alarmas
    binarias = np.array([[verdaderos_negativos, falsas_alarmas], [n_no_detectados, n_tumores - n_no_detectados]])
    return {
        "sensibilidad_tumoral": 1 - n_no_detectados / n_tumores,
        "sensibilidad_tumoral_macro": float(np.mean(1 - normalizada[list(TUMORES), SIN_TUMOR])),
        "especificidad_binaria": verdaderos_negativos / n_sanos,
        "tumores_no_detectados": n_no_detectados,
        "proporcion_no_detectados": n_no_detectados / n_tumores,
        "falsas_alarmas_tumorales": falsas_alarmas,
        "proporcion_falsas_alarmas": falsas_alarmas / n_sanos,
        "por_tipo_tumoral": {
            DIAGNOSTICOS[i]: {
                "sensibilidad_deteccion": float(1 - normalizada[i, SIN_TUMOR]),
                "tumores_no_detectados": int(matriz[i, SIN_TUMOR]),
                "proporcion_no_detectados": float(normalizada[i, SIN_TUMOR]),
            }
            for i in TUMORES
        },
        "matriz_binaria": {"vocabulario": ["no_tumor", "tumor"], "absoluta": binarias.tolist(),
                           "normalizada": (binarias / binarias.sum(axis=1, keepdims=True)).tolist()},
    }


def evaluarBRISC(reales, predichas, probabilidades, *, curvas: bool = False) -> dict:
    matriz = matrizConfusionBRISC(reales, predichas)
    exposicion = calcularBMC(matriz)
    if probabilidades.shape != (len(reales), len(DIAGNOSTICOS)):
        raise ValueError("Las probabilidades deben respetar el vocabulario canónico")
    validarProbabilidades(probabilidades)
    secundarias = calcularMetricas(reales, predichas, probabilidades, DIAGNOSTICOS, SECUNDARIAS,
                                   guardar_curvas=curvas)
    soportes = matriz.sum(axis=1)
    normalizada = matriz / soportes[:, None]
    diagonal = matriz.diagonal()
    # F2 = 5TP / (4 * positivos reales + positivos predichos).
    f2 = 5 * diagonal / (4 * soportes + matriz.sum(axis=0))
    tumoral = _deteccionTumoral(matriz, normalizada)
    return {
        BMC: exposicion["valor"], "coste_por_clase": exposicion["por_clase"],
        "contribuciones_coste": exposicion["contribuciones"],
        "matriz_confusion": {"absoluta": matriz.tolist(), "normalizada": normalizada.tolist()},
        **{m: secundarias[m]["valor"] for m in ("accuracy", "balanced_accuracy")},
        **{m + "_macro": secundarias[m]["macro"] for m in SECUNDARIAS[2:]},
        "f2_macro": float(f2.mean()),
        "por_clase": {m: secundarias[m]["por_clase"] for m in SECUNDARIAS[2:]},
        "motivos_indefinicion": {m: secundarias[m]["motivos_indefinicion"] for m in SECUNDARIAS[2:]},
        **tumoral,
        **({"curvas_roc": secundarias["auroc"]["curvas"]} if curvas else {}),
    }

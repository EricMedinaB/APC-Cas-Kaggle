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


def _cociente(numerador, denominador):
    return float(numerador / denominador) if denominador else None


def _macro(valores):
    return float(np.mean(valores)) if all(v is not None for v in valores) else None


def _normalizar(matriz):
    return [[_cociente(v, sum(fila)) for v in fila] for fila in matriz]


def _deteccionTumoral(matriz, normalizada) -> dict:
    no_detectados = matriz[list(TUMORES), SIN_TUMOR]
    n_tumores = int(matriz[list(TUMORES)].sum())
    n_no_detectados = int(no_detectados.sum())
    falsas_alarmas = int(matriz[SIN_TUMOR, list(TUMORES)].sum())
    verdaderos_negativos = int(matriz[SIN_TUMOR, SIN_TUMOR])
    n_sanos = verdaderos_negativos + falsas_alarmas
    detectados = n_tumores - n_no_detectados
    binarias = np.array([[verdaderos_negativos, falsas_alarmas], [n_no_detectados, detectados]])
    por_tipo = {
        DIAGNOSTICOS[i]: {
            "sensibilidad_deteccion": None if normalizada[i][SIN_TUMOR] is None else 1 - normalizada[i][SIN_TUMOR],
            "soporte": int(matriz[i].sum()),
            "tumores_no_detectados": int(matriz[i, SIN_TUMOR]),
            "proporcion_no_detectados": normalizada[i][SIN_TUMOR],
        }
        for i in TUMORES
    }
    sensibilidad = 1 - n_no_detectados / n_tumores if n_tumores else None
    especificidad = _cociente(verdaderos_negativos, n_sanos)
    return {
        "sensibilidad_tumoral": sensibilidad,
        "sensibilidad_tumoral_macro": _macro([v["sensibilidad_deteccion"] for v in por_tipo.values()]),
        "especificidad_binaria": especificidad,
        "precision_binaria": _cociente(detectados, detectados + falsas_alarmas),
        "f1_binario": _cociente(2 * detectados, 2 * detectados + falsas_alarmas + n_no_detectados),
        "balanced_accuracy_binaria": _macro([sensibilidad, especificidad]),
        "tumores_no_detectados": n_no_detectados,
        "proporcion_no_detectados": _cociente(n_no_detectados, n_tumores),
        "falsas_alarmas_tumorales": falsas_alarmas,
        "proporcion_falsas_alarmas": _cociente(falsas_alarmas, n_sanos),
        "por_tipo_tumoral": por_tipo,
        "matriz_binaria": {"vocabulario": ["no_tumor", "tumor"], "absoluta": binarias.tolist(),
                           "normalizada": _normalizar(binarias)},
    }


def _precisionRecall(resultado, soporte, total):
    """Emplea AP por escalones, con positivos y negativos para la discriminación."""
    curvas, valores = {}, {}
    for clase, n in soporte.items():
        curva = resultado["curvas"][clase] if 0 < n < total else None
        curvas[clase] = curva
        valores[clase] = None if curva is None else curva["average_precision"]
    return curvas, valores


def evaluarBRISC(reales, predichas, probabilidades, *, curvas: bool = False, evaluacion_final: bool = False, permitir_incompleto: bool = False) -> dict:
    """Evalúa con el vocabulario canónico. Solo los subgrupos permiten clases ausentes."""
    matriz = matrizConfusionBRISC(reales, predichas)
    if probabilidades.shape != (len(reales), len(DIAGNOSTICOS)):
        raise ValueError("Las probabilidades deben respetar el vocabulario canónico")
    if len(reales):
        validarProbabilidades(probabilidades)
    soportes = matriz.sum(axis=1)
    completa = bool(np.all(soportes))
    exposicion = calcularBMC(matriz) if completa or not permitir_incompleto else {
        "valor": None,
        "por_clase": {d: _cociente((matriz[i] * c).sum(), soportes[i])
                      for i, (d, c) in enumerate(zip(DIAGNOSTICOS, matrizCostes(), strict=True))},
        "contribuciones": None,
    }
    finales = evaluacion_final or permitir_incompleto
    secundarias = calcularMetricas(reales, predichas, probabilidades, DIAGNOSTICOS,
                                   SECUNDARIAS + (("auprc",) if finales else ()),
                                   guardar_curvas=curvas or finales, matriz_confusion=matriz)
    normalizada = _normalizar(matriz)
    diagonal = matriz.diagonal()
    positivas = matriz.sum(axis=0)
    f2 = [_cociente(5 * tp, 4 * n + p) for tp, n, p in zip(diagonal, soportes, positivas, strict=True)]
    tumoral = _deteccionTumoral(matriz, normalizada)
    resultado = {
        BMC: exposicion["valor"], "coste_por_clase": exposicion["por_clase"],
        "contribuciones_coste": exposicion["contribuciones"],
        "matriz_confusion": {"absoluta": matriz.tolist(), "normalizada": normalizada},
        **{m: secundarias[m]["valor"] for m in ("accuracy", "balanced_accuracy")},
        **{m + "_macro": secundarias[m]["macro"] for m in SECUNDARIAS[2:]},
        "f2_macro": _macro(f2),
        "por_clase": {m: secundarias[m]["por_clase"] for m in SECUNDARIAS[2:]},
        "motivos_indefinicion": {m: secundarias[m]["motivos_indefinicion"] for m in SECUNDARIAS[2:]},
        **tumoral,
        **({"curvas_roc": secundarias["auroc"]["curvas"]} if curvas or finales else {}),
    }
    if finales:
        soporte = dict(zip(DIAGNOSTICOS, soportes.tolist(), strict=True))
        pr, ap = _precisionRecall(secundarias["auprc"], soporte, len(reales))
        p_tumor = 1 - probabilidades[:, SIN_TUMOR]
        binaria = np.asarray(tumoral["matriz_binaria"]["absoluta"])
        roc_pr = calcularMetricas((reales != SIN_TUMOR).astype(int), (predichas != SIN_TUMOR).astype(int),
                                  np.column_stack((1 - p_tumor, p_tumor)), ("no_tumor", "tumor"),
                                  ("auroc", "auprc"), matriz_confusion=binaria)
        pr_b, ap_b = _precisionRecall(roc_pr["auprc"], {"tumor": binaria[1].sum()}, len(reales))
        resultado.update(n=len(reales), aciertos=int(diagonal.sum()), errores=len(reales) - int(diagonal.sum()),
                         soporte=soporte, curvas_pr=pr, average_precision_macro=_macro(list(ap.values())),
                         curva_roc_binaria=roc_pr["auroc"]["curvas"]["tumor"], curva_pr_binaria=pr_b["tumor"],
                         auroc_binario=roc_pr["auroc"]["por_clase"]["tumor"], average_precision_binaria=ap_b["tumor"])
        resultado["por_clase"].update(average_precision=ap, f2=dict(zip(DIAGNOSTICOS, f2, strict=True)))
    return resultado

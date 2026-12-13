"""
Created on 04/12/2026
@author: Eric Medina

Métricas y gráficos de evaluación sobre unidades de predicción.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    auc, average_precision_score, matthews_corrcoef, mean_absolute_error,
    mean_squared_error, median_absolute_error, precision_recall_curve, r2_score, roc_curve,
)

from models.mod_metricas_clasificacion import DEFINICIONES_METRICAS
from src.utils.utils_predicciones import validarProbabilidades

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


NOMBRES_METRICAS = {clave: metrica.nombre for clave, metrica in DEFINICIONES_METRICAS.items()}
MIN_PROBABILIDAD_NLL = 1e-15
MIN_PACIENTES_ORIENTATIVO = 5
DEFINICIONES_PR = {
    "auprc": "Integración trapezoidal de la curva Precision–Recall",
    "average_precision": "Suma de precisión ponderada por los incrementos de sensibilidad (Average Precision)",
}


def _division(numerador: float, denominador: float) -> float | None:
    return float(numerador / denominador) if denominador else None


def _porClase(valores: dict, motivos: dict, *, macro: bool = True) -> dict:
    resultado = {"por_clase": valores, "motivos_indefinicion": motivos}
    if macro:
        resultado["macro"] = None if motivos else float(np.mean(list(valores.values())))
        if motivos:
            resultado["motivo_macro"] = "Al menos una clase del vocabulario tiene un resultado indefinido."
    return resultado


def _curvas(
    reales: np.ndarray, probabilidades: np.ndarray, vocabulario: tuple[str, ...],
    cuentas: list[tuple], metricas: set[str], pesos: np.ndarray | None, guardar_curvas: bool,
) -> dict[str, dict]:
    if not metricas:
        return {}
    valores = {metrica: {} for metrica in metricas}
    motivos = {metrica: {} for metrica in metricas}
    curvas = {metrica: {} for metrica in metricas - {"average_precision"}}
    for indice, clase in enumerate(vocabulario):
        binaria = reales == indice
        scores = probabilidades[:, indice]
        tp, fp, fn, tn = cuentas[indice]
        for metrica in metricas:
            motivo = None
            if tp + fn == 0:
                motivo = "No hay positivos reales."
            elif metrica == "auroc" and tn + fp == 0:
                motivo = "No hay negativos reales."
            if motivo:
                motivos[metrica][clase] = motivo
                valores[metrica][clase] = None
                if metrica in curvas:
                    curvas[metrica][clase] = None
                continue
            if metrica == "average_precision":
                valores[metrica][clase] = float(average_precision_score(binaria, scores, sample_weight=pesos))
                continue
            sensibilidad = tp / (tp + fn)
            if metrica == "auroc":
                x, y, umbrales = roc_curve(binaria, scores, sample_weight=pesos, drop_intermediate=not guardar_curvas)
                referencia = "diagonal"
                punto = [fp / (tn + fp), sensibilidad]
            else:
                y, x, umbrales = precision_recall_curve(binaria, scores, sample_weight=pesos)
                referencia = (tp + fn) / (tp + fn + fp + tn)
                punto = [sensibilidad, tp / (tp + fp)] if tp + fp else None
            valores[metrica][clase] = float(auc(x, y))
            if guardar_curvas:
                curvas[metrica][clase] = {
                    "x": x.tolist(), "y": y.tolist(),
                    "umbrales": [float(u) if np.isfinite(u) else None for u in umbrales],
                    "referencia": referencia, "punto_operativo": punto,
                    "puntuaciones_constantes": bool(np.all(scores == scores[0])),
                    **({"average_precision": float(-np.dot(np.diff(x), y[:-1]))} if metrica == "auprc" else {}),
                }
    resultados = {m: _porClase(valores[m], motivos[m]) for m in metricas}
    for metrica in metricas & DEFINICIONES_PR.keys():
        resultados[metrica]["definicion"] = DEFINICIONES_PR[metrica]
    for metrica, por_clase in curvas.items():
        if guardar_curvas:
            resultados[metrica].update({
                "curvas": por_clase,
                "ejes": ["tasa_falsos_positivos", "sensibilidad"] if metrica == "auroc" else ["sensibilidad", "precision"],
            })
    return resultados


def _pesosValidos(pesos: np.ndarray | None, forma: tuple[int, ...]) -> np.ndarray | None:
    if pesos is None:
        return None
    pesos = np.asarray(pesos, dtype=float)
    if pesos.shape != forma or not np.isfinite(pesos).all() or (pesos <= 0).any():
        raise ValueError("Se requiere un peso finito y positivo por observación")
    return pesos


def calcularMetricas(
    reales: np.ndarray, predicciones: np.ndarray, probabilidades: np.ndarray,
    vocabulario: tuple[str, ...], habilitadas: tuple[str, ...], *,
    pesos: np.ndarray | None = None, guardar_curvas: bool = True,
) -> dict[str, dict]:
    """Calcula únicamente las métricas pedidas, con índices alineados al vocabulario."""
    solicitadas = set(habilitadas)
    if desconocidas := solicitadas - NOMBRES_METRICAS.keys():
        raise ValueError(f"Métricas desconocidas: {sorted(desconocidas)}")
    if not solicitadas:
        return {}
    clases = len(vocabulario)
    if (
        not clases or len(set(vocabulario)) != clases or reales.ndim != 1 or not len(reales)
        or predicciones.shape != reales.shape or probabilidades.shape != (len(reales), clases)
        or any(array.dtype.kind not in "iu" or (array < 0).any() or (array >= clases).any()
               for array in (reales, predicciones))
    ):
        raise ValueError("Dimensiones o índices incompatibles con el vocabulario de evaluación")
    pesos = _pesosValidos(pesos, reales.shape)
    indices = reales.astype(np.intp, copy=False) * clases + predicciones.astype(np.intp, copy=False)
    matriz = np.bincount(indices, weights=pesos, minlength=clases**2).reshape(clases, clases)
    poblacion = matriz.sum()
    cuentas = []
    for indice in range(clases):
        negativas = np.arange(clases) != indice
        cuentas.append((matriz[indice, indice], matriz[negativas, indice].sum(),
                        matriz[indice, negativas].sum(), matriz[np.ix_(negativas, negativas)].sum()))

    resultados = {}
    if "accuracy" in solicitadas:
        resultados["accuracy"] = {"valor": float(matriz.trace() / poblacion)}
    if "mcc" in solicitadas:
        degenerado = (
            np.count_nonzero(matriz.sum(axis=0)) < 2 or np.count_nonzero(matriz.sum(axis=1)) < 2
        )
        resultados["mcc"] = {
            "valor": 0.0 if degenerado else float(matthews_corrcoef(reales, predicciones, sample_weight=pesos)),
        }
        if degenerado:
            resultados["mcc"]["convencion"] = "Denominador cero. Se usa 0 según la convención de scikit-learn."
    if "matriz_confusion" in solicitadas:
        filas = matriz.sum(axis=1)
        resultados["matriz_confusion"] = {
            "absoluta": matriz.tolist(),
            "normalizada": [[_division(celda, total) for celda in fila] for fila, total in zip(matriz, filas, strict=True)],
            "normalizacion": "por_clase_real",
            "motivos_indefinicion": {clase: "No hay muestras reales." for clase, total in zip(vocabulario, filas, strict=True) if not total},
        }

    cocientes = {m for m in ("precision", "recall", "especificidad", "f1", "vpn") if m in solicitadas}
    if "balanced_accuracy" in solicitadas:
        cocientes.add("recall")
    for metrica in sorted(cocientes):
        valores, motivos = {}, {}
        for clase, (tp, fp, fn, tn) in zip(vocabulario, cuentas, strict=True):
            numerador, denominador, motivo = {
                "precision": (tp, tp + fp, "No hay predicciones positivas."),
                "recall": (tp, tp + fn, "No hay positivos reales."),
                "especificidad": (tn, tn + fp, "No hay negativos reales."),
                "f1": (2 * tp, 2 * tp + fp + fn, "No hay positivos reales ni predichos."),
                "vpn": (tn, tn + fn, "No hay predicciones negativas."),
            }[metrica]
            valores[clase] = _division(numerador, denominador)
            if not denominador:
                motivos[clase] = motivo
        resultado = _porClase(valores, motivos, macro=metrica != "vpn")
        if metrica in solicitadas:
            resultados[metrica] = resultado
        if metrica == "recall" and "balanced_accuracy" in solicitadas:
            resultados["balanced_accuracy"] = {"valor": resultado["macro"]}
            if motivos:
                resultados["balanced_accuracy"]["motivos_indefinicion"] = motivos
    resultados.update(_curvas(
        reales, probabilidades, vocabulario, cuentas, solicitadas & {"auroc", "auprc", "average_precision"},
        pesos, guardar_curvas,
    ))
    resultados.update(calcularMetricasProbabilisticas(reales, probabilidades, solicitadas, pesos=pesos))
    return {metrica: resultados[metrica] for metrica in habilitadas}


def calcularMetricasProbabilisticas(
    reales: np.ndarray, probabilidades: np.ndarray, habilitadas: set[str], *, pesos: np.ndarray | None = None,
) -> dict[str, dict]:
    """Brier multiclase en [0, 2] y NLL con piso de 1e-15 solo en el logaritmo."""
    if not habilitadas & {"brier_score", "nll"}:
        return {}
    validarProbabilidades(probabilidades)
    if (
        reales.shape != (len(probabilidades),) or reales.dtype.kind not in "iu"
        or (reales < 0).any() or (reales >= probabilidades.shape[1]).any()
    ):
        raise ValueError("Índices de etiquetas incompatibles con las probabilidades")
    filas = np.arange(len(reales))
    resultados = {}
    if "brier_score" in habilitadas:
        residuos = probabilidades.astype(np.float64, copy=True)
        residuos[filas, reales] -= 1
        resultados["brier_score"] = {"valor": float(np.average(np.sum(residuos**2, axis=1), weights=pesos))}
    if "nll" in habilitadas:
        verdaderas = probabilidades[filas, reales].astype(np.float64)
        resultados["nll"] = {"valor": float(-np.average(np.log(np.maximum(verdaderas, MIN_PROBABILIDAD_NLL)), weights=pesos))}
    return resultados


def arraysPredicciones(
    vocabulario: tuple[str, ...], nombres: list[str], rutas_modelos: list, logits: list,
    originales: list, finales: list, predicciones: list,
) -> dict[str, np.ndarray]:
    """Construye las matrices del NPZ de predicciones v1, con un eje de modelos."""
    return {
        "rutas_imagenes_modelos": np.asarray(rutas_modelos),
        "vocabulario": np.asarray(vocabulario),
        "nombres_modelos": np.asarray(nombres),
        "logits_disponibles": np.asarray([salida is not None for salida in logits]),
        "logits": np.stack([
            np.full(probs.shape, np.nan) if salida is None else salida
            for salida, probs in zip(logits, originales, strict=True)
        ]),
        "probabilidades_originales": np.stack(originales),
        "probabilidades_finales": np.stack(finales),
        "predicciones": np.stack(predicciones),
    }


def coloresModelos(nombres: list[str]) -> dict[str, tuple]:
    from matplotlib import colormaps
    paleta = colormaps["tab10"].colors if len(nombres) <= 10 else colormaps["tab20"].colors
    if len(nombres) > len(paleta):
        paleta = colormaps["hsv"](np.arange(len(nombres)) / len(nombres))
    return dict(zip(nombres, paleta))


def _guardarFigura(figura: Figure, ruta: Path, mostrar: bool) -> str:
    import matplotlib.pyplot as plt
    try:
        figura.savefig(ruta, dpi=150, bbox_inches="tight")
        if mostrar:
            plt.show()
    finally:
        plt.close(figura)
    return ruta.name


def graficarHistorialPerdidas(
    historial: list[dict], epoca_seleccionada: int, motivo_parada: str, ruta: Path, mostrar: bool,
) -> str:
    """Representa las pérdidas registradas y distingue selección y parada."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    registros = sorted(historial, key=lambda fila: fila["epoca"])
    epocas = [fila["epoca"] for fila in registros]
    if epoca_seleccionada not in epocas:
        raise ValueError("La época seleccionada debe figurar en el historial")
    train = [fila["perdida_train"] for fila in registros]
    validacion = [fila.get("perdida_validacion") for fila in registros]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura = plt.figure(figsize=(8, 4.5)) if mostrar else Figure(figsize=(8, 4.5))
    try:
        eje = figura.subplots()
        eje.plot(epocas, train, color="tab:blue", marker="o", markersize=3, label="Entrenamiento")
        if any(valor is not None for valor in validacion):
            eje.plot(epocas, validacion, color="tab:orange", marker="s", markersize=3, label="Validación")
        eje.axvline(epoca_seleccionada, color="tab:green", linestyle="--", label=f"Checkpoint · época {epoca_seleccionada}")
        if motivo_parada == "early_stopping" and epocas[-1] != epoca_seleccionada:
            eje.axvline(epocas[-1], color="0.35", linestyle=":", label=f"Parada anticipada · época {epocas[-1]}")
        eje.set(title="Historial de pérdidas", xlabel="Época", ylabel="Pérdida")
        if len(epocas) == 1:
            eje.set_xticks(epocas)
        else:
            eje.xaxis.set_major_locator(MaxNLocator(integer=True))
        eje.grid(axis="y", alpha=0.25)
        eje.legend()
    except Exception:
        plt.close(figura)
        raise
    return _guardarFigura(figura, ruta, mostrar)


def _barras(
    etiquetas: list[str], series: dict[str, list[float | None]], colores: dict[str, tuple],
    titulo: str, *, minimo: float = 0, autoescala: bool = False, unidad: str | None = None,
    intervalos: dict | None = None, limitadas: dict | None = None, eje: Axes | None = None,
) -> Figure:
    import matplotlib.pyplot as plt
    ancho_figura = min(24, max(7, len(etiquetas) * 1.15))
    if eje is None:
        _, eje = plt.subplots(figsize=(ancho_figura, 4.8))
    posiciones = np.arange(len(etiquetas))
    ancho = 0.8 / len(series)
    for i, (modelo, valores) in enumerate(series.items()):
        x = posiciones + (i - (len(series) - 1) / 2) * ancho
        alturas = [valor if valor is not None else np.nan for valor in valores]
        eje.bar(x, alturas, width=ancho, color=colores[modelo], label=modelo)
        limites = (intervalos or {}).get(modelo, [None] * len(valores))
        marcas = (limitadas or {}).get(modelo, [False] * len(valores))
        for posicion, valor, limites_ic, marca in zip(x, valores, limites, marcas, strict=True):
            if limites_ic is not None:
                eje.vlines(posicion, *limites_ic, color="black", linewidth=1.2)
                eje.hlines(limites_ic, posicion - ancho / 8, posicion + ancho / 8, color="black", linewidth=1)
            etiqueta = "N/D" if valor is None else f"{valor:.3g}" + ("†" if marca else "")
            altura = max(valor or 0, limites_ic[1]) if limites_ic else valor or 0
            eje.annotate(etiqueta, (posicion, altura), xytext=(0, 4), textcoords="offset points",
                         ha="center", color=colores[modelo] if valor is None or valor == 0 else "black", fontsize=8)
    if limitadas and any(any(marcas) for marcas in limitadas.values()):
        titulo += "\n† Consultar soporte o resultados triviales en el JSON"
    if intervalos and any(limites is not None for datos in intervalos.values() for limites in datos):
        titulo += "\nSegmentos negros: intervalos percentiles"
    eje.set(title=titulo, ylabel=unidad)
    if autoescala:
        eje.axhline(0, color="grey", linewidth=0.8)
    else:
        eje.set_ylim(minimo, 1.12)
    eje.set_xticks(posiciones, etiquetas, rotation=25, ha="right")
    eje.set_xlim(-0.5, len(etiquetas) - 0.5)
    eje.set_axisbelow(True)
    eje.grid(axis="y", alpha=0.25)
    eje.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return eje.figure


def _graficoCurva(
    metrica: str, clase: str, modelos: dict[str, dict], colores: dict[str, tuple],
    metodos_decision: dict[str, str], *, soporte: dict | None = None, modalidad: str = "imagen",
) -> Figure:
    import matplotlib.pyplot as plt
    figura, eje = plt.subplots(figsize=(7, 5))
    referencia = None
    for modelo, resultados in modelos.items():
        curva = resultados["curvas"][clase]
        valor = resultados["por_clase"][clase]
        if curva is None:
            motivo = resultados.get("motivos_indefinicion", {}).get(clase, "sin estimación")
            eje.plot([], [], color=colores[modelo], label=f"{modelo} · N/D ({motivo})")
            continue
        referencia = curva["referencia"]
        area = f"AUROC {valor:.3f}" if metrica == "auroc" else (
            f"AP {curva['average_precision']:.3f} · área trapezoidal {valor:.3f}"
        )
        constante = " · puntuación constante" if curva.get("puntuaciones_constantes") else ""
        eje.plot(curva["x"], curva["y"], color=colores[modelo], label=f"{modelo} · {area}{constante}")
        if curva["punto_operativo"] is not None:
            regla = {"threshold_binario": "umbral binario", "argmax": "argmax"}.get(
                metodos_decision.get(modelo, ""), "regla efectiva",
            )
            eje.scatter(
                *curva["punto_operativo"], color=colores[modelo], marker="o", zorder=3,
                label=f"{modelo} · punto operativo ({regla})",
            )
    if metrica == "auroc":
        eje.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Azar")
        eje.set(xlabel="Tasa de falsos positivos", ylabel="Sensibilidad")
    else:
        if referencia is not None:
            eje.axhline(referencia, color="grey", linestyle="--", label=f"Prevalencia {referencia:.3f}")
        eje.set(xlabel="Sensibilidad", ylabel="Precisión")
    titulo = f"{NOMBRES_METRICAS[metrica]} · {clase} ({modalidad.replace('_', ' ')})"
    if soporte:
        pos, neg = soporte["positivos_reales"], soporte["negativos_reales"]
        titulo += (f"\nPositivos: {pos['imagenes']} imágenes / {pos['pacientes']} pacientes"
                   f" · Negativos: {neg['imagenes']} / {neg['pacientes']}")
    eje.set(title=titulo, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    eje.grid(alpha=0.25)
    eje.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return figura


def _mapaConfusion(eje: Axes, matriz: list[list], vocabulario: tuple[str, ...], normalizada: bool,
                   modalidad: str = "imagen") -> None:
    datos = np.asarray(matriz, dtype=float)
    presentado = np.ma.masked_invalid(datos)
    maximo = 1 if normalizada else max(1, datos.max())
    mapa = eje.imshow(presentado, cmap="Blues", vmin=0, vmax=maximo)
    mapa.cmap.set_bad("lightgrey")
    eje.figure.colorbar(mapa, ax=eje, fraction=0.046)
    eje.set_xticks(range(len(vocabulario)), vocabulario, rotation=30, ha="right")
    eje.set_yticks(range(len(vocabulario)), vocabulario)
    unidad = {"imagen_ponderada_paciente": "Peso acumulado equivalente a pacientes",
              "paciente_agregado": "Recuento de pacientes"}.get(modalidad, "Recuento de imágenes")
    eje.set(xlabel="Clase predicha", ylabel="Clase real", title="Proporción por clase real" if normalizada else unidad)
    for (fila, columna), valor in np.ndenumerate(datos):
        decimales = 2 if normalizada else 3 if modalidad == "imagen_ponderada_paciente" else 0
        texto = "N/D" if np.isnan(valor) else f"{valor:.{decimales}f}"
        eje.text(columna, fila, texto, ha="center", va="center", color="white" if valor > maximo * 0.6 else "black")


def graficarMetrica(
    metrica: str, modelos: dict[str, dict], vocabulario: tuple[str, ...],
    colores: dict[str, tuple], directorio: Path, mostrar: bool,
    *, metodos_decision: dict[str, str] | None = None, soporte: dict | None = None,
    modalidad: str = "imagen", intervalos: dict | None = None,
) -> list[str]:
    """Representa todos los resultados publicados por una métrica."""
    import matplotlib.pyplot as plt
    directorio.mkdir(parents=True, exist_ok=True)
    if metrica == "matriz_confusion":
        rutas = []
        for modelo, resultados in modelos.items():
            lado = min(13, max(4.5, len(vocabulario) * 0.65))
            figura, ejes = plt.subplots(1, 2, figsize=(2 * lado, lado), layout="constrained")
            figura.suptitle(modelo, color=colores[modelo])
            _mapaConfusion(ejes[0], resultados["absoluta"], vocabulario, False, modalidad)
            _mapaConfusion(ejes[1], resultados["normalizada"], vocabulario, True, modalidad)
            rutas.append(_guardarFigura(figura, directorio / f"{metrica}_{modelo}.png", mostrar))
        return rutas
    primero = next(iter(modelos.values()))
    if "por_clase" in primero:
        etiquetas = [f"{c}\n{soporte[c]['positivos_reales']['pacientes']} pac." if soporte else c for c in vocabulario]
        componentes = [("por_clase", c) for c in vocabulario]
        series = {modelo: [r["por_clase"][c] for c in vocabulario] for modelo, r in modelos.items()}
        if "macro" in primero:
            etiquetas.append("Macro (clases)")
            componentes.append("macro")
            for modelo, valores in series.items():
                valores.append(modelos[modelo]["macro"])
    else:
        etiquetas = [NOMBRES_METRICAS[metrica]]
        componentes = ["valor"]
        series = {modelo: [r["valor"]] for modelo, r in modelos.items()}
    limites, marcas = {}, {}
    for modelo, resultados in modelos.items():
        intervalos_modelo = (intervalos or {}).get(modelo, {})
        limites[modelo] = [_limitesComponente(intervalos_modelo, c) for c in componentes]
        limitadas = resultados.get("advertencias_soporte", {}) | resultados.get("advertencias_resultado_trivial", {})
        marcas[modelo] = [c[1] in limitadas if isinstance(c, tuple) else bool(limitadas or resultados.get("convencion"))
                          for c in componentes]
    rutas = []
    pagina = 12
    for comienzo in range(0, len(etiquetas), pagina):
        filas = slice(comienzo, comienzo + pagina)
        por_pagina = {m: valores[filas] for m, valores in series.items()}
        if not any(v is not None for valores in por_pagina.values() for v in valores):
            continue
        titulo = f"{NOMBRES_METRICAS[metrica]} · {modalidad.replace('_', ' ')}"
        sufijo = f"_pagina_{comienzo // pagina + 1}" if len(etiquetas) > pagina else ""
        figura = _barras(
            etiquetas[filas], por_pagina, colores, titulo,
            minimo=-1 if metrica == "mcc" else 0, autoescala=DEFINICIONES_METRICAS[metrica].direccion == "minimizar",
            intervalos={m: valores[filas] for m, valores in limites.items()},
            limitadas={m: valores[filas] for m, valores in marcas.items()},
        )
        rutas.append(_guardarFigura(figura, directorio / f"{metrica}{sufijo}.png", mostrar))
    if "curvas" in primero:
        for indice, clase in enumerate(vocabulario):
            if not any(r["curvas"][clase] is not None for r in modelos.values()):
                continue
            figura = _graficoCurva(
                metrica, clase, modelos, colores, metodos_decision or {},
                soporte=(soporte or {}).get(clase), modalidad=modalidad,
            )
            rutas.append(_guardarFigura(figura, directorio / f"{metrica}_clase_{indice}.png", mostrar))
    return rutas


def _limitesComponente(intervalos: dict, componente: str | tuple) -> list[float] | None:
    if isinstance(componente, tuple):
        return intervalos.get(componente[0], {}).get(componente[1], {}).get("limites")
    return intervalos.get(componente, {}).get("limites")


def graficarComparativaGeneral(
    metricas: dict[str, dict[str, dict]], colores: dict[str, tuple], directorio: Path, mostrar: bool,
    *, modalidad: str = "imagen", intervalos: dict | None = None,
) -> str | None:
    import matplotlib.pyplot as plt
    paneles = {}
    for metrica, resultados in metricas.items():
        primero = next(iter(resultados.values()))
        campo = "valor" if "valor" in primero else "macro"
        if campo not in primero:
            continue
        grupo = {"mcc": "MCC (−1 a 1)", "brier_score": "Brier (0 a 2)", "nll": "NLL (≥ 0)"}.get(metrica, "Métricas (0 a 1)")
        paneles.setdefault(grupo, []).append((metrica, campo, resultados))
    if not paneles:
        return None
    figura, ejes = plt.subplots(len(paneles), 1, figsize=(11, 3.8 * len(paneles)), squeeze=False, layout="constrained")
    figura.suptitle(f"Comparativa general · {modalidad.replace('_', ' ')}")
    for (grupo, filas), eje in zip(paneles.items(), ejes[:, 0], strict=True):
        etiquetas, series = [], {modelo: [] for modelo in colores}
        limites = {modelo: [] for modelo in colores}
        marcas = {modelo: [] for modelo in colores}
        for metrica, campo, resultados in filas:
            composiciones = [r.get("composicion_macro") for r in resultados.values()]
            composiciones = [r for r in composiciones if r is not None]
            sufijo = " macro" if campo == "macro" else ""
            if composiciones:
                total = composiciones[0]["total_clases"]
                conteos = sorted({len(r["clases_que_contribuyen"]) for r in composiciones})
                sufijo += f" ({'/'.join(map(str, conteos))} de {total})"
            etiquetas.append(NOMBRES_METRICAS[metrica] + sufijo)
            for modelo, valores in series.items():
                dato = resultados[modelo]
                valores.append(dato[campo])
                limites[modelo].append(_limitesComponente((intervalos or {}).get(metrica, {}).get(modelo, {}), campo))
                marcas[modelo].append(bool(
                    dato.get("advertencias_soporte") or dato.get("advertencias_resultado_trivial") or dato.get("convencion")
                ))
        _barras(
            etiquetas, series, colores, grupo, minimo=-1 if grupo.startswith("MCC") else 0,
            autoescala=grupo.startswith(("Brier", "NLL")), intervalos=limites, limitadas=marcas, eje=eje,
        )
    return _guardarFigura(figura, directorio / "comparativa_general.png", mostrar)


def graficarComparacionModalidades(resultados: dict, directorio: Path, mostrar: bool) -> str | None:
    if len(resultados) < 2:
        return None
    claves = [m for m in ("accuracy", "balanced_accuracy", "mae") if all(m in r for r in resultados.values())]
    etiquetas = [NOMBRES_METRICAS[m] if m in NOMBRES_METRICAS else NOMBRES_REGRESION[m] for m in claves]
    series = {modalidad.replace("_", " "): [datos[m]["modelo"]["valor"] for m in claves]
              for modalidad, datos in resultados.items()}
    if not any(v is not None for valores in series.values() for v in valores):
        return None
    figura = _barras(etiquetas, series, coloresModelos(list(series)),
                     "Modelo principal · las modalidades estiman objetivos distintos", autoescala="mae" in claves,
                     unidad="años" if "mae" in claves else None)
    return _guardarFigura(figura, directorio / "comparacion_modalidades.png", mostrar)


UNIDADES_REGRESION = {
    "mae": "años", "mse": "años²", "rmse": "años", "medae": "años", "r2": "adimensional",
    "sesgo": "años", "pearson": "adimensional", "spearman": "adimensional",
}
NOMBRES_REGRESION = {
    "mae": "MAE", "mse": "MSE", "rmse": "RMSE", "medae": "MedAE", "r2": "R²",
    "sesgo": "Sesgo medio", "pearson": "Pearson", "spearman": "Spearman",
}


def _arraysRegresion(reales: np.ndarray, predicciones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reales = np.asarray(reales, dtype=np.float64)
    predicciones = np.asarray(predicciones, dtype=np.float64)
    if reales.ndim != 1 or not reales.size or predicciones.shape != reales.shape:
        raise ValueError("Se requieren vectores de regresión no vacíos y alineados")
    if not np.isfinite(reales).all() or not np.isfinite(predicciones).all():
        raise ValueError("Los valores de regresión deben ser finitos")
    return reales, predicciones


def _rangosPonderados(valores: np.ndarray, pesos: np.ndarray) -> np.ndarray:
    _, indices = np.unique(valores, return_inverse=True)
    masas = np.bincount(indices, weights=pesos)
    return (np.cumsum(masas) - masas / 2)[indices]


def _pearsonPonderado(reales: np.ndarray, predicciones: np.ndarray, pesos: np.ndarray) -> float:
    x = reales - np.average(reales, weights=pesos)
    y = predicciones - np.average(predicciones, weights=pesos)
    return np.clip(np.dot(pesos * x, y) / np.sqrt(np.dot(pesos * x, x) * np.dot(pesos * y, y)), -1, 1)


def _medianaPonderada(valores: np.ndarray, pesos: np.ndarray) -> float:
    orden = np.argsort(valores)
    acumulados = np.cumsum(pesos[orden] / pesos.sum())
    centro = np.searchsorted(acumulados, 0.5)
    if centro + 1 < len(orden) and np.isclose(acumulados[centro], 0.5, atol=1e-15, rtol=0):
        return (valores[orden[centro]] + valores[orden[centro + 1]]) / 2
    return valores[orden[centro]]


def calcularMetricasRegresion(
    reales: np.ndarray, predicciones: np.ndarray, habilitadas: tuple[str, ...], *, pesos: np.ndarray | None = None,
) -> dict[str, dict]:
    """Calcula métricas por observación y explicita los resultados indefinidos."""
    if desconocidas := set(habilitadas) - UNIDADES_REGRESION.keys():
        raise ValueError(f"Métricas de regresión desconocidas: {sorted(desconocidas)}")
    reales, predicciones = _arraysRegresion(reales, predicciones)
    pesos = _pesosValidos(pesos, reales.shape)
    resultados = {}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mse = mean_squared_error(reales, predicciones, sample_weight=pesos) if {"mse", "rmse"}.intersection(habilitadas) else None
        calculos = {
            "mae": lambda: mean_absolute_error(reales, predicciones, sample_weight=pesos),
            "mse": lambda: mse,
            "rmse": lambda: np.sqrt(mse),
            "medae": lambda: median_absolute_error(reales, predicciones) if pesos is None
            else _medianaPonderada(np.abs(predicciones - reales), pesos),
            "r2": lambda: r2_score(reales, predicciones, sample_weight=pesos, force_finite=False),
            "sesgo": lambda: np.average(predicciones - reales, weights=pesos),
            "pearson": lambda: pearsonr(reales, predicciones).statistic,
            "spearman": lambda: spearmanr(reales, predicciones).statistic,
        }
        if pesos is not None:
            calculos["pearson"] = lambda: _pearsonPonderado(reales, predicciones, pesos)
            calculos["spearman"] = lambda: _pearsonPonderado(
                _rangosPonderados(reales, pesos), _rangosPonderados(predicciones, pesos), pesos,
            )
        for metrica in habilitadas:
            motivo = None
            if metrica in ("r2", "pearson", "spearman"):
                if len(reales) < 2:
                    motivo = "Se requieren al menos dos observaciones."
                elif np.all(reales == reales[0]):
                    motivo = "Los valores reales son constantes."
                elif metrica != "r2" and np.all(predicciones == predicciones[0]):
                    motivo = "Las predicciones son constantes."
            valor = None if motivo else float(calculos[metrica]())
            if valor is not None and not np.isfinite(valor):
                motivo = "El cálculo produjo un valor no finito."
                valor = None
            resultados[metrica] = {"valor": valor}
            if motivo:
                resultados[metrica]["motivo_indefinicion"] = motivo
    return resultados


def _describirRegresion(valores: np.ndarray, pesos: np.ndarray | None = None) -> dict:
    if not np.isfinite(valores).all():
        raise ValueError("Los valores del análisis de regresión deben ser finitos")
    percentiles = (5, 25, 50, 75, 95)
    media = np.average(valores, weights=pesos)
    if pesos is None:
        cuantiles = np.percentile(valores, percentiles)
        desviacion = float(valores.std(ddof=1)) if len(valores) > 1 else None
    else:
        orden = np.argsort(valores)
        acumulados = np.cumsum(pesos[orden] / pesos.sum())
        cuantiles = valores[orden[np.searchsorted(acumulados, np.asarray(percentiles) / 100)]]
        cuantiles[2] = _medianaPonderada(valores, pesos)
        desviacion = float(np.sqrt(np.average((valores - media)**2, weights=pesos))) if len(valores) > 1 else None
    return {
        "observaciones": len(valores), "media": float(media), "mediana": float(cuantiles[2]),
        "desviacion_tipica": desviacion,
        "minimo": float(valores.min()), "maximo": float(valores.max()),
        "percentiles": dict(zip(map(str, percentiles), cuantiles.tolist(), strict=True)),
    }


def analizarPrediccionesRegresion(
    reales: np.ndarray, predicciones: dict[str, np.ndarray], *, pesos: np.ndarray | None = None,
) -> dict:
    return {
        "reales": _describirRegresion(reales, pesos),
        "resultados": {nombre: _describirRegresion(valores, pesos) for nombre, valores in predicciones.items()},
    }


def analizarResiduosRegresion(
    reales: np.ndarray, predicciones: dict[str, np.ndarray], *, pesos: np.ndarray | None = None,
) -> dict:
    residuos = {nombre: valores - reales for nombre, valores in predicciones.items()}
    bordes = np.histogram_bin_edges(np.concatenate(list(residuos.values())), bins="sturges")
    return {
        "definicion_residuo": "prediccion - real",
        "bordes_histograma": bordes.tolist(),
        "histograma_ponderado": pesos is not None,
        "resultados": {
            nombre: {
                "error_firmado": _describirRegresion(valores, pesos),
                "error_absoluto": _describirRegresion(np.abs(valores), pesos),
                "recuentos_histograma": np.histogram(valores, bins=bordes, weights=pesos)[0].tolist(),
            }
            for nombre, valores in residuos.items()
        },
    }


def graficarMetricasRegresion(
    metricas: dict[str, dict[str, dict]], colores: dict[str, tuple],
    directorio: Path, mostrar: bool, *, comparativa: bool = False, modalidad: str = "imagen",
    intervalos: dict | None = None,
) -> str:
    """Usa una escala por unidad, con límites determinados por los datos."""
    etiquetas = [NOMBRES_REGRESION[metrica] for metrica in metricas]
    series = {nombre: [resultados[nombre]["valor"] for resultados in metricas.values()] for nombre in colores}
    metrica = next(iter(metricas))
    titulo = "Comparativa general" if comparativa else NOMBRES_REGRESION[metrica]
    limites = {nombre: [_limitesComponente((intervalos or {}).get(m, {}).get(nombre, {}), "valor")
                        for m in metricas] for nombre in colores}
    figura = _barras(etiquetas, series, colores, f"{titulo} · {modalidad.replace('_', ' ')}", autoescala=True,
                     unidad=UNIDADES_REGRESION[metrica], intervalos=limites)
    clave = f"comparativa_general_{metrica}" if comparativa else metrica
    return _guardarFigura(figura, directorio / f"{clave}.png", mostrar)


def graficarAnalisisRegresion(
    analisis: str, resultados: dict, reales: np.ndarray, predicciones: dict[str, np.ndarray],
    colores: dict[str, tuple], directorio: Path, mostrar: bool, *, modalidad: str = "imagen",
) -> list[str]:
    import matplotlib.pyplot as plt
    figura, eje = plt.subplots(figsize=(7, 5))
    rutas = []
    if analisis == "analisis_predicciones":
        extremos = np.concatenate([reales, *predicciones.values()])
        limites = (extremos.min(), extremos.max())
        eje.plot(limites, limites, color="grey", linestyle="--", label="Predicción perfecta")
        for nombre, valores in predicciones.items():
            eje.scatter(reales, valores, color=colores[nombre], label=nombre, alpha=0.65)
        eje.set(xlabel="Edad real (años)", ylabel="Edad predicha (años)")
        eje.set_aspect("equal", adjustable="box")
    else:
        eje.axhline(0, color="grey", linestyle="--")
        for nombre, valores in predicciones.items():
            eje.scatter(reales, valores - reales, color=colores[nombre], label=nombre, alpha=0.65)
        eje.set(xlabel="Edad real (años)", ylabel="Residuo (años)")
        histograma, eje_histograma = plt.subplots(figsize=(7, 5))
        eje_histograma.axvline(0, color="grey", linestyle="--")
        for nombre, resultado in resultados["resultados"].items():
            eje_histograma.stairs(resultado["recuentos_histograma"], resultados["bordes_histograma"],
                                  color=colores[nombre], label=nombre)
        unidad = "Pacientes" if modalidad == "paciente_agregado" else "Imágenes"
        if resultados.get("histograma_ponderado"):
            unidad = "Peso equivalente a pacientes"
        eje_histograma.set(xlabel="Residuo (años)", ylabel=unidad, title=modalidad.replace("_", " "))
        eje_histograma.legend()
        try:
            rutas.append(_guardarFigura(histograma, directorio / "histograma_residuos.png", mostrar))
        except Exception:
            plt.close(figura)
            raise
    eje.set_title(modalidad.replace("_", " "))
    eje.legend()
    rutas.append(_guardarFigura(figura, directorio / f"{analisis}.png", mostrar))
    return rutas


def graficarCobertura(recuentos: dict[str, dict[str, int]], directorio: Path, mostrar: bool) -> str:
    import matplotlib.pyplot as plt
    figura, ejes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    etiquetas_por_clave = dict(zip(
        ("total", "evaluadas", "excluidas_ausentes", "excluidas_invalidas", "excluidas_desconocidas",
         "excluidas_por_configuracion", "excluidas_contradictorias"),
        ("Total", "Evaluadas", "Ausentes", "Inválidas", "Desconocidas", "Fuera del diseño", "Contradictorias"),
        strict=True,
    ))
    for unidad, eje in zip(("imagenes", "pacientes"), ejes, strict=True):
        barras = eje.bar([etiquetas_por_clave[c] for c in recuentos[unidad]], list(recuentos[unidad].values()), color="tab:blue")
        eje.bar_label(barras, padding=2)
        eje.margins(y=0.16)
        eje.tick_params(axis="x", labelrotation=25)
        eje.set_title("Imágenes" if unidad == "imagenes" else "Pacientes (estados no disjuntos)")
    return _guardarFigura(figura, directorio / "cobertura_evaluacion.png", mostrar)

"""Figuras compartidas de validación cruzada y ajuste definitivo de BRISC."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from src.experimentos.analisis_BD.resultados_eda import COLORES_DIAGNOSTICO, guardarFigura, mapaCalor
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL, ESCENARIOS_COSTE
from src.utils.utils_brisc import DIAGNOSTICOS


def _etiqueta(fila):
    nombre = fila["id_configuracion"]
    return nombre if fila["backbone"] == "sin_backbone" else f"{nombre} · {fila['backbone']} · {fila['clasificador']}"


def graficarCV(ranking, detalles, sensibilidad, contexto, maximo=12):
    mejores = {}
    por_cabeza = {}
    for fila in ranking:
        mejores.setdefault(fila["backbone"] if fila["backbone"] != "sin_backbone" else fila["id_configuracion"], fila)
        por_cabeza.setdefault(fila["clasificador"], fila)
    elegidas = list({r["id_configuracion"]: r for r in (*mejores.values(), *por_cabeza.values())}.values())
    figura, ax = plt.subplots(figsize=(9, max(3.5, 0.34 * min(len(ranking), maximo) + 2)), layout="constrained")
    visibles = ranking[:maximo]
    ax.barh([_etiqueta(r) for r in visibles], [r["bmc_media"] for r in visibles],
            xerr=[r["bmc_desviacion"] for r in visibles], color="#476781", capsize=3)
    ax.invert_yaxis()
    ax.set(title="Ranking de validación cruzada · coste 5", xlabel="BMC media ± desviación · menor es mejor", xlim=(0, None))
    guardarFigura(figura, contexto, "ranking_bmc", "png")

    figura, ejes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for r in elegidas:
        detalle = detalles[r["id_configuracion"]]
        folds = detalle["folds"]
        nombre = _etiqueta(r)
        ejes[0, 0].plot([f["fold"] for f in folds], [f["metricas"][BMC] for f in folds], marker="o", label=nombre)
        ejes[0, 1].plot(["Accuracy", "Balanced accuracy", "F1 macro"], [
            r["accuracy_media"], r["balanced_accuracy_media"], r["f1_macro_media"],
        ], marker="o", label=nombre)
        oof = detalle["oof"]
        ejes[1, 0].plot(["Tumoral", "Macro tumoral", *oof["por_tipo_tumoral"]], [
            oof["sensibilidad_tumoral"], oof["sensibilidad_tumoral_macro"],
            *(v["sensibilidad_deteccion"] for v in oof["por_tipo_tumoral"].values()),
        ], marker="o", label=nombre)
        ejes[1, 1].barh(nombre, oof["tumores_no_detectados"], label=nombre)
    ejes[0, 0].set(title="BMC por fold · menor es mejor", xlabel="Fold de validación", ylabel="BMC", ylim=(0, None))
    ejes[0, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ejes[0, 1].set(title="Métricas secundarias", ylabel="Media por fold", ylim=(0, 1.05))
    ejes[1, 0].set(title="Sensibilidad de detección OOF", ylabel="Proporción", ylim=(0, 1.05))
    ejes[1, 1].set(title="Tumores no detectados OOF", xlabel="Imágenes")
    ejes[1, 1].invert_yaxis()
    ejes[0, 0].legend(fontsize=8, loc="best")
    guardarFigura(figura, contexto, "metricas_cv_y_deteccion", "png")

    figura, ejes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    posiciones_visibles = []
    for r in mejores.values():
        puntos = [f for f in sensibilidad if f["id_configuracion"] == r["id_configuracion"]]
        x = [f["penalizacion"] for f in puntos]
        ejes[0].plot(x, [f["bmc_media"] for f in puntos], marker="o", label=_etiqueta(r))
        posiciones = [f["posicion"] for f in puntos]
        posiciones_visibles.extend(posiciones)
        ejes[1].plot(x, posiciones, marker="o")
    for ax in ejes:
        ax.axvline(COSTE_PRINCIPAL, color="#666666", linestyle="--", label="Selección principal")
        ax.set(xlabel="Penalización de un tumor no detectado", xticks=ESCENARIOS_COSTE)
    ejes[0].set(ylabel="BMC media por fold", title="Cambio de coste con las mismas predicciones")
    ejes[1].set(ylabel="Posición en el ranking completo", title="Estabilidad de la selección")
    ejes[1].set_ylim(max(posiciones_visibles) + 0.5, 0.5)
    ejes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    ejes[0].legend(fontsize=8)
    guardarFigura(figura, contexto, "sensibilidad_costes", "png")

    for r in mejores.values():
        clave = r["id_configuracion"]
        _graficarConfusiones(detalles[clave]["oof"], clave, _etiqueta(r), contexto)
    _graficarROC(detalles[ranking[0]["id_configuracion"]]["oof"], contexto)
    if any("historial" in f for f in detalles[ranking[0]["id_configuracion"]]["folds"]):
        _graficarDiagnosticoAjuste(ranking, elegidas, detalles, contexto)


def _graficarConfusiones(metricas, clave, nombre, contexto):
    figura, ejes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    figura.suptitle(f"Predicciones OOF · {nombre}")
    binaria = metricas["matriz_binaria"]
    for ax, datos, vocabulario, titulo in (
        (ejes[0], metricas["matriz_confusion"], DIAGNOSTICOS, "Confusión multiclase"),
        (ejes[1], binaria, binaria["vocabulario"], "Detección binaria"),
    ):
        mapaCalor(figura, ax, datos["normalizada"], vocabulario, vocabulario, titulo, unidad="Fracción por clase real")
        for (i, j), v in np.ndenumerate(datos["normalizada"]):
            ax.text(j, i, f"{datos['absoluta'][i][j]}\n{v:.1%}", ha="center", va="center",
                    color="white" if v > 0.62 else "#15222a", fontsize=8)
    contribuciones = np.asarray(metricas["contribuciones_coste"])
    maximo_celda = COSTE_PRINCIPAL / len(DIAGNOSTICOS)
    mapaCalor(figura, ejes[2], contribuciones, DIAGNOSTICOS, DIAGNOSTICOS,
              "Contribuciones a la BMC", vmax=maximo_celda, unidad="Coste")
    for (i, j), valor in np.ndenumerate(contribuciones):
        if valor > 0:
            ejes[2].text(j, i, f"{valor:.3f}", ha="center", va="center",
                         color="white" if valor > 0.62 * maximo_celda else "#15222a", fontsize=8)
    for ax in ejes:
        ax.set(xlabel="Clase predicha", ylabel="Clase real")
    guardarFigura(figura, contexto, f"confusiones_{clave}", "png")


def _graficarROC(metricas, contexto):
    figura, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    for clase in DIAGNOSTICOS:
        curva = metricas["curvas_roc"][clase]
        if curva:
            valor = metricas["por_clase"]["auroc"][clase]
            ax.plot(curva["x"], curva["y"], color=COLORES_DIAGNOSTICO[clase], label=f"{clase} ({valor:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#777777")
    ax.set(title="ROC uno contra el resto · primera configuración del ranking OOF",
           xlabel="Tasa de falsos positivos", ylabel="Sensibilidad", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    guardarFigura(figura, contexto, "curvas_roc_oof", "png")


def _graficarDiagnosticoAjuste(ranking, elegidas, detalles, contexto):
    figura, ejes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for r in elegidas:
        folds = detalles[r["id_configuracion"]]["folds"]
        historiales = [f["historial"] for f in folds]
        ejes[0].plot([h["epoca"] for h in historiales[0]],
                     np.mean([[h["perdida_train"] for h in serie] for serie in historiales], axis=0),
                     label=_etiqueta(r))
        ejes[1].scatter(np.mean([f["bmc_train"] for f in folds]), r["bmc_media"], label=_etiqueta(r))
    ejes[0].set(title="Pérdida de ajuste media entre folds", xlabel="Época", ylabel="CrossEntropyLoss")
    ejes[0].legend(fontsize=7)
    ejes[1].set(title="Coste de ajuste y validación", xlabel="BMC de train", ylabel="BMC de validación")
    ejes[2].scatter([r["segundos_cv"] for r in ranking], [r["bmc_media"] for r in ranking], color="#476781")
    ejes[2].set(title="Coste frente a tiempo de CV", xlabel="Segundos para las cabezas", ylabel="BMC media")
    guardarFigura(figura, contexto, "ajuste_y_tiempos_cv", "png")


def graficarAjusteFinal(historial, contexto):
    figura, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot([h["epoca"] for h in historial], [h["perdida_train"] for h in historial], marker="o")
    ax.set(title="Ajuste de la cabeza sobre todo train", xlabel="Época", ylabel="CrossEntropyLoss de entrenamiento")
    guardarFigura(figura, contexto, "perdida_entrenamiento_final", "png")

"""Figuras compartidas de validación cruzada y ajuste definitivo de BRISC."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from src.utils.graficos_brisc import COLORES_DIAGNOSTICO, COLOR_GENERAL, guardarFigura, mapaCalor
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL, ESCENARIOS_COSTE
from src.utils.resultados_cv_brisc import claveRankingBRISC
from src.utils.utils_brisc import DIAGNOSTICOS

NOMBRES_BACKBONE = {
    "resnet50": "ResNet-50", "vit_b_16": "ViT-B/16",
    "convnext_base": "ConvNeXt-Base", "dinov2_vitb14": "DINOv2",
}
COLORES_CABEZA = {"linear": "#2369a1", "mlp": "#bc5f29", "mayoritaria": "#657684", "knn": "#287d67"}
NOMBRES_CABEZA = {"linear": "Linear", "mlp": "MLP"}
MARCADORES = dict(zip(NOMBRES_BACKBONE, ("o", "s", "^", "D"), strict=True))


def _etiqueta(fila):
    id_ = fila["id_configuracion"]
    backbone = fila["backbone"]
    cabeza = fila["clasificador"]
    return id_ if backbone == "sin_backbone" else f"{id_} · {NOMBRES_BACKBONE.get(backbone, backbone)} · {NOMBRES_CABEZA.get(cabeza, cabeza)}"


def _estilo(fila):
    return {"color": COLORES_CABEZA.get(fila["clasificador"], COLOR_GENERAL),
            "marker": MARCADORES.get(fila["backbone"], "o" if fila["clasificador"] == "mayoritaria" else "s")}


def _leyendaCompartida(figura, eje):
    handles, labels = eje.get_legend_handles_labels()
    if handles:
        figura.legend(handles, labels, fontsize=8, loc="outside lower center", ncols=min(3, len(handles)))


def representantesPorCabeza(ranking):
    """Elige la mejor configuración completa de cada pareja backbone y cabeza."""
    representantes = {}
    for fila in sorted(ranking, key=claveRankingBRISC):
        cabeza = fila["clasificador"]
        if fila["backbone"] != "sin_backbone" and cabeza in NOMBRES_CABEZA:
            representantes.setdefault((fila["backbone"], cabeza), fila)
    return representantes


def ganadoresPorEscenario(sensibilidad):
    """Lee los ganadores globales y por familia del mismo resultado que se guarda en CSV."""
    return {
        (fila["penalizacion"], grupo): fila
        for fila in sensibilidad
        for grupo, lider in (("global", fila["posicion"] == 1), (fila["backbone"], fila["mejor_por_backbone"]))
        if lider
    }


def _graficarCabezas(ranking, backbones, contexto):
    representantes = representantesPorCabeza(ranking)
    figura, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    x = np.arange(len(backbones))
    ancho = 0.33
    for j, (cabeza, nombre) in enumerate(NOMBRES_CABEZA.items()):
        separacion = ancho * (j - 0.5)
        for i, backbone in enumerate(backbones):
            fila = representantes.get((backbone, cabeza))
            pos = x[i] + separacion
            if fila is None:
                ax.annotate("s/d", (pos, 0), xytext=(0, 3), textcoords="offset points",
                            ha="center", color="#6d7379", fontsize=9)
                continue
            ax.bar(pos, fila["bmc_media"], width=ancho, color=COLORES_CABEZA[cabeza],
                   yerr=fila["bmc_desviacion"], capsize=4)
            ax.annotate(fila["id_configuracion"], (pos, fila["bmc_media"] + fila["bmc_desviacion"]),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, [NOMBRES_BACKBONE.get(b, b) for b in backbones])
    limite = max((r["bmc_media"] + r["bmc_desviacion"] for r in representantes.values()), default=0)
    ax.set(title="Mejor Linear y MLP por backbone", ylabel="BMC media ± desviación · menor es mejor",
           xlim=(-0.5, len(backbones) - 0.5), ylim=(0, max(0.1, limite * 1.18)))
    ax.legend(handles=[Patch(color=COLORES_CABEZA[c], label=n) for c, n in NOMBRES_CABEZA.items()],
              loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=2, title="s/d · sin configuración completa")
    guardarFigura(figura, contexto, "linear_mlp_por_backbone", "png")


def _graficarGanadores(sensibilidad, backbones, contexto):
    ganadores = ganadoresPorEscenario(sensibilidad)
    figura, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    ax.set_axis_off()
    grupos = ["global", *backbones]
    celdas, colores = [], []
    for grupo in grupos:
        valores = [ganadores.get((coste, grupo)) for coste in ESCENARIOS_COSTE]
        celdas.append([f"{r['id_configuracion']} · {NOMBRES_CABEZA[r['clasificador']]}"
                        if r and r["clasificador"] in NOMBRES_CABEZA else _etiqueta(r) if r else "s/d"
                        for r in valores])
        colores.append([(_estilo(r)["color"] if r else "#69747d") for r in valores])
    tabla = ax.table(cellText=celdas, rowLabels=["Global", *[NOMBRES_BACKBONE.get(b, b) for b in backbones]],
                     colLabels=[str(c) + (" ★" if c == COSTE_PRINCIPAL else "") for c in ESCENARIOS_COSTE],
                     cellLoc="center", bbox=(0.16, 0.15, 0.83, 0.72))
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(11)
    principal = ESCENARIOS_COSTE.index(COSTE_PRINCIPAL)
    for (i, j), celda in tabla.get_celld().items():
        celda.set_edgecolor("#d8dfe4")
        celda.set_facecolor("#eef3f8" if j == principal else "white")
        if i and j >= 0:
            celda.get_text().set_color(colores[i - 1][j])
            if celdas[i - 1][j] not in ("s/d", celdas[i - 1][principal]):
                celda.get_text().set_weight("bold")
        elif i == 0:
            celda.get_text().set_weight("bold")
    ax.set_title("Ganador global y ganador por backbone según la penalización")
    ax.text(0.16, 0.03, "★ Selección principal (coste 5)   ·   Negrita: cambio respecto a coste 5\n"
            "s/d: sin configuración completa", transform=ax.transAxes, fontsize=9)
    guardarFigura(figura, contexto, "ganadores_por_coste", "png")


def graficarCV(ranking, detalles, sensibilidad, contexto, maximo=12, *, perfiles=None):
    mejores = {}
    por_cabeza = {}
    for fila in ranking:
        mejores.setdefault(fila["backbone"] if fila["backbone"] != "sin_backbone" else fila["id_configuracion"], fila)
        por_cabeza.setdefault(fila["clasificador"], fila)
    elegidas = list({r["id_configuracion"]: r for r in (*mejores.values(), *por_cabeza.values())}.values())
    figura, ax = plt.subplots(figsize=(9, max(3.5, 0.34 * min(len(ranking), maximo) + 2)), layout="constrained")
    visibles = ranking[:maximo]
    ax.barh([_etiqueta(r) for r in visibles], [r["bmc_media"] for r in visibles],
            xerr=[r["bmc_desviacion"] for r in visibles], color=[_estilo(r)["color"] for r in visibles], capsize=3)
    ax.invert_yaxis()
    ax.set(title="Ranking de validación cruzada · coste 5", xlabel="BMC media ± desviación · menor es mejor", xlim=(0, None))
    guardarFigura(figura, contexto, "ranking_bmc", "png")

    figura, ejes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for r in elegidas:
        detalle = detalles[r["id_configuracion"]]
        folds = detalle["folds"]
        nombre = _etiqueta(r)
        estilo = _estilo(r)
        ejes[0, 0].plot([f["fold"] for f in folds], [f["metricas"][BMC] for f in folds], label=nombre, **estilo)
        ejes[0, 1].plot(["Accuracy", "Balanced accuracy", "F1 macro"], [
            r["accuracy_media"], r["balanced_accuracy_media"], r["f1_macro_media"],
        ], **estilo)
        oof = detalle["oof"]
        ejes[1, 0].plot(["Tumoral", "Macro tumoral", *oof["por_tipo_tumoral"]], [
            oof["sensibilidad_tumoral"], oof["sensibilidad_tumoral_macro"],
            *(v["sensibilidad_deteccion"] for v in oof["por_tipo_tumoral"].values()),
        ], **estilo)
        ejes[1, 1].barh(r["id_configuracion"], oof["tumores_no_detectados"], color=estilo["color"])
    ejes[0, 0].set(title="BMC por fold · menor es mejor", xlabel="Fold de validación", ylabel="BMC", ylim=(0, None))
    ejes[0, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ejes[0, 1].set(title="Métricas secundarias", ylabel="Media por fold", ylim=(0, 1.05))
    ejes[1, 0].set(title="Sensibilidad de detección OOF", ylabel="Proporción", ylim=(0, 1.05))
    ejes[1, 1].set(title="Tumores no detectados OOF", xlabel="Imágenes")
    ejes[1, 1].invert_yaxis()
    ejes[1, 1].xaxis.set_major_locator(MaxNLocator(integer=True))
    _leyendaCompartida(figura, ejes[0, 0])
    guardarFigura(figura, contexto, "metricas_cv_y_deteccion", "png")

    figura, ejes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    posiciones_visibles = []
    for r in mejores.values():
        puntos = sorted((f for f in sensibilidad if f["id_configuracion"] == r["id_configuracion"]),
                        key=lambda f: f["penalizacion"])
        x = [f["penalizacion"] for f in puntos]
        estilo = _estilo(r)
        ejes[0].plot(x, [f["bmc_media"] for f in puntos], label=_etiqueta(r), **estilo)
        posiciones = [f["posicion"] for f in puntos]
        posiciones_visibles.extend(posiciones)
        ejes[1].plot(x, posiciones, **estilo)
    for ax in ejes:
        ax.axvline(COSTE_PRINCIPAL, color="#666666", linestyle="--", label="Selección principal")
        ax.set(xlabel="Penalización de un tumor no detectado", xticks=ESCENARIOS_COSTE)
    ejes[0].set(ylabel="BMC media por fold", title="Cambio de coste con las mismas predicciones")
    ejes[1].set(ylabel="Posición en el ranking completo", title="Estabilidad de la selección")
    ejes[1].set_ylim(max(posiciones_visibles) + 0.5, 0.5)
    ejes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    _leyendaCompartida(figura, ejes[0])
    guardarFigura(figura, contexto, "sensibilidad_costes", "png")

    presentes = {d["resumen"]["backbone"] for d in detalles.values() if "resumen" in d}
    presentes.update(r["backbone"] for r in ranking)
    backbones = [b for b in NOMBRES_BACKBONE if b in presentes]
    if backbones:
        _graficarCabezas(ranking, backbones, contexto)
    _graficarGanadores(sensibilidad, backbones, contexto)
    for r in mejores.values():
        clave = r["id_configuracion"]
        _graficarConfusiones(detalles[clave]["oof"], clave, _etiqueta(r), contexto)
    _graficarROC(detalles[ranking[0]["id_configuracion"]]["oof"], contexto)
    if any("historial" in f for f in detalles[ranking[0]["id_configuracion"]]["folds"]):
        _graficarDiagnosticoAjuste(ranking, elegidas, detalles, perfiles or {}, contexto)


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



def _graficarDiagnosticoAjuste(ranking, elegidas, detalles, perfiles, contexto):
    tiempos = [p for p in perfiles.values() if p.get("segundos_extraccion_embeddings") is not None]
    forma = (2, 2) if tiempos else (1, 3)
    figura, cuadricula = plt.subplots(*forma, figsize=(13, 8 if tiempos else 5), layout="constrained")
    ejes = cuadricula.ravel()
    ejes[2].scatter([r["segundos_cv"] for r in ranking], [r["bmc_media"] for r in ranking],
                    color="#b4bec5", s=18)
    for r in elegidas:
        folds = detalles[r["id_configuracion"]]["folds"]
        historiales = [f["historial"] for f in folds]
        estilo = _estilo(r)
        ejes[0].plot([h["epoca"] for h in historiales[0]],
                     np.mean([[h["perdida_train"] for h in serie] for serie in historiales], axis=0),
                     label=_etiqueta(r), **estilo)
        bmc_train = [f["bmc_train"] for f in folds]
        ejes[1].errorbar(np.mean(bmc_train), r["bmc_media"], xerr=np.std(bmc_train), yerr=r["bmc_desviacion"],
                         linestyle="none", alpha=0.9, capsize=3, **estilo)
        ejes[2].scatter(r["segundos_cv"], r["bmc_media"], **estilo)
    limite = max(0.15, max(ejes[1].get_xlim()[1], ejes[1].get_ylim()[1]))
    ejes[1].plot([0, limite], [0, limite], linestyle="--", color="#78818a", linewidth=1)
    ejes[1].set(xlim=(0, limite), ylim=(0, limite), aspect="equal")
    ejes[0].set(title="Pérdida de ajuste media entre folds", xlabel="Época", ylabel="CrossEntropyLoss")
    ejes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ejes[1].set(title="Ajuste frente a validación · media ± desviación", xlabel="BMC de train (dentro de fold)",
                ylabel="BMC de validación")
    ejes[2].set(title="Coste frente a tiempo de CV", xlabel="Segundos para las cabezas", ylabel="BMC media", ylim=(0, None))
    if tiempos:
        ejes[3].barh([NOMBRES_BACKBONE.get(p["backbone"], p["backbone"]) + f" · {p['entrada_backbone']}" for p in tiempos],
                     [p["segundos_extraccion_embeddings"] for p in tiempos], color=COLOR_GENERAL)
        ejes[3].invert_yaxis()
        ejes[3].set(title="Extracción de embeddings · una vez por perfil", xlabel="Segundos")
    _leyendaCompartida(figura, ejes[0])
    guardarFigura(figura, contexto, "ajuste_y_tiempos_cv", "png")


def graficarAjusteFinal(historial, contexto, seleccion):
    figura, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot([h["epoca"] for h in historial], [h["perdida_train"] for h in historial], marker="o")
    ax.set(title=f"Ajuste sobre todo train · {NOMBRES_BACKBONE[seleccion.preprocesamiento.backbone]} {seleccion.id_configuracion}", xlabel="Época", ylabel="CrossEntropyLoss de entrenamiento")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    guardarFigura(figura, contexto, "perdida_entrenamiento_final", "png")

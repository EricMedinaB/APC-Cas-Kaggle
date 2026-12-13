"""Figuras de test derivadas de resultados ya calculados."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageOps
from matplotlib.ticker import PercentFormatter

from src.utils.graficos_brisc import COLORES_DIAGNOSTICO, guardarFigura, mapaCalor
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL
from src.utils.predicciones_brisc import MODELOS
from src.utils.resultados_evaluacion_brisc import (
    BINARIAS, GLOBALES, NOMBRES_ERROR, TIPOS_ERROR, avisoSoporte, seleccionarErrores,
)
from src.utils.preprocesamiento_brisc import abrirOriginal
from src.utils.utils_brisc import DIAGNOSTICOS, PLANOS, rutaImagen

ETIQUETAS = dict(zip(MODELOS, ("Modelo final", "Mayoritaria", "KNN"), strict=True))
COLOR = dict(zip(MODELOS, ("#2369a1", "#8a5867", "#287d67"), strict=True))
TRAZO = dict(zip(MODELOS, ("-", "--", "-."), strict=True))
ROTULOS = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision_macro": "Precisión macro",
    "recall_macro": "Recall macro", "f1_macro": "F1 macro", "f2_macro": "F2 macro",
    "especificidad_macro": "Especificidad macro", "auroc_macro": "AUROC OvR macro",
    "average_precision_macro": "AP OvR macro", "sensibilidad_tumoral": "Sensibilidad tumoral",
    "sensibilidad_tumoral_macro": "Sensibilidad tumoral macro", "especificidad_binaria": "Especificidad",
    "precision_binaria": "Precisión", "f1_binario": "F1 binario", "balanced_accuracy_binaria": "Balanced accuracy",
    "auroc_binario": "AUROC binario", "average_precision_binaria": "AP binaria",
    "proporcion_no_detectados": "Tasa de omisión", "proporcion_falsas_alarmas": "Tasa de falsa alarma",
    BMC: "BMC (menor es mejor)",
}
TUMORES = tuple(d for d in DIAGNOSTICOS if d != "no_tumor")


def _guardar(fig, contexto, nombre, formato, titulo):
    fig.suptitle(titulo, fontsize=14)
    guardarFigura(fig, contexto, nombre, formato)


def _serie(ax, etiquetas, series, *, porcentaje=False, leyenda=True):
    posiciones = np.arange(len(etiquetas))
    ancho = 0.75 / len(series)
    for i, (modelo, valores) in enumerate(series.items()):
        x = posiciones + ancho * (i - (len(series) - 1) / 2)
        ax.barh(x, [v if v is not None else 0 for v in valores], height=ancho,
                color=COLOR[modelo], label=ETIQUETAS[modelo])
        for pos, v in zip(x, valores, strict=True):
            if v is None:
                ax.annotate("N/D", (0, pos), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(posiciones, etiquetas)
    ax.invert_yaxis()
    if porcentaje:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(0, 1.03)
    if leyenda and len(series) > 1:
        ax.legend(ncols=min(3, len(series)), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01))


def _matriz(fig, ax, matriz, clases, titulo, *, porcentaje=False, vmax=None, decimales=False):
    a = np.asarray(matriz, dtype=float)
    finitos = a[np.isfinite(a)]
    maximo = vmax if vmax is not None else max(1, float(finitos.max()) if len(finitos) else 0)
    mapaCalor(fig, ax, a, clases, clases, titulo, vmax=maximo,
             unidad="Fracción por clase real" if porcentaje else ("Coste" if decimales else "Imágenes"))
    for (i, j), valor in np.ndenumerate(a):
        if not np.isfinite(valor):
            etiqueta = "N/D"
        else:
            etiqueta = f"{valor:.1%}" if porcentaje else f"{valor:.3f}" if decimales else f"{valor:g}"
        ax.text(j, i, etiqueta, ha="center", va="center", color="white" if valor > 0.64 * maximo else "#17222a",
                fontsize=8)
    ax.set(xlabel="Predicción", ylabel="Clase real")


def _figuraMatrices(m, contexto, carpeta, formato, titulo):
    fig, ejes = plt.subplots(2, 2, layout="constrained", figsize=(10, 8))
    for fila, clave, nombre, clases in (
        (0, "matriz_confusion", "Multiclase", DIAGNOSTICOS),
        (1, "matriz_binaria", "Tumoral", ("no_tumor", "tumor")),
    ):
        _matriz(fig, ejes[fila, 0], m[clave]["absoluta"], clases, f"{nombre} · Recuentos")
        _matriz(fig, ejes[fila, 1], m[clave]["normalizada"], clases, f"{nombre} · Normalizada",
                porcentaje=True, vmax=1)
    _guardar(fig, contexto, f"{carpeta}/confusiones", formato, titulo)
    fig, ax = plt.subplots(layout="constrained", figsize=(6.3, 5))
    _matriz(fig, ax, m["contribuciones_coste"], DIAGNOSTICOS, "Suma de celdas = BMC",
            decimales=True, vmax=COSTE_PRINCIPAL / len(DIAGNOSTICOS))
    _guardar(fig, contexto, f"{carpeta}/contribucion_bmc", formato, titulo)


def _resumen(metricas, contexto, carpeta, formato, titulo):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=(1, 2), layout="constrained")
    _serie(a, [ROTULOS[BMC]], {m: [r[BMC]] for m, r in metricas.items()}, leyenda=False)
    for i, (m, r) in enumerate(metricas.items()):
        a.text(r[BMC], 0.75 / len(metricas) * (i - (len(metricas) - 1) / 2),
               f"  {r[BMC]:.3f}", va="center", fontsize=8)
    a.set_xlim(0, max(0.1, max(r[BMC] for r in metricas.values()) * 1.3))
    _serie(b, [ROTULOS[k] for k in GLOBALES[1:]], {m: [r[k] for k in GLOBALES[1:]] for m, r in metricas.items()},
           porcentaje=True)
    _guardar(fig, contexto, f"{carpeta}/metricas_globales", formato, titulo)

    fig, ejes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    claves = ("precision", "recall", "f1", "f2", "especificidad", "auroc", "average_precision")
    for a, d in zip(ejes.flat, DIAGNOSTICOS, strict=True):
        _serie(a, ("Precisión", "Recall", "F1", "F2", "Especificidad", "AUROC", "AP"),
               {m: [r["por_clase"][k][d] for k in claves] for m, r in metricas.items()}, porcentaje=True, leyenda=False)
        a.set_title(d, color=COLORES_DIAGNOSTICO[d])
    _leyendaModelos(fig, metricas)
    _guardar(fig, contexto, f"{carpeta}/metricas_por_diagnostico", formato, titulo)

    fig, ejes = plt.subplots(1, 3, figsize=(14, 5.3), width_ratios=(2, 1.4, 1.3), layout="constrained")
    _serie(ejes[0], [ROTULOS[k] for k in BINARIAS], {m: [r[k] for k in BINARIAS] for m, r in metricas.items()},
           porcentaje=True, leyenda=False)
    _serie(ejes[1], TUMORES, {m: [r["por_tipo_tumoral"][d]["sensibilidad_deteccion"] for d in TUMORES]
                            for m, r in metricas.items()}, porcentaje=True, leyenda=False)
    _serie(ejes[2], ("Omisiones", "Falsas alarmas"),
           {m: [r["tumores_no_detectados"], r["falsas_alarmas_tumorales"]] for m, r in metricas.items()}, leyenda=False)
    for ax, t in zip(ejes, ("Detección tumoral", "Sensibilidad por tipo", "Recuentos de errores"), strict=True):
        ax.set_title(t)
    _leyendaModelos(fig, metricas)
    _guardar(fig, contexto, f"{carpeta}/deteccion", formato, titulo)


def _leyendaModelos(fig, modelos):
    if len(modelos) > 1:
        from matplotlib.lines import Line2D

        fig.legend(handles=[Line2D([0], [0], color=COLOR[m], label=ETIQUETAS[m]) for m in modelos],
                   loc="outside lower center", ncols=3, fontsize=9)


def _curva(ax, metricas, clase, pr):
    binaria = clase == "tumor"
    if not pr:
        ax.plot((0, 1), (0, 1), ":", color="#6e7578", linewidth=1)
    referencia = None
    for modelo, m in metricas.items():
        curva = m[f"curva_{'pr' if pr else 'roc'}_binaria"] if binaria else m[f"curvas_{'pr' if pr else 'roc'}"][clase]
        valor = (m["average_precision_binaria" if pr else "auroc_binario"] if binaria
                 else m["por_clase"]["average_precision" if pr else "auroc"][clase])
        if curva is None:
            ax.plot([], [], color=COLOR[modelo], linestyle=TRAZO[modelo], label=f"{ETIQUETAS[modelo]} · N/D")
            continue
        if pr:
            ax.step(curva["x"], curva["y"], where="post", color=COLOR[modelo], linestyle=TRAZO[modelo],
                    label=f"{ETIQUETAS[modelo]} · AP {valor:.3f}")
            referencia = curva["referencia"]
        else:
            ax.plot(curva["x"], curva["y"], color=COLOR[modelo], linestyle=TRAZO[modelo],
                    label=f"{ETIQUETAS[modelo]} · AUROC {valor:.3f}")
    if referencia is not None:
        ax.axhline(referencia, linestyle=":", color="#6e7578", linewidth=1, label=f"Prevalencia {referencia:.1%}")
    m = next(iter(metricas.values()))
    n = m["matriz_binaria"]["absoluta"][1] if binaria else None
    positivos = sum(n) if binaria else m["soporte"][clase]
    negativos = m["n"] - positivos
    aviso = " *" if avisoSoporte(min(positivos, negativos)) else ""
    ax.set(title=f"{clase} · +{positivos} / −{negativos}{aviso}", xlim=(0, 1), ylim=(0, 1.04),
           xlabel="Recall" if pr else "Tasa de falsos positivos", ylabel="Precisión" if pr else "Sensibilidad")
    ax.legend(fontsize=7, loc="best")


def _figurasCurvas(metricas, contexto, carpeta, formato, titulo):
    for pr, nombre in ((False, "ROC"), (True, "Precision–recall")):
        fig, ejes = plt.subplots(2, 2, figsize=(10.5, 8), layout="constrained")
        for ax, clase in zip(ejes.flat, DIAGNOSTICOS, strict=True):
            _curva(ax, metricas, clase, pr)
        _guardar(fig, contexto, f"{carpeta}/{'pr' if pr else 'roc'}_multiclase", formato,
                 f"{titulo} · {nombre} OvR\n* Menos de 30 positivos o negativos")
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    for ax, pr in zip(ejes, (False, True), strict=True):
        _curva(ax, metricas, "tumor", pr)
    _guardar(fig, contexto, f"{carpeta}/curvas_tumorales", formato, f"{titulo} · ROC y precision–recall binaria")


def _figuraCostesErrores(modelos, sensibilidad, errores, contexto, carpeta, formato, titulo):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for modelo in modelos:
        puntos = [r for r in sensibilidad if r["modelo"] == modelo]
        ejes[0].plot([r["penalizacion"] for r in puntos], [r[BMC] for r in puntos], color=COLOR[modelo],
                     linestyle=TRAZO[modelo], marker="o")
    ejes[0].axvline(COSTE_PRINCIPAL, linestyle=":", color="#586775")
    ejes[0].set(xlabel="Coste de un tumor no detectado", ylabel="BMC (menor es mejor)",
               xticks=sorted({r["penalizacion"] for r in sensibilidad}), title="Sensibilidad · escenario principal en 5")
    _serie(ejes[1], list(NOMBRES_ERROR.values()), {m: [errores[m][k]["n"] for k in TIPOS_ERROR] for m in modelos},
           leyenda=False)
    ejes[1].set(xlabel="Imágenes", title="Tipos de error")
    _leyendaModelos(fig, modelos)
    _guardar(fig, contexto, f"{carpeta}/costes_y_errores", formato, titulo)


def _galerias(datos, tabla, modelo, contexto, formato, titulo):
    filas = {f["relative_path"]: f for f in datos.filas}
    for tipo in TIPOS_ERROR:
        ejemplos = seleccionarErrores(tabla, modelo, tipo)
        fig, ejes = plt.subplots(max(1, (len(ejemplos) + 3) // 4), 4 if ejemplos else 1,
                                 figsize=(13 if ejemplos else 6, 3.2 * max(1, (len(ejemplos) + 3) // 4)),
                                 squeeze=False, layout="constrained")
        for ax in ejes.flat:
            ax.set_axis_off()
        for ax, error in zip(ejes.flat, ejemplos):
            f = filas[error["relative_path"]]
            imagen = abrirOriginal(rutaImagen(Path(contexto.ruta_dataset), error["relative_path"]), f["sha256"])
            ax.imshow(ImageOps.exif_transpose(imagen), cmap="gray")
            ax.set_title(f"{error['diagnostico_real']} → {error['diagnostico_predicho']} · {error['probabilidad_predicha']:.1%}\n"
                         f"{f['plane_label']} · {f['width']} × {f['height']}", fontsize=9)
        if not ejemplos:
            ejes[0, 0].text(0.5, 0.5, "Sin errores de este tipo", ha="center", va="center", fontsize=12)
        _guardar(fig, contexto, f"{modelo}/ejemplos_{tipo}", formato, f"{titulo} · {NOMBRES_ERROR[tipo]}")


def graficarEvaluacion(datos, metricas, sensibilidad, tabla, errores, comunes, contexto, formato, seleccion):
    titulo = f"Test · {len(datos.rutas)} imágenes"
    id_modelo = f"{seleccion['preprocesamiento']['backbone']} {seleccion['id_configuracion']}"
    for modelo, m in metricas.items():
        etiqueta = id_modelo if modelo == "modelo_final" else ETIQUETAS[modelo]
        nombre = f"{etiqueta} · {titulo}"
        _figuraMatrices(m, contexto, modelo, formato, nombre)
        _resumen({modelo: m}, contexto, modelo, formato, nombre)
        _figurasCurvas({modelo: m}, contexto, modelo, formato, nombre)
        _figuraCostesErrores((modelo,), sensibilidad, errores, contexto, modelo, formato, nombre)
        _galerias(datos, tabla, modelo, contexto, formato, nombre)
    titulo = f"{titulo} · Modelo final {id_modelo}"
    _resumen(metricas, contexto, "comparaciones", formato, titulo)
    _figurasCurvas(metricas, contexto, "comparaciones", formato, titulo)
    _figuraCostesErrores(metricas, sensibilidad, errores, contexto, "comparaciones", formato, titulo)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.barh([r["situacion"] for r in comunes], [r["n"] for r in comunes], color="#476781")
    ax.invert_yaxis()
    ax.set_xlabel("Imágenes")
    for barra in ax.containers:
        ax.bar_label(barra, padding=2, fontsize=8)
    ax.margins(x=0.12)
    _guardar(fig, contexto, "comparaciones/aciertos_y_errores", formato, f"{titulo} · Aciertos y errores compartidos")

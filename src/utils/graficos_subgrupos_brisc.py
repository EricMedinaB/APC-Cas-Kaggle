"""Comparaciones por subgrupo con soportes y escalas comunes."""

import matplotlib.pyplot as plt
import numpy as np

from src.utils.graficos_brisc import COLORES_DIAGNOSTICO, mapaCalor
from src.utils.graficos_evaluacion_brisc import (
    ETIQUETAS, ROTULOS, _figurasCurvas, _guardar, _matriz, _serie, _leyendaModelos,
)
from src.utils.metricas_brisc import BMC
from src.utils.predicciones_brisc import MODELOS
from src.utils.resultados_evaluacion_brisc import avisoSoporte
from src.utils.utils_brisc import DIAGNOSTICOS, PLANOS

TITULOS = {"planos": "Plano anatómico", "resoluciones": "Resolución original", "geometria": "Orientación geométrica"}
ETIQUETAS_GRUPO = {**PLANOS, "cuadrada": "Cuadrada", "vertical": "Vertical", "horizontal": "Horizontal"}


def _nombre(grupo):
    return ETIQUETAS_GRUPO.get(grupo, grupo)


def _soportes(grupos, contexto, nombre, formato):
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    soportes = [g[MODELOS[0]]["soporte"] for g in grupos.values()]
    n = [sum(s.values()) for s in soportes]
    etiquetas = [f"{_nombre(g)} · n={total}{' *' if avisoSoporte(total) and total else ''}"
                 for g, total in zip(grupos, n, strict=True)]
    for ax, series in zip(ejes, (
        {d: [s[d] for s in soportes] for d in DIAGNOSTICOS},
        {"no_tumor": [s["no_tumor"] for s in soportes],
         "tumor": [total - s["no_tumor"] for s, total in zip(soportes, n, strict=True)]},
    ), strict=True):
        base = np.zeros(len(grupos))
        for d, valores in series.items():
            barras = ax.barh(etiquetas, valores, left=base, label=d, color=COLORES_DIAGNOSTICO.get(d, "#456b89"))
            ax.bar_label(barras, labels=[str(v) if v and v >= 0.045 * max(n) else "" for v in valores],
                         label_type="center", color="white", fontsize=8)
            base += valores
        ax.set_xlabel("Imágenes")
        ax.invert_yaxis()
        ax.legend(ncols=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _guardar(fig, contexto, f"{nombre}/soportes", formato, f"Test · {TITULOS[nombre]} · Composición (* n < 30)")


def _metricas(grupos, contexto, nombre, formato):
    fig, ejes = plt.subplots(1, 3, figsize=(17, 5.2), width_ratios=(1, 1.4, 1.6), layout="constrained")
    columnas = [f"{_nombre(g)}\n{ETIQUETAS[m]}" for g in grupos for m in MODELOS]
    valores = [r for g in grupos.values() for r in g.values()]
    for ax, atributos, titulo, tope, porcentaje in (
        (ejes[0], (BMC,), "BMC · menor es mejor", 4, False),
        (ejes[1], ("accuracy", "balanced_accuracy", "precision_macro", "f1_macro", "f2_macro",
                   "especificidad_macro", "auroc_macro", "average_precision_macro"),
         "Clasificación", 1, True),
        (ejes[2], ("sensibilidad_tumoral", "especificidad_binaria", "precision_binaria", "f1_binario"),
         "Detección", 1, True),
    ):
        a = np.array([[r[k] for r in valores] for k in atributos], dtype=float)
        nombres = [ROTULOS[k] for k in atributos] if porcentaje else [""]
        mapaCalor(fig, ax, a, nombres, columnas, titulo, vmax=tope)
        for (i, j), v in np.ndenumerate(a):
            rotulo = "N/D" if not np.isfinite(v) else f"{v:.0%}" if porcentaje else f"{v:.2f}"
            ax.text(j, i, rotulo, ha="center", va="center", fontsize=7,
                    color="white" if v > 0.63 * tope else "#17222a")
    _guardar(fig, contexto, f"{nombre}/metricas", formato, f"Test · {TITULOS[nombre]} · Métricas por modelo")

    fig, ejes = plt.subplots(1, len(grupos), figsize=(4.5 * len(grupos), 4.5), squeeze=False, layout="constrained")
    for ax, (grupo, resultados) in zip(ejes.flat, grupos.items(), strict=True):
        _serie(ax, ("Tumores omitidos", "Falsas alarmas", "Errores totales"), {
            m: [r["tumores_no_detectados"], r["falsas_alarmas_tumorales"], r["errores"]]
            for m, r in resultados.items()
        }, leyenda=False)
        r = resultados[MODELOS[0]]
        tumores = r["n"] - r["soporte"]["no_tumor"]
        denominadores = (tumores, r["soporte"]["no_tumor"], r["n"])
        for barras in ax.containers:
            ax.bar_label(barras, labels=[f"{int(barra.get_width())}/{n}" if n else "N/D" for barra, n in
                                         zip(barras, denominadores, strict=True)], padding=3, fontsize=7)
        ax.set(title=f"{_nombre(grupo)} · n={r['n']}", xlabel="Imágenes")
        max_errores = max(r["errores"] for r in valores)
        ax.set_xlim(0, max(1, max_errores * 1.35))
    _leyendaModelos(fig, MODELOS)
    _guardar(fig, contexto, f"{nombre}/errores_binarios", formato,
             f"Test · {TITULOS[nombre]} · Errores / soporte")

    fig, ejes = plt.subplots(1, len(grupos), figsize=(4.4 * len(grupos), 4.5), squeeze=False, layout="constrained")
    for ax, (grupo, resultados) in zip(ejes.flat, grupos.items(), strict=True):
        r = resultados[MODELOS[0]]
        etiquetas = [f"{d} (n={n}{'*' if avisoSoporte(n) and n else ''})" for d, n in r["soporte"].items()]
        _serie(ax, etiquetas, {m: list(r["por_clase"]["recall"].values()) for m, r in resultados.items()},
               porcentaje=True, leyenda=False)
        ax.set_title(_nombre(grupo))
    _leyendaModelos(fig, MODELOS)
    _guardar(fig, contexto, f"{nombre}/recall_por_diagnostico", formato,
             f"Test · {TITULOS[nombre]} · Recall por diagnóstico (* n < 30)")


def _confusionesPlanos(grupos, contexto, formato):
    for clave, clases in (("matriz_confusion", DIAGNOSTICOS), ("matriz_binaria", ("no_tumor", "tumor"))):
        fig, ejes = plt.subplots(len(grupos), len(MODELOS), figsize=(13, 10.5), layout="constrained")
        for (plano, resultados), ejes_fila in zip(grupos.items(), ejes, strict=True):
            for (modelo, r), ax in zip(resultados.items(), ejes_fila, strict=True):
                matriz = r[clave]
                _matriz(fig, ax, matriz["normalizada"], clases, f"{_nombre(plano)} · {ETIQUETAS[modelo]}",
                        porcentaje=True, vmax=1)
                for t, n in zip(ax.texts, np.ravel(matriz["absoluta"]), strict=True):
                    t.set_text(f"{n}\n{t.get_text()}")
        _guardar(fig, contexto, f"planos/{clave}", formato, "Test · Planos · Recuentos y fracciones por clase real")


def _diagnosticoPlano(grupos, contexto, formato):
    soportes = [[grupos[f"{d} / {p}"][MODELOS[0]]["n"] for p in PLANOS] for d in DIAGNOSTICOS]
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    mapaCalor(fig, ax, soportes, DIAGNOSTICOS, tuple(PLANOS.values()), "Soportes", vmax=max(1, np.max(soportes)))
    for (i, j), n in np.ndenumerate(soportes):
        ax.text(j, i, str(n), ha="center", va="center", color="white" if n > 0.64 * np.max(soportes) else "#17222a")
    _guardar(fig, contexto, "diagnostico_plano/soportes", formato, "Test · Diagnóstico × plano")
    for modelo in MODELOS:
        fig, ejes = plt.subplots(1, 3, figsize=(12, 4.7), layout="constrained")
        for ax, titulo, clave, porcentaje in (
            (ejes[0], "Recall exacto", "recall", True), (ejes[1], "Sensibilidad tumoral", "sensibilidad", True),
            (ejes[2], "Omisiones / falsas alarmas¹", "errores", False),
        ):
            a = []
            for d in DIAGNOSTICOS:
                fila = []
                for p in PLANOS:
                    m = grupos[f"{d} / {p}"][modelo]
                    valores = {"recall": m["por_clase"]["recall"][d], "sensibilidad": m["sensibilidad_tumoral"],
                               "errores": m["falsas_alarmas_tumorales"] if d == "no_tumor" else m["tumores_no_detectados"]}
                    fila.append(valores[clave])
                a.append(fila)
            tope = 1 if porcentaje else max(1, max(grupos[g][m]["errores"] for g in grupos for m in MODELOS))
            mapaCalor(fig, ax, a, DIAGNOSTICOS, tuple(PLANOS.values()), titulo, vmax=tope)
            for (i, j), v in np.ndenumerate(np.asarray(a, dtype=float)):
                n = soportes[i][j]
                valor = "N/D" if not np.isfinite(v) else f"{v:.0%}" if porcentaje else f"{v:g}"
                ax.text(j, i, f"{valor}\nn={n}{'*' if avisoSoporte(n) and n else ''}", ha="center", va="center",
                        fontsize=8, color="white" if v > 0.64 * tope else "#17222a")
        _guardar(fig, contexto, f"diagnostico_plano/{modelo}", formato,
                 f"Test · Diagnóstico × plano · {ETIQUETAS[modelo]}\n¹ Falsas alarmas en no_tumor · * n < 30")


def graficarSubgrupos(resultados, contexto, formato):
    for familia, titulo in TITULOS.items():
        grupos = resultados[familia]
        _soportes(grupos, contexto, familia, formato)
        _metricas(grupos, contexto, familia, formato)
        if familia in ("planos", "resoluciones"):
            for i, (grupo, metricas) in enumerate(grupos.items(), 1):
                n = next(iter(metricas.values()))["n"]
                _figurasCurvas(metricas, contexto, f"{familia}/grupo_{i}", formato,
                               f"Test · {titulo} · {_nombre(grupo)} (n={n})")
    _confusionesPlanos(resultados["planos"], contexto, formato)
    _diagnosticoPlano(resultados["diagnostico_plano"], contexto, formato)

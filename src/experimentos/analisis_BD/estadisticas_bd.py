"""Caracterización descriptiva de los metadatos de las particiones oficiales."""

from collections import Counter
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from models.mod_resultados import ResultadosEstadisticasBD
from src.experimentos.analisis_BD.resultados_eda import (
    barras, completitud, etiquetarRecuentos, manifestContexto, porcentaje, procedencia, publicarArtefactos,
    resumenNumerico, salidasPrevistas,
)
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.graficos_brisc import (
    COLORES_DIAGNOSTICO, COLORES_ESTADO, COLORES_PLANO, COLORES_SPLIT, guardarFigura, mapaCalor,
)
from src.utils.utils_brisc import (
    CAMPOS_MANIFEST, DIAGNOSTICOS, ESTRATOS, PLANOS, SPLITS, ManifestBRISC, estrato, geometria,
)

JSON = (
    "estadisticas_generales", "distribuciones_diagnosticos_planos", "estratificacion",
    "estadisticas_resoluciones", "estadisticas_proporciones", "estadisticas_tamanos_archivos",
    "completitud_metadatos", "resumen_estadisticas",
)
GRUPOS = {"split": SPLITS, "tumor_label": DIAGNOSTICOS, "plane_code": tuple(PLANOS)}
ORIENTACIONES = ("cuadrada", "horizontal", "vertical")
COLORES_ORIENTACION = dict(zip(ORIENTACIONES, ("#476781", "#a57b2f", "#745593")))
GEOMETRIA = ("width", "height", "pixeles")


def distribucion(valores, total: int, categorias=None) -> list[dict]:
    cuentas = Counter(valor for valor in valores if valor is not None)
    if categorias is None:
        categorias = sorted(cuentas, key=lambda valor: (-cuentas[valor], valor))
    return [{"valor": valor, "n": cuentas[valor], "porcentaje": porcentaje(cuentas[valor], total)}
            for valor in categorias]


def _distribucionesDiagnosticosPlanos(filas: list[dict]) -> dict:
    total = len(filas)
    diagnosticos = distribucion((r["tumor_label"] for r in filas), total, DIAGNOSTICOS)
    presentes = [r for r in diagnosticos if r["n"]]
    mayor = max(presentes, key=lambda r: r["n"], default=None)
    menor = min(presentes, key=lambda r: r["n"], default=None)
    por_plano = {}
    por_diagnostico = {}
    for clave, categorias, campo, otro_campo, otros in (
        (por_plano, PLANOS, "plane_code", "tumor_label", DIAGNOSTICOS),
        (por_diagnostico, DIAGNOSTICOS, "tumor_label", "plane_code", PLANOS),
    ):
        for categoria in categorias:
            grupo = [fila for fila in filas if fila[campo] == categoria]
            clave[categoria] = {"n": len(grupo), "categorias": distribucion(
                (fila[otro_campo] for fila in grupo), len(grupo), otros,
            )}
    return {
        "n": total, "diagnosticos": diagnosticos,
        "planos": distribucion((r["plane_code"] for r in filas), total, PLANOS),
        "conjunta": distribucion((estrato(r) for r in filas), total, ESTRATOS),
        "diagnosticos_dentro_de_plano": por_plano, "planos_dentro_de_diagnostico": por_diagnostico,
        "clase_mayoritaria": mayor, "clase_minoritaria_presente": menor,
        "ratio_mayoritaria_minoritaria": mayor["n"] / menor["n"] if menor else None,
        "clases_ausentes": [r["valor"] for r in diagnosticos if not r["n"]],
    }


def compararSplits(filas: list[dict]) -> dict:
    particiones = {split: [fila for fila in filas if fila["split"] == split] for split in SPLITS}
    resultado = {}
    for nombre, categorias, obtener in (
        ("diagnostico", DIAGNOSTICOS, lambda r: r["tumor_label"]),
        ("plano", PLANOS, lambda r: r["plane_code"]),
        ("diagnostico_plano", ESTRATOS, estrato),
    ):
        # La categoría faltante solo figura si existe. TV usa toda la masa de cada split.
        totales = {split: len(grupo) for split, grupo in particiones.items()}
        cuentas = {}
        for split, grupo in particiones.items():
            cuentas[split] = Counter(valor if valor in categorias else "desconocido"
                                     for valor in map(obtener, grupo))
        extra = ("desconocido",) if any(c["desconocido"] for c in cuentas.values()) else ()
        tabla = []
        for categoria in (*categorias, *extra):
            tr, te = (cuentas[split][categoria] for split in SPLITS)
            ptr, pte = porcentaje(tr, totales["train"]), porcentaje(te, totales["test"])
            tabla.append({
                "valor": categoria, "n_train": tr, "n_test": te, "pct_train": ptr, "pct_test": pte,
                "diferencia_pp_test_menos_train": pte - ptr if ptr is not None and pte is not None else None,
            })
        tv = sum(abs(r["diferencia_pp_test_menos_train"]) for r in tabla) / 200 if all(totales.values()) else None
        resultado[nombre] = {"denominadores": totales, "categorias": tabla, "distancia_variacion_total": tv}
    return resultado


def _ejemplos(filas: list[dict]) -> list[dict]:
    train = sorted((fila for fila in filas if fila["split"] == "train" and fila["relative_path"]),
                   key=lambda r: r["relative_path"])
    resoluciones = Counter(r["resolucion"] for r in train if r["resolucion"] is not None)
    ejemplos = []

    def anotar(fila, motivo):
        if fila is not None:
            campos = ("relative_path", "tumor_label", "plane_code", "resolucion", "proporcion", "aspect_ratio")
            ejemplos.append({"motivo": motivo, **{c: fila[c] for c in campos}})

    for categoria, _ in resoluciones.most_common(3):
        anotar(next(r for r in train if r["resolucion"] == categoria), "resolución frecuente en train")
    for categoria in sorted(resoluciones, key=lambda c: (resoluciones[c], c))[:3]:
        anotar(next(r for r in train if r["resolucion"] == categoria), "resolución poco frecuente en train")
    proporciones = [r for r in train if r["aspect_ratio"] is not None]
    anotar(min(proporciones, key=lambda r: r["aspect_ratio"], default=None), "proporción mínima en train")
    anotar(max(proporciones, key=lambda r: r["aspect_ratio"], default=None), "proporción máxima en train")
    for categoria in ESTRATOS:
        anotar(next((r for r in train if estrato(r) == categoria), None), "ejemplo del estrato " + categoria)
    return ejemplos


def calcularEstadisticas(manifest: ManifestBRISC) -> tuple[dict, list[dict]]:
    filas = []
    for fila, estados in zip(manifest.filas, manifest.estados, strict=True):
        valida = {c: valor if estados[c] == "valido" else None for c, valor in fila.items()}
        filas.append({**valida, **geometria(valida)})
    documentos = {clave: {"grupos": []} for clave in (JSON[0], JSON[3], JSON[4], JSON[5], JSON[6])}
    for longitud in range(len(GRUPOS) + 1):
        for campos in combinations(GRUPOS, longitud):
            for categorias in product(*(GRUPOS[c] for c in campos)):
                filtros = dict(zip(campos, categorias))
                indices = [i for i, fila in enumerate(filas) if all(fila[c] == v for c, v in filtros.items())]
                grupo = [filas[i] for i in indices]
                n = len(grupo)
                base = {"filtros": filtros, "n": n}
                distribuciones = {
                    c: distribucion((fila[c] for fila in grupo), n, ORIENTACIONES if c == "orientacion" else None)
                    for c in ("resolucion", "proporcion", "orientacion", "width", "height")
                }
                documentos[JSON[0]]["grupos"].append({
                    **base, "n_diagnosticos": len({r["tumor_label"] for r in grupo} - {None}),
                    "n_planos": len({r["plane_code"] for r in grupo} - {None}),
                    "secuencias": sorted({r["sequence"] for r in grupo} - {None}),
                    "n_resoluciones": len(distribuciones["resolucion"]),
                    "n_proporciones": len(distribuciones["proporcion"]),
                })
                documentos[JSON[3]]["grupos"].append({
                    **base, "resoluciones": distribuciones["resolucion"],
                    "anchuras": distribuciones["width"], "alturas": distribuciones["height"],
                    "descriptivos": {c: resumenNumerico(r[c] for r in grupo) for c in GEOMETRIA},
                })
                documentos[JSON[4]]["grupos"].append({
                    **base, "proporciones": distribuciones["proporcion"], "orientaciones": distribuciones["orientacion"],
                    "aspect_ratio": resumenNumerico(r["aspect_ratio"] for r in grupo),
                })
                documentos[JSON[5]]["grupos"].append({
                    **base, **{c: resumenNumerico(r[c] for r in grupo)
                               for c in ("file_size_bytes", "pixeles", "bytes_por_pixel")},
                })
                documentos[JSON[6]]["grupos"].append({
                    **base, "campos": completitud([manifest.estados[i] for i in indices], CAMPOS_MANIFEST),
                })
    documentos[JSON[1]] = {
        "denominadores": "Total del grupo o total de la categoría condicionante. Los campos ausentes o inválidos quedan fuera de los numeradores.",
        "global": _distribucionesDiagnosticosPlanos(filas),
        "por_split": {s: _distribucionesDiagnosticosPlanos([r for r in filas if r["split"] == s]) for s in SPLITS},
    }
    documentos[JSON[2]] = {
        "uso": "Caracterización descriptiva de la división oficial",
        "niveles": compararSplits(filas),
    }
    documentos[JSON[7]] = {
        "imagenes": len(filas), "n_por_split": {s: sum(r["split"] == s for r in filas) for s in SPLITS},
        "denominador_geometria": "Total de filas del grupo. Cada recuento excluye valores ausentes o inválidos.",
        "problemas_del_esquema": manifest.problemas, "ejemplos_train": _ejemplos(filas),
        "nota_tamano": "Bytes por píxel describe el archivo y sus dimensiones, sin significado clínico directo.",
    }
    return documentos, filas


def _graficarDistribuciones(documentos, contexto, formato):
    datos = documentos[JSON[1]]["global"]
    figura, ejes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    barras(ejes[0], DIAGNOSTICOS, [r["n"] for r in datos["diagnosticos"]], "Diagnóstico",
           colores=list(COLORES_DIAGNOSTICO.values()))
    barras(ejes[1], list(PLANOS.values()), [r["n"] for r in datos["planos"]], "Plano anatómico",
           colores=list(COLORES_PLANO.values()))
    conjunta = np.array([r["n"] for r in datos["conjunta"]]).reshape(len(DIAGNOSTICOS), len(PLANOS))
    mapaCalor(figura, ejes[2], conjunta, DIAGNOSTICOS, list(PLANOS.values()),
              "Diagnóstico y plano", vmax=max(1, conjunta.max()), unidad="Imágenes")
    for (i, j), n in np.ndenumerate(conjunta):
        ejes[2].text(j, i, str(n), ha="center", va="center",
                     color="white" if n > 0.6 * conjunta.max() else "#15222a")
    guardarFigura(figura, contexto, "diagnosticos_y_planos_oficiales", formato)

    figura, ejes = plt.subplots(3, 2, figsize=(12, 12), layout="constrained")
    figura.suptitle("Comparación descriptiva de las particiones oficiales")
    for axes, datos, nombre in zip(ejes, documentos[JSON[2]]["niveles"].values(),
                                   ("Diagnóstico", "Plano anatómico", "Diagnóstico y plano"), strict=True):
        tabla = datos["categorias"]
        y = np.arange(len(tabla))
        for i, split in enumerate(SPLITS):
            axes[0].barh(y + (i - 0.5) * 0.35, [r[f"pct_{split}"] or 0 for r in tabla], height=0.35,
                         color=COLORES_SPLIT[split], label=f"{split} (n={datos['denominadores'][split]})")
        nombres = [PLANOS.get(r["valor"], r["valor"]) for r in tabla]
        axes[0].set_yticks(y, nombres)
        axes[0].invert_yaxis()
        axes[0].set(title=nombre, xlabel="% del split")
        diferencias = [r["diferencia_pp_test_menos_train"] or 0 for r in tabla]
        barras(axes[1], nombres, diferencias, "Test menos train", "Puntos porcentuales",
               [COLORES_SPLIT["test" if v >= 0 else "train"] for v in diferencias])
        axes[1].axvline(0, color="#555555", linewidth=1)
    handles, labels = ejes[0, 0].get_legend_handles_labels()
    figura.legend(handles, labels, loc="outside lower center", ncols=2)
    guardarFigura(figura, contexto, "estratificacion_oficial", formato)


def _graficarGeometria(filas, contexto, formato):
    for campo, titulo in (("resolucion", "Resoluciones exactas (píxeles)"), ("proporcion", "Proporciones exactas")):
        frecuentes = distribucion((r[campo] for r in filas), len(filas))[:7]
        categorias = [r["valor"] for r in frecuentes]
        grupos = [(s, d) for s in SPLITS for d in DIAGNOSTICOS]
        espectro, recuentos, etiquetas = [], [], []
        for s, d in grupos:
            datos = [r[campo] for r in filas if (r["split"], r["tumor_label"]) == (s, d)]
            cuentas = Counter(datos)
            otros = sum(n for c, n in cuentas.items() if c is not None and c not in categorias)
            fila = [cuentas[c] for c in categorias] + [otros, cuentas[None]]
            recuentos.append(fila)
            espectro.append([porcentaje(n, len(datos)) for n in fila])
            etiquetas.append(f"{s} · {d} (n={len(datos):,})")
        figura, (ax, global_ax) = plt.subplots(1, 2, figsize=(14, 5.5), width_ratios=(2.5, 1), layout="constrained")
        imagen = mapaCalor(figura, ax, espectro, etiquetas, categorias + ["Otras", "Sin dato"],
                          f"{titulo} por split y diagnóstico", vmax=100, unidad="% de las imágenes de la fila")
        # Las celdas grises son grupos vacíos. Solo las frecuencias destacadas llevan texto.
        for (i, j), pct in np.ndenumerate(np.asarray(espectro, dtype=float)):
            if pct >= 5:
                r, g, b, _ = imagen.cmap(imagen.norm(pct))
                brillo = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(j, i, f"{recuentos[i][j]:,}\n{pct:.1f} %", ha="center", va="center",
                        color="#15222a" if brillo > 0.56 else "white", fontsize=8)
        barras(global_ax, categorias, [r["n"] for r in frecuentes], "Más frecuentes")
        global_ax.bar_label(global_ax.containers[0], padding=3)
        global_ax.set_xlim(0, max((r["n"] for r in frecuentes), default=1) * 1.22)
        global_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        guardarFigura(figura, contexto, f"{campo}_por_split_y_diagnostico", formato)

    figura, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for i, (campo, titulo, unidad) in enumerate((
        ("width", "Anchura", "Píxeles"), ("height", "Altura", "Píxeles"), ("relacion", "Geometría", ""),
    )):
        ax = axes[i]
        if campo == "relacion":
            for split in SPLITS:
                grupo = [r for r in filas if r["split"] == split and r["pixeles"] is not None]
                ax.scatter([r["width"] for r in grupo], [r["height"] for r in grupo], s=10, alpha=0.25,
                           color=COLORES_SPLIT[split], label=split, edgecolors="none")
            ax.set(title=titulo, xlabel="Anchura (px)", ylabel="Altura (px)")
            ax.legend()
        else:
            _histogramaSplits(ax, filas, campo, titulo, unidad)
    guardarFigura(figura, contexto, "dimensiones", formato)

    figura, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, (campo, titulo, unidad) in zip(axes, (
        ("file_size_bytes", "Tamaño del JPEG", "Bytes"), ("pixeles", "Número de píxeles", "Píxeles"),
        ("bytes_por_pixel", "Tamaño relativo", "Bytes por píxel"),
    ), strict=True):
        _histogramaSplits(ax, filas, campo, titulo, unidad)
    guardarFigura(figura, contexto, "tamanos_archivos", formato)


def _histogramaSplits(ax, filas, campo, titulo, unidad):
    valores = [r[campo] for r in filas if r[campo] is not None]
    bins = np.histogram_bin_edges(valores, bins=32)
    for split in SPLITS:
        datos = [r[campo] for r in filas if r["split"] == split and r[campo] is not None]
        if datos:
            ax.hist(datos, bins=bins, weights=np.full(len(datos), 100 / len(datos)), histtype="step",
                    linewidth=1.6, color=COLORES_SPLIT[split], label=split)
    ax.set(title=titulo, xlabel=unidad, ylabel="% de valores válidos del split")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def _graficarTargetTrain(distribucion_train, contexto, formato):
    figura, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    total = distribucion_train["n"]
    recuentos = [r["n"] for r in distribucion_train["diagnosticos"]]
    barras(ax, DIAGNOSTICOS, recuentos, f"Distribución del diagnóstico en train (n={total:,})",
           colores=list(COLORES_DIAGNOSTICO.values()))
    etiquetarRecuentos(ax, recuentos, total)
    guardarFigura(figura, contexto, "distribucion_target_train", formato)


def _graficarAspectRatio(train, contexto, formato):
    figura, ejes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
    figura.suptitle("Proporción geométrica en train")
    datos = [r["aspect_ratio"] for r in train if r["aspect_ratio"] is not None]
    no_cuadradas = [v for v in datos if v != 1]
    bajo, alto = min(datos + [0.9]), max(datos + [1.1])
    escala_log = alto / bajo > 4
    bins = np.geomspace(bajo, alto, 37) if escala_log else np.linspace(bajo, alto, 37)
    for ax, valores, titulo in zip(
        ejes, (datos, no_cuadradas),
        (f"Todas las proporciones (n={len(datos):,})", f"Imágenes no cuadradas (n={len(no_cuadradas):,})"),
        strict=True,
    ):
        if escala_log:
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        if valores:
            ax.hist(valores, bins=bins, weights=np.full(len(valores), 100 / len(datos)),
                    color=COLORES_SPLIT["train"])
        else:
            ax.text(0.5, 0.55, "Sin imágenes en este panel", transform=ax.transAxes, ha="center")
        ax.axvline(1, color="#666666", linestyle="--", label="1:1")
        ax.set(xlim=(bajo, alto), ylim=(0, None), title=titulo,
               xlabel="Anchura / altura   ·   vertical < 1   ·   horizontal > 1",
               ylabel="% del train con dimensiones válidas")
        ax.legend(loc="upper right")
    guardarFigura(figura, contexto, "aspect_ratio_train", formato)


def _graficarOrientacionTrain(grupos, contexto, formato):
    figura, (ax, tabla) = plt.subplots(1, 2, figsize=(11, 4), sharey=True,
                                     width_ratios=(2, 1), layout="constrained")
    figura.suptitle("Orientación geométrica por diagnóstico en train")
    por_clase = {g["filtros"]["tumor_label"]: g for g in grupos
                 if g["filtros"].get("split") == "train" and set(g["filtros"]) == {"split", "tumor_label"}}
    y = np.arange(len(DIAGNOSTICOS))
    recuentos = np.array([[r["n"] for r in por_clase[d]["orientaciones"]] for d in DIAGNOSTICOS])
    totales = recuentos.sum(axis=1)
    pct = np.divide(recuentos * 100, totales[:, None], out=np.zeros(recuentos.shape), where=totales[:, None] > 0)
    for j, orientacion in enumerate(ORIENTACIONES):
        ax.barh(y, pct[:, j], left=pct[:, :j].sum(axis=1), color=COLORES_ORIENTACION[orientacion],
                label=orientacion.capitalize())
        for i, total in enumerate(totales):
            texto = f"{pct[i, j]:.1f} %" if total else "—"
            tabla.text(j, i, texto, ha="center", va="center")
    ax.set_yticks(y, [f"{d} (n={n:,})" for d, n in zip(DIAGNOSTICOS, totales, strict=True)])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="% con dimensiones válidas dentro de cada diagnóstico")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    tabla.set(xlim=(-0.5, 2.5))
    tabla.set_xticks(range(len(ORIENTACIONES)), [o.capitalize() for o in ORIENTACIONES])
    tabla.xaxis.tick_top()
    tabla.tick_params(axis="both", length=0, labelleft=False)
    for borde in tabla.spines.values():
        borde.set_visible(False)
    guardarFigura(figura, contexto, "orientacion_geometrica_por_diagnostico_train", formato)


def _graficarCompletitud(datos, contexto, formato):
    figura, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    titulo = "Completitud de los metadatos"
    if all(v["valido"]["porcentaje"] == 100 for v in datos.values()):
        titulo += " · 100 % válidos en todos los atributos"
    elif all(v["valido"]["porcentaje"] is None for v in datos.values()):
        titulo += " · Sin registros"
    acumulado = np.zeros(len(datos))
    for estado, etiqueta in (("valido", "Válidos"), ("ausente", "Ausentes"), ("invalido", "Inválidos")):
        valores = [r[estado]["porcentaje"] or 0 for r in datos.values()]
        ax.barh(list(datos), valores, left=acumulado, color=COLORES_ESTADO[estado], label=etiqueta)
        acumulado += valores
    ax.invert_yaxis()
    ax.set(title=titulo, xlabel="% de filas por atributo", xlim=(0, 100))
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    guardarFigura(figura, contexto, "completitud_metadatos", formato)


class ExperimentoEstadisticasBD(ExperimentoBase):
    def obtenerSalidasPrevistas(self):
        return salidasPrevistas(json=JSON)

    def ejecutar(self, contexto) -> ResultadosEstadisticasBD:
        inicio = perf_counter()
        manifest = manifestContexto(contexto)
        documentos, filas = calcularEstadisticas(manifest)
        origen = procedencia(contexto, manifest)
        documentos[JSON[-1]]["procedencia"] = origen
        formato = self.parametros.formato_graficos
        _graficarDistribuciones(documentos, contexto, formato)
        _graficarGeometria(filas, contexto, formato)
        _graficarTargetTrain(documentos[JSON[1]]["por_split"]["train"], contexto, formato)
        _graficarAspectRatio([r for r in filas if r["split"] == "train"], contexto, formato)
        _graficarOrientacionTrain(documentos[JSON[4]]["grupos"], contexto, formato)
        _graficarCompletitud(documentos[JSON[6]]["grupos"][0]["campos"], contexto, formato)
        artefactos = publicarArtefactos(Path(contexto.directorio), origen, tablas={}, documentos=documentos)
        return ResultadosEstadisticasBD(duracion=perf_counter() - inicio, artefactos=artefactos)

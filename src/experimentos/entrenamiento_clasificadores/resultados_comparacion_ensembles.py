"""
Created on 10/12/2026
@author: Eric Medina

Evaluación por fold, tablas y figuras de la comparación de ensembles.
"""

from pathlib import Path
from time import perf_counter

import numpy as np

from models.mod_metricas_clasificacion import DEFINICIONES_METRICAS, EvaluacionComparativa
from src.utils.utils_comparacion import agregarMetricas, ordenarRankingComparativo
from src.utils.utils_evaluacion import _guardarFigura, calcularMetricas, coloresModelos
from src.utils.utils_predicciones import PrediccionesOOF


def evaluarPredicciones(
    referencia: PrediccionesOOF, probabilidades: np.ndarray, evaluacion: EvaluacionComparativa,
) -> dict:
    inicio = perf_counter()
    habilitadas = evaluacion.metricasHabilitadas()
    reales = referencia.arrays["indices_etiquetas_reales"]
    predichas = probabilidades.argmax(axis=1)

    def metricas(etiquetas, predicciones, probs):
        resultados = calcularMetricas(etiquetas, predicciones, probs, referencia.vocabulario, habilitadas)
        # Los NPZ permiten reconstruir las curvas sin repetir sus puntos en cada informe.
        for resultado in resultados.values():
            resultado.pop("curvas", None)
            resultado.pop("ejes", None)
        return resultados

    folds = [
        {
            "fold": fold, "imagenes_validacion": len(filas),
            "pacientes_validacion": len(np.unique(referencia.arrays["id_paciente"][filas])),
            "estado": "completo",
            "metricas": metricas(reales[filas], predichas[filas], probabilidades[filas]),
        }
        for fold, filas in referencia.filas_folds.items()
    ]
    metrica = evaluacion.metrica_seleccion
    for fold in folds:
        if DEFINICIONES_METRICAS[metrica].reducir(fold["metricas"][metrica]) is None:
            fold["error"] = f"{metrica}: métrica de selección indefinida en el fold {fold['fold']}"
    agregadas = agregarMetricas(folds, habilitadas, referencia.vocabulario)
    valida = agregadas[metrica]["folds_validos"] == len(folds)
    return {
        "resultados_folds": folds, "resultados_agregados": agregadas,
        "metricas_oof_conjuntas": metricas(reales, predichas, probabilidades),
        "estado": "completo", "valida_ranking": valida,
        "motivo_exclusion_ranking": None if valida else "Métrica principal indefinida en uno o más folds",
        "tiempo_evaluacion_segundos": perf_counter() - inicio,
    }


def crearRanking(resultados: list[dict], metrica: str) -> tuple[list[dict], dict]:
    ranking = ordenarRankingComparativo(resultados, metrica, "id")
    individuales = {r["id"]: r for r in ranking if r["tipo"] == "individual"}
    ensembles = [r for r in ranking if r["tipo"] == "ensemble"]
    for posicion, ensemble in enumerate(ensembles, 1):
        ensemble["posicion_ensembles"] = posicion
        componentes = [individuales[id_] for id_ in ensemble["miembros"] if id_ in individuales]
        if componentes:
            mejor = min(componentes, key=lambda r: r["posicion_global"])
            diferencia = (
                ensemble["resultados_agregados"][metrica]["media"] - mejor["resultados_agregados"][metrica]["media"]
            )
            ensemble["mejor_componente"] = mejor["id"]
            ensemble["mejora_sobre_mejor_componente"] = (
                diferencia if DEFINICIONES_METRICAS[metrica].direccion == "maximizar" else -diferencia
            )
    return ranking, {
        "mejor_individual": next(iter(individuales), None),
        "mejor_ensemble": ensembles[0]["id"] if ensembles else None,
        "mejor_global": ranking[0]["id"] if ranking else None,
    }


COLUMNAS_CANDIDATO = (
    "id", "tipo", "miembros", "numero_miembros", "estado", "valida_ranking", "motivo_exclusion_ranking",
)
COLUMNAS_FOLD = ("fold", "imagenes_validacion", "pacientes_validacion", "estado_fold", "error", "oof", "resultados")
COLUMNAS_RANKING = (
    "posicion_global", "posicion_ensembles", "empate_metrica_seleccion", "mejor_componente",
    "mejora_sobre_mejor_componente",
)


def _columnasCandidato(resultado: dict) -> dict:
    fila = {clave: resultado.get(clave) for clave in COLUMNAS_CANDIDATO}
    fila["miembros"] = " + ".join(resultado["miembros"])
    return fila


def filasRanking(resultados: list[dict]) -> list[dict]:
    return [
        {
            **_columnasCandidato(r),
            **{campo: r.get(campo) for campo in COLUMNAS_RANKING},
            **{f"{metrica}_{campo}": valor[campo]
               for metrica, valor in r["resultados_agregados"].items()
               for campo in ("media", "desviacion_estandar", "minimo", "maximo", "folds_validos") if campo in valor},
        }
        for r in resultados
    ]


def filasFolds(resultados: list[dict]) -> list[dict]:
    filas = []
    for resultado in resultados:
        descripcion = resultado.get("metadata_oof", {})
        clasificador = descripcion.get("clasificador")
        for fold in resultado["resultados_folds"]:
            metricas = fold.get("metricas", {})
            filas.append({
                **_columnasCandidato(resultado),
                "fold": fold["fold"], "imagenes_validacion": fold.get("imagenes_validacion"),
                "pacientes_validacion": fold.get("pacientes_validacion"), "estado_fold": fold["estado"],
                "error": fold.get("error"),
                "oof": resultado.get("artefactos", {}).get("predicciones_oof"),
                "resultados": resultado.get("artefactos", {}).get("resultados"),
                "backbone": descripcion.get("backbone"),
                "clasificador": clasificador.get("tipo") if isinstance(clasificador, dict) else clasificador,
                "semilla_base": descripcion.get("semilla_base"),
                **{m: DEFINICIONES_METRICAS[m].reducir(v) for m, v in metricas.items() if DEFINICIONES_METRICAS[m].escalar},
                **{f"{m}_clase_{c}": valor for m, v in metricas.items() for c, valor in v.get("por_clase", {}).items()},
            })
    return filas


def graficarComparacion(
    ranking: list[dict], diversidad: dict, metrica: str, limite: int, directorio: Path, mostrar: bool,
) -> list[str]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    directorio.mkdir(parents=True, exist_ok=True)
    ensembles = [r for r in ranking if r["tipo"] == "ensemble"]
    seleccion = ranking[:limite]
    if limite > 1 and len({r["tipo"] for r in seleccion}) == 1:
        alternativo = next((r for r in ranking if r["tipo"] != seleccion[0]["tipo"]), None)
        if alternativo is not None:
            seleccion[-1] = alternativo
    definicion = DEFINICIONES_METRICAS[metrica]
    magnitud = f"{definicion.nombre} (media de folds, {definicion.direccion})"
    colores_tipo = {"individual": "#286097", "ensemble": "#197364"}
    archivos = []

    for nombre, titulo, candidatos in (
        ("ranking_ensembles", "Ranking de ensembles", ensembles[:limite]),
        ("comparacion_individuales_ensembles", "Comparación de individuales y ensembles", seleccion),
    ):
        figura, eje = plt.subplots(figsize=(8, max(2.8, 1.65 + 0.34 * len(candidatos))), layout="constrained")
        if candidatos:
            etiquetas = []
            mejor_individual = next((r["id"] for r in candidatos if r["tipo"] == "individual"), None)
            for i, resultado in enumerate(candidatos):
                valores = resultado["resultados_agregados"][metrica]
                eje.errorbar(valores["media"], i, xerr=valores["desviacion_estandar"], fmt="o", capsize=3,
                             color=colores_tipo[resultado["tipo"]])
                etiquetas.append(resultado["id"] + (" ★" if resultado["id"] == mejor_individual else ""))
            eje.set_yticks(range(len(candidatos)), etiquetas)
            eje.invert_yaxis()
            eje.grid(axis="x", alpha=0.25)
            tipos = dict.fromkeys(r["tipo"] for r in candidatos)
            eje.legend(handles=[
                Line2D([], [], color=colores_tipo[t], marker="o", linestyle="", label=t.capitalize())
                for t in tipos
            ], title="Punto: media · Barra: DE muestral", loc="best")
        else:
            eje.text(0.5, 0.5, "Sin resultados comparables", transform=eje.transAxes, ha="center")
        eje.set(title=titulo, xlabel=magnitud)
        archivos.append(_guardarFigura(figura, directorio / f"{nombre}.png", mostrar))

    figura, eje = plt.subplots(figsize=(9, 4.8), layout="constrained")
    colores = coloresModelos([r["id"] for r in seleccion])
    for i, resultado in enumerate(seleccion):
        folds = resultado["resultados_folds"]
        valores = resultado["resultados_agregados"][metrica]["valores_folds"]
        x = np.arange(len(folds)) + 0.65 * ((i + 0.5) / len(seleccion) - 0.5)
        eje.scatter(x, valores, label=resultado["id"], color=colores[resultado["id"]],
                    marker="o" if resultado["tipo"] == "ensemble" else "s")
    if seleccion:
        folds = seleccion[0]["resultados_folds"]
        eje.set_xticks(range(len(folds)), [fila["fold"] for fila in folds])
        eje.legend(bbox_to_anchor=(1, 1), loc="upper left")
        eje.grid(alpha=0.25)
    else:
        eje.text(0.5, 0.5, "Sin resultados comparables", transform=eje.transAxes, ha="center")
    eje.set(title="Rendimiento por fold", xlabel="Fold de validación", ylabel=definicion.nombre)
    archivos.append(_guardarFigura(figura, directorio / "rendimiento_folds.png", mostrar))

    ids = diversidad["predictores"][:limite]
    lado = max(4.5, 0.4 * len(ids) + 2.5)
    figura, eje = plt.subplots(figsize=(lado, lado), layout="constrained")
    if ids:
        matriz = np.asarray(diversidad["desacuerdo"], dtype=float)[:len(ids), :len(ids)]
        imagen = eje.imshow(np.ma.masked_invalid(matriz), vmin=0, vmax=1, cmap=plt.get_cmap("viridis").with_extremes(bad="#d0d0d0"))
        eje.set_xticks(range(len(ids)), ids, rotation=45, ha="right")
        eje.set_yticks(range(len(ids)), ids)
        figura.colorbar(imagen, ax=eje, label="Proporción de imágenes con predicciones diferentes")
    else:
        eje.text(0.5, 0.5, "Sin predictores alineados", transform=eje.transAxes, ha="center")
    eje.set_title("Desacuerdo entre predictores")
    archivos.append(_guardarFigura(figura, directorio / "desacuerdo_predictores.png", mostrar))
    return archivos

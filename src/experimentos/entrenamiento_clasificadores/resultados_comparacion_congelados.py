"""
Created on 09/12/2026
@author: Eric Medina

Agregación por configuración, ranking y visualizaciones de la comparación.
"""

from collections import Counter
from math import nan
from pathlib import Path

import numpy as np

from models.mod_metricas_clasificacion import DEFINICIONES_METRICAS
from src.utils.utils_comparacion import agregarMetricas, claveRanking, ordenarRankingComparativo
from src.utils.utils_evaluacion import _guardarFigura, coloresModelos


def ordenarRanking(resultados: list[dict], metrica: str) -> list[dict]:
    validos = ordenarRankingComparativo(resultados, metrica, "id_configuracion")
    entradas, tipos = Counter(), Counter()
    for resultado in validos:
        entrada = resultado["entrada_backbone"]
        grupo = (entrada, resultado["clasificador"]["tipo"])
        entradas[entrada] += 1
        tipos[grupo] += 1
        resultado.update({
            "posicion_backbone": entradas[entrada],
            "posicion_backbone_clasificador": tipos[grupo],
        })
    return validos


def columnasConfiguracion(resultado: dict) -> dict:
    clasificador = resultado["clasificador"]
    return {
        "id_configuracion": resultado["id_configuracion"],
        "entrada_backbone": resultado["entrada_backbone"],
        "backbone": resultado["backbone"],
        "checkpoint_preentrenado": resultado.get("pesos", {}).get("identificador", resultado["preprocesamiento"]["pesos"]),
        "sha256_checkpoint_preentrenado": resultado.get("pesos", {}).get("sha256"),
        "clasificador": clasificador["tipo"],
        "capas_ocultas": " × ".join(map(str, clasificador.get("capas_ocultas", []))),
        **{campo: clasificador.get(campo) for campo in ("activacion", "dropout", "normalizacion", "bias")},
        **resultado["hiperparametros"], "optimizador": resultado["optimizador"]["tipo"],
    }


def filasRanking(resultados: list[dict]) -> list[dict]:
    return [{
        **columnasConfiguracion(r),
        **{campo: r.get(campo) for campo in (
            "estado", "valida_ranking", "posicion_global", "posicion_backbone",
            "posicion_backbone_clasificador", "empate_metrica_seleccion",
        )},
        **{campo: sum(f.get(campo) or 0 for f in r["resultados_folds"])
           for campo in ("tiempo_entrenamiento_segundos", "tiempo_evaluacion_segundos")},
        "parametros_entrenables": next((
            f["parametros_entrenables"] for f in r["resultados_folds"] if "parametros_entrenables" in f
        ), None),
        **{f"{metrica}_{campo}": valor[campo]
           for metrica, valor in r["resultados_agregados"].items()
           for campo in ("media", "desviacion_estandar", "minimo", "maximo", "folds_validos") if campo in valor},
    } for r in resultados]


def filasFolds(resultados: list[dict]) -> list[dict]:
    return [{
        **columnasConfiguracion(r),
        **{campo: fold.get(campo) for campo in (
            "fold", "id_modelo", "semilla_efectiva", "imagenes_train", "pacientes_train", "imagenes_validacion", "pacientes_validacion",
            "epocas_completadas", "parametros_entrenables", "tiempo_entrenamiento_segundos", "tiempo_evaluacion_segundos",
            "estado", "estado_entrenamiento", "estado_evaluacion", "error", "checkpoint",
        )},
        **{metrica: DEFINICIONES_METRICAS[metrica].reducir(valor)
           for metrica, valor in fold.get("metricas", {}).items() if DEFINICIONES_METRICAS[metrica].escalar},
    } for r in resultados for fold in r["resultados_folds"]]


def graficarComparacion(
    ranking: list[dict], resultados: list[dict], metrica: str, limite: int, directorio: Path, mostrar: bool,
) -> list[str]:
    import matplotlib.pyplot as plt

    directorio.mkdir(parents=True, exist_ok=True)
    archivos = []
    mejores = ranking[:limite]
    rotulo = DEFINICIONES_METRICAS[metrica].nombre
    etiqueta = lambda r: f"{r['id_configuracion']} · {r['entrada_backbone']} · {r['clasificador']['tipo']}"
    comunes = {"alpha": 0.3}

    figura, eje = plt.subplots(figsize=(9, min(18, max(3, len(mejores) * 0.4))))
    if mejores:
        y = np.arange(len(mejores))
        eje.errorbar(
            [r["resultados_agregados"][metrica]["media"] for r in mejores], y,
            xerr=[r["resultados_agregados"][metrica]["desviacion_estandar"] for r in mejores],
            fmt="o", capsize=3,
        )
        eje.set_yticks(y, [etiqueta(r) for r in mejores])
        eje.invert_yaxis()
    else:
        eje.text(0.5, 0.5, "Sin configuraciones válidas", ha="center", transform=eje.transAxes)
    eje.set(title="Media y desviación estándar entre folds", xlabel=rotulo)
    eje.grid(axis="x", **comunes)
    archivos.append(_guardarFigura(figura, directorio / "ranking_configuraciones.png", mostrar))

    grupos = {}
    for r in ranking:
        grupos.setdefault((r["entrada_backbone"], r["clasificador"]["tipo"]), r)
    visibles = dict(list(grupos.items())[:limite])
    entradas = list(dict.fromkeys(
        [entrada for entrada, _ in visibles] + [r["entrada_backbone"] for r in resultados],
    ))[:limite]
    tipos = sorted({r["clasificador"]["tipo"] for r in resultados})
    matriz = np.full((len(entradas), len(tipos)), np.nan)
    for (entrada, tipo), r in visibles.items():
        matriz[entradas.index(entrada), tipos.index(tipo)] = r["resultados_agregados"][metrica]["media"]
    figura, eje = plt.subplots(figsize=(7, min(18, max(3, len(entradas) * 0.4))))
    mapa = eje.imshow(np.ma.masked_invalid(matriz), aspect="auto", cmap="Blues")
    figura.colorbar(mapa, ax=eje, label=rotulo)
    eje.set_xticks(range(len(tipos)), tipos)
    eje.set_yticks(range(len(entradas)), entradas)
    eje.set(title=f"Mejor {rotulo} medio por entrada y clasificador")
    for (fila, columna), valor in np.ndenumerate(matriz):
        grupo = entradas[fila], tipos[columna]
        texto = "—" if grupo in grupos else "N/D"
        if np.isfinite(valor):
            texto = f"{valor:.3f}"
        eje.text(columna, fila, texto, ha="center", va="center",
                 color="white" if np.isfinite(valor) and mapa.norm(valor) > 0.6 else "black")
    archivos.append(_guardarFigura(figura, directorio / "backbones_clasificadores.png", mostrar))

    figura, eje = plt.subplots(figsize=(9, 4.5))
    colores = coloresModelos([r["id_configuracion"] for r in mejores])
    for r in mejores:
        valores = r["resultados_agregados"][metrica]["valores_folds"]
        eje.plot(range(1, len(valores) + 1), [v if v is not None else nan for v in valores],
                 marker="o", color=colores[r["id_configuracion"]], label=etiqueta(r))
    eje.set_xticks([fold["fold"] for fold in resultados[0]["resultados_folds"]])
    eje.set(title="Rendimiento por fold", xlabel="Fold de validación", ylabel=rotulo)
    eje.grid(**comunes)
    if mejores:
        eje.legend(bbox_to_anchor=(1, 1), loc="upper left")
    archivos.append(_guardarFigura(figura, directorio / "rendimiento_folds.png", mostrar))

    figura, eje = plt.subplots(figsize=(9, 4.5))
    candidatos = [r for r in ranking if r["posicion_backbone"] == 1][:limite]
    if not candidatos:
        candidatos = [
            r for r in resultados if any(f["historial"]["perdida_train"] for f in r["resultados_folds"])
        ][:limite]
    colores = coloresModelos([r["id_configuracion"] for r in candidatos])
    for r in candidatos:
        for i, fold in enumerate(f for f in r["resultados_folds"] if f["historial"]["perdida_train"]):
            perdidas = fold["historial"]["perdida_train"]
            eje.plot(range(1, len(perdidas) + 1), perdidas, alpha=0.65,
                     color=colores[r["id_configuracion"]], label=etiqueta(r) if i == 0 else None)
    eje.set(title="Pérdida de entrenamiento por fold", xlabel="Época", ylabel="Entropía cruzada ponderada")
    eje.grid(**comunes)
    if candidatos:
        eje.legend(bbox_to_anchor=(1, 1), loc="upper left")
    archivos.append(_guardarFigura(figura, directorio / "curvas_entrenamiento.png", mostrar))
    return archivos

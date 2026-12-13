"""Publicación de artefactos científicos y convenciones gráficas del EDA."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from models.mod_artefactos import Artefacto, EspecificacionArtefacto
from src.experimentos.contexto_experimento import ContextoExperimento
from src.utils.archivos import guardarCSV, guardarDatosJSON
from src.utils.graficos_brisc import COLOR_GENERAL
from src.utils.reproducibilidad import sha256Archivo
from src.utils.utils_brisc import ManifestBRISC, cargarManifest


def manifestContexto(contexto: ContextoExperimento) -> ManifestBRISC:
    if contexto.ruta_manifest is None:
        raise ValueError("Se requiere ruta_manifest en la configuración común del pipeline.")
    return cargarManifest(contexto.ruta_manifest, contexto.hash_manifest)


def procedencia(contexto: ContextoExperimento, manifest: ManifestBRISC) -> dict:
    return {"sha256_manifest": manifest.sha256, "sha256_dataset": contexto.hash_dataset}


def salidasPrevistas(*, csv=(), json=()) -> dict[str, EspecificacionArtefacto]:
    return {
        **{clave: EspecificacionArtefacto(tipo="csv") for clave in csv},
        **{clave: EspecificacionArtefacto(tipo="json") for clave in json},
        "graficos": EspecificacionArtefacto(tipo="directorio"),
    }


def publicarArtefactos(
    directorio: Path, origen: dict, *, tablas: dict[str, pd.DataFrame],
    documentos: dict[str, dict], metadata_tablas: dict | None = None,
) -> dict[str, Artefacto]:
    artefactos = {}
    for clave, tabla in tablas.items():
        ruta = directorio / f"{clave}.csv"
        guardarCSV(tabla, ruta)
        artefactos[clave] = Artefacto(
            tipo="csv", ruta=ruta,
            metadata={**origen, "sha256": sha256Archivo(ruta), **(metadata_tablas or {}).get(clave, {})},
        )
    for clave, documento in documentos.items():
        ruta = directorio / f"{clave}.json"
        guardarDatosJSON(documento, ruta)
        artefactos[clave] = Artefacto(tipo="json", ruta=ruta, metadata=origen)
    artefactos["graficos"] = Artefacto(tipo="directorio", ruta=directorio / "graficos", metadata=origen)
    return artefactos


def porcentaje(n: int, total: int) -> float | None:
    return 100 * n / total if total else None


def resumenNumerico(valores) -> dict:
    serie = np.asarray(list(valores), dtype=float)
    validos = serie[np.isfinite(serie)]
    if not validos.size:
        return dict(n_validos=0, n_ausentes=len(serie), minimo=None, maximo=None,
                    media=None, mediana=None, desviacion=None, percentiles={})
    puntos = (5, 25, 50, 75, 95)
    return {
        "n_validos": int(validos.size), "n_ausentes": int(serie.size - validos.size),
        "minimo": float(validos.min()), "maximo": float(validos.max()),
        "media": float(validos.mean()), "mediana": float(np.median(validos)),
        "desviacion": float(validos.std()),
        "percentiles": dict(zip(map(str, puntos), np.percentile(validos, puntos).tolist())),
    }


def completitud(estados: list[dict[str, str]], campos: tuple[str, ...]) -> dict:
    resultado = {}
    for campo in campos:
        conteo = Counter(estado[campo] for estado in estados)
        resultado[campo] = {
            estado: {"n": conteo[estado], "porcentaje": porcentaje(conteo[estado], len(estados))}
            for estado in ("valido", "ausente", "invalido")
        }
    return resultado


def barras(ax, etiquetas, valores, titulo, unidad="Imágenes", colores=COLOR_GENERAL) -> None:
    ax.barh(list(etiquetas), list(valores), color=colores)
    ax.invert_yaxis()
    ax.set(title=titulo, xlabel=unidad)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def etiquetarRecuentos(ax, valores: Sequence[int], total: int) -> None:
    """Anota recuentos y porcentajes al final de las barras horizontales."""
    etiquetas = [f"{n:,} · {porcentaje(n, total):.2f} %" if total else f"{n:,} · —" for n in valores]
    ax.bar_label(ax.containers[0], labels=etiquetas, padding=4)
    ax.set_xlim(0, max(1, max(valores, default=0)) * 1.45)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

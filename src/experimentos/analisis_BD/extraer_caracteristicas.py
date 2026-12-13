"""Descriptores visuales fijos e independientes para cada imagen de train."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import sobel

from models.mod_experimentos import ENTRADA_CARACTERISTICAS
from models.mod_resultados import ResultadosExtraerCaracteristicas
from src.experimentos.analisis_BD.resultados_eda import (
    COLOR_GENERAL, barras, guardarFigura, manifestContexto,
    procedencia, publicarArtefactos, resumenNumerico, salidasPrevistas,
)
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.utils_brisc import ERRORES_IMAGEN, UMBRAL_OSCURO, abrirJPEG, rutaImagen

LADO_MAYOR = 256
NIVELES_GLCM = 16
DESPLAZAMIENTOS_GLCM = ((0, 1), (1, 0), (1, 1), (1, -1))
UMBRAL_GRADIENTE = 20.0
VERSION_CARACTERISTICAS = "brisc-visuales-v1"
FAMILIAS = {
    "intensidades": ("intensidad_media", "intensidad_desviacion", "intensidad_mediana",
                     "intensidad_p05", "intensidad_p25", "intensidad_p75", "intensidad_p95"),
    "contraste_y_entropia": ("intensidad_ric", "contraste_p05_p95", "entropia"),
    "fondo_y_region_no_oscura": ("fraccion_negra", "fraccion_oscura", "fraccion_blanca", "fraccion_no_oscura",
                                "region_media", "region_desviacion", "region_entropia"),
    "textura": ("glcm_contraste", "glcm_homogeneidad", "glcm_energia", "glcm_correlacion"),
    "gradientes": ("gradiente_medio", "gradiente_desviacion", "densidad_contornos"),
}
CARACTERISTICAS = tuple(c for familia in FAMILIAS.values() for c in familia)
CONFIGURACION = {
    "version": VERSION_CARACTERISTICAS, "grises": "Pillow L, intensidad de 0 a 255",
    "umbral_oscuro": UMBRAL_OSCURO, "lado_mayor_px": LADO_MAYOR, "interpolacion": "bilineal",
    "glcm_niveles": NIVELES_GLCM, "glcm_desplazamientos_fila_columna": DESPLAZAMIENTOS_GLCM,
    "glcm_agregacion": "GLCM simétrica normalizada por desplazamiento, media de medidas válidas",
    "gradiente": "Sobel por eje / 8, solo píxeles interiores",
    "umbral_densidad_contornos": UMBRAL_GRADIENTE, "entropia": "Shannon base 2",
}
JSON = ("estadisticas_caracteristicas", "resumen_caracteristicas")


def _entropia(pixeles: np.ndarray) -> float:
    histograma = np.bincount(pixeles.ravel(), minlength=256)
    probabilidades = histograma[histograma > 0] / pixeles.size
    return float(-np.sum(probabilidades * np.log2(probabilidades)))


def _textura(pixeles: np.ndarray) -> dict:
    cuantizado = pixeles.astype(np.int16) // (256 // NIVELES_GLCM)
    altura, ancho = cuantizado.shape
    niveles = np.arange(NIVELES_GLCM)
    diferencias = np.square(niveles[:, None] - niveles)
    muestras = []
    for dy, dx in DESPLAZAMIENTOS_GLCM:
        if altura <= dy or ancho <= abs(dx):
            continue
        origen = cuantizado[:altura - dy, max(0, -dx):min(ancho, ancho - dx)]
        destino = cuantizado[dy:, max(0, dx):min(ancho, ancho + dx)]
        parejas = origen.ravel() * NIVELES_GLCM + destino.ravel()
        matriz = np.bincount(parejas, minlength=NIVELES_GLCM ** 2).reshape(NIVELES_GLCM, NIVELES_GLCM)
        prob = (matriz + matriz.T) / (2 * origen.size)
        marginal = prob.sum(axis=0)
        centrados = niveles - marginal @ niveles
        varianza = marginal @ np.square(centrados)
        muestras.append((
            float(np.sum(diferencias * prob)), float(np.sum(prob / (1 + diferencias))),
            float(np.linalg.norm(prob)),
            float(np.clip((centrados @ prob @ centrados) / varianza, -1, 1)) if varianza > 0 else None,
        ))
    resultado = {}
    for i, clave in enumerate(FAMILIAS["textura"]):
        validas = [r[i] for r in muestras if r[i] is not None]
        resultado[clave] = float(np.mean(validas)) if validas else None
    return resultado


def calcularCaracteristicas(gris: Image.Image) -> dict:
    """Mide intensidad original y descriptores espaciales en escala de píxeles fija."""
    original = np.asarray(gris, dtype=np.uint8)
    histograma = np.bincount(original.ravel(), minlength=256)
    acumulado = np.cumsum(histograma)
    posiciones = (original.size - 1) * np.array([0.05, 0.25, 0.50, 0.75, 0.95])
    inferiores = np.floor(posiciones).astype(int)
    a = np.searchsorted(acumulado, inferiores, side="right")
    b = np.searchsorted(acumulado, np.ceil(posiciones).astype(int), side="right")
    p05, p25, p50, p75, p95 = (a + (b - a) * (posiciones - inferiores)).tolist()
    region = original[original > UMBRAL_OSCURO]
    medidas = {
        "intensidad_media": float(original.mean()), "intensidad_desviacion": float(original.std()),
        "intensidad_mediana": p50, "intensidad_p05": p05, "intensidad_p25": p25,
        "intensidad_p75": p75, "intensidad_p95": p95,
        "intensidad_ric": p75 - p25, "contraste_p05_p95": p95 - p05, "entropia": _entropia(original),
        "fraccion_negra": float(histograma[0] / original.size),
        "fraccion_oscura": float((original.size - region.size) / original.size),
        "fraccion_blanca": float(histograma[255] / original.size),
        "fraccion_no_oscura": float(region.size / original.size),
        "region_media": float(region.mean()) if region.size else None,
        "region_desviacion": float(region.std()) if region.size else None,
        "region_entropia": _entropia(region) if region.size else None,
    }
    escala = LADO_MAYOR / max(gris.size)
    tamano = tuple(max(1, round(dimension * escala)) for dimension in gris.size)
    espacial = np.asarray(gris.resize(tamano, Image.Resampling.BILINEAR))
    medidas.update(_textura(espacial))
    if min(espacial.shape) < 3:
        medidas.update(dict.fromkeys(FAMILIAS["gradientes"]))
    else:
        plano = espacial.astype(np.float32)
        gx = sobel(plano, axis=1)[1:-1, 1:-1]
        gy = sobel(plano, axis=0)[1:-1, 1:-1]
        magnitud = np.hypot(gx, gy) / 8
        medidas.update(gradiente_medio=float(magnitud.mean()), gradiente_desviacion=float(magnitud.std()),
                       densidad_contornos=float(np.mean(magnitud >= UMBRAL_GRADIENTE)))
    return medidas


def extraerTrain(raiz: Path, train: list[dict]) -> tuple[list[dict], list[dict]]:
    filas, incidencias = [], []
    for fila in train:
        relativa = fila["relative_path"]
        if fila.get("split") != "train" or not relativa.startswith("train/"):
            raise ValueError(f"La extracción visual solo acepta imágenes de train: {relativa}")
    for fila in train:
        relativa = fila["relative_path"]
        try:
            ruta = rutaImagen(raiz, relativa)
            contenido = ruta.read_bytes()
            if sha256(contenido).hexdigest() != fila["sha256"]:
                raise ValueError("El SHA-256 del archivo no coincide con un hash válido del manifest.")
            gris = abrirJPEG(contenido)
        except ERRORES_IMAGEN as error:
            incidencias.append({"relative_path": relativa, "motivo": str(error)})
            medidas = dict.fromkeys(CARACTERISTICAS)
        else:
            medidas = calcularCaracteristicas(gris)
        filas.append({"relative_path": relativa, **medidas})
    return filas, incidencias


def _ejemplos(filas: list[dict]) -> list[dict]:
    ejemplos = []
    for campo in ("intensidad_media", "entropia", "fraccion_oscura", "glcm_contraste", "gradiente_medio"):
        ordenadas = sorted((r for r in filas if r[campo] is not None), key=lambda r: (r[campo], r["relative_path"]))
        if ordenadas:
            for percentil in (5, 50, 95):
                fila = ordenadas[round((len(ordenadas) - 1) * percentil / 100)]
                ejemplos.append(dict(relative_path=fila["relative_path"], atributo=campo,
                                     valor=fila[campo], percentil_aproximado=percentil))
    return ejemplos


def _graficar(filas, estadisticas, contexto, formato):
    for familia, campos in FAMILIAS.items():
        columnas = 2 if len(campos) == 4 else 3
        alturas = (len(campos) + columnas - 1) // columnas
        figura, ejes = plt.subplots(alturas, columnas, figsize=(3.7 * columnas, 2.8 * alturas),
                                    layout="constrained")
        figura.suptitle(f"{familia.replace('_', ' ').capitalize()} en train")
        for ax, campo in zip(ejes.flat, campos):
            valores = [r[campo] for r in filas if r[campo] is not None]
            ax.hist(valores, bins=32, color=COLOR_GENERAL)
            ax.set(xlabel=campo.replace("_", " "), ylabel="Imágenes")
            if not valores:
                ax.text(0.5, 0.5, "Sin valores", transform=ax.transAxes, ha="center")
        for ax in ejes.flat[len(campos):]:
            ax.set_visible(False)
        guardarFigura(figura, contexto, familia, formato)
    figura, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    barras(ax, [c.replace("_", " ") for c in CARACTERISTICAS],
           [estadisticas[c]["n_validos"] for c in CARACTERISTICAS], "Cobertura de características de train")
    ax.set_xlim(0, max(1, len(filas)))
    guardarFigura(figura, contexto, "cobertura_caracteristicas", formato)


class ExperimentoExtraerCaracteristicas(ExperimentoBase):
    def obtenerSalidasPrevistas(self):
        return salidasPrevistas(csv=(ENTRADA_CARACTERISTICAS,), json=JSON)

    def ejecutar(self, contexto) -> ResultadosExtraerCaracteristicas:
        inicio = perf_counter()
        manifest = manifestContexto(contexto)
        filas, incidencias = extraerTrain(contexto.ruta_dataset, manifest.train())
        origen = procedencia(contexto, manifest)
        estadisticas = {c: resumenNumerico(r[c] for r in filas) for c in CARACTERISTICAS}
        no_calculables = Counter(c for r in filas for c in CARACTERISTICAS if r[c] is None)
        resumen = {
            "procedencia": origen, "configuracion": CONFIGURACION, "split": "train", "n_imagenes": len(filas),
            "n_imagenes_procesadas": len(filas) - len(incidencias), "incidencias": incidencias,
            "no_calculables_por_atributo": dict(no_calculables), "ejemplos_train": _ejemplos(filas),
            "interpretacion": "La región no oscura y los contornos son descriptores de intensidad. "
                              "El redimensionado iguala el lado mayor en píxeles y conserva la proporción.",
        }
        _graficar(filas, estadisticas, contexto, self.parametros.formato_graficos)
        artefactos = publicarArtefactos(
            Path(contexto.directorio), origen,
            tablas={ENTRADA_CARACTERISTICAS: pd.DataFrame(filas, dtype=object)},
            documentos={JSON[0]: {"n_imagenes": len(filas), "atributos": estadisticas}, JSON[1]: resumen},
            metadata_tablas={ENTRADA_CARACTERISTICAS: {"version_caracteristicas": VERSION_CARACTERISTICAS, "split": "train"}},
        )
        return ResultadosExtraerCaracteristicas(duracion=perf_counter() - inicio, artefactos=artefactos)

"""Prepara los PNG de train una vez para cada perfil fijo de backbone."""

from concurrent.futures import ThreadPoolExecutor
from itertools import chain, repeat
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps

from models.mod_entrenamiento_brisc import PreprocesamientoBRISC
from models.mod_experimentos import ENTRADAS_PREPROCESADAS_BRISC
from models.mod_resultados import ResultadosPreprocesarImagenes
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarCSV, guardarDatosJSON
from src.utils.datos_entrenamiento_brisc import cargarTrain, publicar, salidas, validarTipos
from src.utils.graficos_brisc import guardarFigura
from src.utils.preprocesamiento_brisc import COLUMNAS_PREPROCESADAS, abrirOriginal, prepararImagen
from src.utils.reproducibilidad import sha256Archivo
from src.utils.utils_brisc import rutaImagen
from src.utils.utils_preprocesamiento import obtenerPerfilBackbone

TIPOS_SALIDA = {**ENTRADAS_PREPROCESADAS_BRISC, "geometria_imagenes": "json"}


def _prepararFila(fila, raiz, destino, tamano, interpolacion):
    relativa = fila["relative_path"]
    imagen = abrirOriginal(rutaImagen(raiz, relativa), fila["sha256"], (fila["width"], fila["height"]))
    preparada, geometria = prepararImagen(imagen, tamano, "RGB", interpolacion)
    salida = Path(relativa).with_suffix(".png").as_posix()
    ruta = destino / salida
    ruta.parent.mkdir(parents=True, exist_ok=True)
    preparada.save(ruta, format="PNG")
    return {"relative_path": relativa, "processed_path": salida, "sha256_procesado": sha256Archivo(ruta)}, geometria


def _seleccionarMuestras(filas, geometria, cantidad):
    """Prioriza las cuatro geometrías y amplía la cobertura de etiquetas."""
    disponibles = {fila["relative_path"]: fila for fila in sorted(filas, key=lambda r: r["relative_path"])}
    grupos = [[], [], [], []]
    for fila in disponibles.values():
        ancho, alto = geometria[fila["relative_path"]]["dimensiones_con_exif"]
        grupo = 0 if (ancho, alto) == (512, 512) else 1 if ancho == alto else 2 if ancho < alto else 3
        grupos[grupo].append(fila)

    elegidas, diagnosticos, planos = [], set(), set()
    for grupo in chain(grupos, repeat(disponibles.values(), cantidad)):
        if len(elegidas) == cantidad:
            break
        candidatas = (fila for fila in grupo if fila["relative_path"] in disponibles)
        fila = max(candidatas, key=lambda r: int(r["tumor_label"] not in diagnosticos)
                   + int(r["plane_code"] not in planos), default=None)
        if fila is not None:
            elegidas.append(fila)
            del disponibles[fila["relative_path"]]
            diagnosticos.add(fila["tumor_label"])
            planos.add(fila["plane_code"])
    return elegidas


def _muestras(filas, geometria, raiz, destino, contexto, cantidad):
    elegidas = _seleccionarMuestras(filas, geometria, cantidad)
    figura, ejes = plt.subplots(len(elegidas), 2, squeeze=False, figsize=(7, 2.8 * len(elegidas)),
                               layout="constrained")
    for ejes_fila, fila in zip(ejes, elegidas, strict=True):
        ruta = fila["relative_path"]
        original = ImageOps.exif_transpose(abrirOriginal(rutaImagen(raiz, ruta), fila["sha256"]))
        ancho, alto = geometria[ruta]["dimensiones_originales"]
        dimensiones = f"{ancho} × {alto}"
        if original.size != (ancho, alto):
            dimensiones += f" · EXIF {original.width} × {original.height}"
        with Image.open(destino / Path(ruta).with_suffix(".png")) as preparada:
            ejes_fila[0].imshow(original, cmap="gray")
            ejes_fila[1].imshow(preparada)
            ejes_fila[1].set_title(f"PNG preparado · {preparada.width} × {preparada.height}")
        ejes_fila[0].set_title(f"Original · {dimensiones}\n{fila['tumor_label']} · {fila['plane_code']}")
        for ax in ejes_fila:
            ax.set_axis_off()
    guardarFigura(figura, contexto, "muestras_preprocesamiento", "png")


class ExperimentoPreprocesarImagenes(ExperimentoBase):
    def validarTiposEntradas(self, tipos):
        validarTipos(self.parametros.tiposEntradas(), tipos)

    def obtenerSalidasPrevistas(self):
        tipos = dict(TIPOS_SALIDA)
        if self.parametros.generar_muestras_visuales:
            tipos["graficos"] = "directorio"
        return salidas(tipos)

    def ejecutar(self, contexto):
        inicio = perf_counter()
        parametros = self.parametros
        datos = cargarTrain(contexto, con_folds=True)
        perfil = obtenerPerfilBackbone(parametros.backbone, parametros.pesos)
        base = Path(contexto.directorio)
        destino = base / "imagenes_preprocesadas"
        tamano = (parametros.resolucion,) * 2

        def preparar(fila):
            return _prepararFila(fila, contexto.ruta_dataset, destino, tamano, perfil.interpolacion)

        if parametros.num_workers:
            with ThreadPoolExecutor(max_workers=parametros.num_workers) as pool:
                filas = list(pool.map(preparar, datos.filas))
        else:
            filas = list(map(preparar, datos.filas))
        indice = [r for r, _ in filas]
        geometria = {r["relative_path"]: g for r, g in filas}
        csv = base / "dataset_preprocesado.csv"
        guardarCSV(pd.DataFrame(indice, columns=COLUMNAS_PREPROCESADAS), csv)
        origen = datos.origen
        artefactos = {"dataset_preprocesado": publicar("csv", csv, origen),
                      "imagenes_preprocesadas": publicar("directorio", destino, origen)}
        contrato = PreprocesamientoBRISC(
            backbone=parametros.backbone, pesos=perfil.pesos,
            resolucion_salida={"ancho": tamano[0], "alto": tamano[1], "canales": 3},
            interpolacion=perfil.interpolacion,
            normalizacion_tensor={"aplicada": True, "media": perfil.media, "desviacion": perfil.desviacion,
                                  "escalado": "uint8_a_0_1"},
            procedencia=origen, sha256_indice=artefactos["dataset_preprocesado"].metadata["sha256"],
            sha256_imagenes=artefactos["imagenes_preprocesadas"].metadata["sha256"],
        )
        for clave, doc in (("configuracion_preprocesamiento", contrato.model_dump(mode="json")),
                            ("geometria_imagenes", geometria)):
            ruta = base / f"{clave}.json"
            guardarDatosJSON(doc, ruta)
            artefactos[clave] = publicar("json", ruta, origen)
        if parametros.generar_muestras_visuales:
            _muestras(datos.filas, geometria, contexto.ruta_dataset, destino, contexto, parametros.numero_muestras_visuales)
            artefactos["graficos"] = publicar("directorio", base / "graficos", origen)
        return ResultadosPreprocesarImagenes(duracion=perf_counter() - inicio, artefactos=artefactos)

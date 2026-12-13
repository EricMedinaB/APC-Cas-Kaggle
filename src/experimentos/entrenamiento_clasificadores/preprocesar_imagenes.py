"""
Created on 01/12/2026
@author: Eric Medina

Prepara imágenes para la extracción reproducible de embeddings de un backbone congelado.
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
from pydantic import RootModel

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import (
    ENTRADA_PREPROCESAR_IMAGENES, ParametrosPreprocesarImagenes, validarEntradasPreprocesarImagenes,
)
from models.mod_resultados import ResultadosPreprocesarImagenes
from models.modelos import MARCADORES_AUSENCIA
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarJSON
from src.utils import utils_preprocesamiento as geo
from src.utils.reproducibilidad import EstadoArchivo, estadoArchivo, sha256Archivo
from src.utils.utils_dataset import (
    CLASES_EXPERIMENTALES, convertirArrayATexto, guardarNPZ, leerArraysNPZCanonico, leerClasesExperimentales,
    validarMetadatosConservados,
)
from src.utils.utils_entrenamiento import (
    REGLA_NOMBRES,
    VERSION_PREPROCESAMIENTO,
    ContratoPreprocesamiento,
    IntegridadImagenes,
    NormalizacionTensor,
    OrigenPreprocesamiento,
    ProcedenciaPreprocesamiento,
    ResolucionImagen,
    cargarContratoPreprocesamiento,
    nombreImagenProcesada,
    normalizarRutaImagen,
    resolverRaizPublicada,
    resolverRutaImagen,
    validarArchivosImagen,
    validarCorrespondenciaProcesada,
    validarPreprocesamiento,
    verificarPNGPreparado,
)


DATASET = "dataset_preprocesado"
CONTRATO = "configuracion_preprocesamiento"
IMAGENES = "imagenes_preprocesadas"
GEOMETRIA = "geometria_imagenes"
DIRECTORIO_IMAGENES = "imagenes"
DIRECTORIO_MUESTRAS = "muestras_visuales"


def _guardarMuestra(original: Image.Image, procesada: Image.Image, region: geo.Rectangulo | None, destino: Path) -> None:
    """Muestra el original orientado, el recorte si existe y la salida."""
    ancho, alto = procesada.size
    paneles = (original, original.crop(region), procesada) if region else (original, procesada)
    with Image.new("RGB", (len(paneles) * ancho, alto), "white") as muestra:
        for i, panel in enumerate(paneles):
            with panel.copy() as vista:
                vista.thumbnail((ancho, alto), Image.Resampling.BILINEAR)
                muestra.paste(vista, (i * ancho + (ancho - vista.width) // 2, (alto - vista.height) // 2))
        muestra.save(destino, format="PNG")


EleccionRecorte = tuple[str | None, str | None]
DestinosPorRecorte = dict[EleccionRecorte, list[tuple[Path, Path | None]]]


def _procesarImagen(
    trabajo: tuple[Path, DestinosPorRecorte], *, geometria: geo.GeometriaImagen, salida: geo.Dimensiones,
    recorte_solicitado: bool,
) -> tuple[Path, str, EstadoArchivo, dict[str, geo.GeometriaAplicada]]:
    origen, destinos = trabajo
    estado = estadoArchivo(origen.stat())
    contenido = origen.read_bytes()
    registros = {}
    try:
        with Image.open(BytesIO(contenido)) as imagen, ImageOps.exif_transpose(imagen).convert("RGB") as rgb:
            orientacion = imagen.getexif().get(274)
            for (perfil, motivo), copias in destinos.items():
                preparada, registro = geo.aplicarGeometria(
                    rgb, geometria, salida, recorte_solicitado=recorte_solicitado, perfil=perfil, motivo=motivo,
                    orientacion_exif=orientacion if type(orientacion) is int and 2 <= orientacion <= 8 else None,
                )
                preparada.info.clear()
                with preparada:
                    for destino, muestra in copias:
                        preparada.save(destino, format="PNG")
                        registros[destino.name] = registro
                        if muestra is not None:
                            _guardarMuestra(rgb, preparada, registro.region_recortada, muestra)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Error al procesar {origen}: {type(exc).__name__}: {exc}") from exc
    return origen, sha256(contenido).hexdigest(), estado, registros


def _resumirGeometria(registros: dict[str, geo.GeometriaAplicada], estrategia: str, resolucion: int) -> dict:
    originales, recortadas, perfiles, motivos = Counter(), Counter(), Counter(), Counter()
    n_recortes = 0
    perdidas_marco = perdidas_centro = padding = 0.0
    for registro in registros.values():
        ancho, alto = registro.dimensiones_originales
        originales[f"{ancho}x{alto}"] += 1
        if registro.region_recortada is not None:
            x0, y0, x1, y1 = registro.region_recortada
            n_recortes += 1
            perfiles[registro.perfil_recorte] += 1
            perdidas_marco += 1 - (x1 - x0) * (y1 - y0) / (ancho * alto)
            ancho, alto = x1 - x0, y1 - y0
        recortadas[f"{ancho}x{alto}"] += 1
        if registro.motivo_sin_recorte:
            motivos[registro.motivo_sin_recorte] += 1
        ancho_resize, alto_resize = registro.dimensiones_redimensionadas
        if registro.recorte_central:
            perdidas_centro += 1 - resolucion**2 / (ancho_resize * alto_resize)
        if any(registro.padding):
            padding += 1 - ancho_resize * alto_resize / resolucion**2
    total = len(registros)
    advertencias = {motivo: n for motivo, n in motivos.items() if motivo != "dispositivo_sin_marco"}
    return {
        "numero_imagenes": total, "estrategia_geometrica": estrategia, "resolucion": resolucion,
        "dimensiones_originales": dict(originales), "dimensiones_despues_del_recorte_marco": dict(recortadas),
        "recortes_aplicados": n_recortes, "conservadas_sin_recorte_marco": total - n_recortes,
        "recorte_solicitado_sin_perfil_aplicable": sum(advertencias.values()), "motivos_sin_recorte": dict(motivos),
        "perfiles_aplicados": dict(perfiles), "advertencias": advertencias,
        "porcentaje_medio_superficie_original_descartada_por_marco": 100 * perdidas_marco / total,
        "porcentaje_medio_superficie_redimensionada_descartada_por_center_crop": 100 * perdidas_centro / total,
        "porcentaje_medio_superficie_final_de_padding": 100 * padding / total,
    }


class ExperimentoPreprocesarImagenes(ExperimentoBase):
    def __init__(self, parametros: ParametrosPreprocesarImagenes) -> None:
        if not isinstance(parametros, ParametrosPreprocesarImagenes):
            raise TypeError("Se requieren ParametrosPreprocesarImagenes")
        super().__init__(parametros)
        self.parametros = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        return {
            DATASET: EspecificacionArtefacto(tipo="npz"),
            CONTRATO: EspecificacionArtefacto(tipo="json"),
            IMAGENES: EspecificacionArtefacto(tipo="directorio"),
            GEOMETRIA: EspecificacionArtefacto(tipo="json"),
        }

    def _elegirPerfil(self, dispositivo: str) -> EleccionRecorte:
        if not self.parametros.recortar_marco:
            return None, None
        explicito = self.parametros.perfil_recorte_marco
        if explicito is not None:
            return explicito, None
        nombre = dispositivo.strip()
        if nombre.casefold() in MARCADORES_AUSENCIA:
            return None, "dispositivo_ausente"
        if nombre in geo.PERFILES_RECORTE_MARCO:
            return nombre, None
        return None, "dispositivo_sin_perfil"

    def _cargarOrigen(self, artefacto: Artefacto, contexto: ContextoExperimento) -> tuple[Path, str, dict[str, np.ndarray]]:
        if not artefacto.ruta.is_file():
            raise FileNotFoundError(f"No existe el archivo dataset_npz: {artefacto.ruta}")
        digest = sha256Archivo(artefacto.ruta)
        if artefacto.metadata.get("sha256") not in (None, digest):
            raise ValueError("El SHA-256 de dataset_npz no coincide con el artefacto publicado")
        arrays = leerArraysNPZCanonico(artefacto.ruta)
        if not arrays["rutas_imagenes"].size:
            raise ValueError("El NPZ de entrada está vacío")
        raiz = resolverRaizPublicada(artefacto)
        if raiz is None:
            raiz = Path(contexto.ruta_dataset)
            if not raiz.is_absolute():
                raise ValueError("Falta una raíz absoluta de imágenes en el NPZ o en ruta_dataset")
            raiz = raiz.resolve()
        if not raiz.is_dir():
            raise NotADirectoryError(f"La raíz de imágenes originales no existe o no es un directorio: {raiz}")
        return raiz, digest, arrays

    def _identificarOrigen(self, artefacto: Artefacto) -> OrigenPreprocesamiento:
        for dependencia in self.parametros.dependencias:
            for referencia in dependencia.artefactos:
                alias = referencia.clave if referencia.entrada is None else referencia.entrada
                if alias == ENTRADA_PREPROCESAR_IMAGENES:
                    return OrigenPreprocesamiento(
                        id_experimento=dependencia.id_experimento, clave=referencia.clave, archivo=artefacto.ruta.name,
                    )
        raise ValueError("Falta la referencia a dataset_npz")

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosPreprocesarImagenes:
        inicio = time.perf_counter()
        validarEntradasPreprocesarImagenes(set(contexto.entradas))
        artefacto = contexto.entradas[ENTRADA_PREPROCESAR_IMAGENES]
        if artefacto.tipo != "npz":
            raise ValueError(f"dataset_npz debe ser de tipo npz, recibido: {artefacto.tipo}")
        referencia = self._identificarOrigen(artefacto)
        salidas = self.obtenerSalidasPrevistas()
        try:
            clases = leerClasesExperimentales(artefacto.metadata)
            raiz, digest, arrays = self._cargarOrigen(artefacto, contexto)
            originales = [normalizarRutaImagen(ruta, raiz) for ruta in convertirArrayATexto(arrays["rutas_imagenes"])]
            rutas = {ruta: resolverRutaImagen(ruta, raiz) for ruta in dict.fromkeys(originales)}
            validarArchivosImagen(list(rutas.values()), nombre="Imagen original")
            nombres = [nombreImagenProcesada(i, ruta) for i, ruta in enumerate(originales)]

            directorio = Path(contexto.directorio).resolve()
            destinos = {
                IMAGENES: directorio / DIRECTORIO_IMAGENES,
                CONTRATO: directorio / f"{CONTRATO}.json",
                GEOMETRIA: directorio / f"{GEOMETRIA}.json",
                DATASET: directorio / f"{DATASET}.npz",
            }
            directorio.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".pre-", dir=directorio) as carpeta:
                temporal = Path(carpeta)
                contrato, resumen = self._prepararSalidas(
                    temporal, directorio, artefacto, referencia, raiz, digest, arrays, rutas, nombres, originales,
                )
                publicados = {
                    IMAGENES: Artefacto(tipo="directorio", ruta=destinos[IMAGENES]),
                    DATASET: Artefacto(tipo="npz", ruta=destinos[DATASET], metadata={
                        "raiz_imagenes": str(destinos[IMAGENES]), "rutas_relativas": True, "sha256": contrato.sha256_npz,
                        "procedencia": contrato.procedencia.model_dump(mode="json", include={
                            "raiz_imagenes_origen", "rutas_origen_por_procesada", "sha256_por_ruta_origen", "sha256_npz_origen",
                        }),
                        "integridad_imagenes": contrato.integridad_imagenes.model_dump(mode="json"),
                        **({CLASES_EXPERIMENTALES: clases} if clases else {}),
                    }),
                    CONTRATO: Artefacto(tipo="json", ruta=destinos[CONTRATO], metadata={
                        "sha256": sha256Archivo(temporal / destinos[CONTRATO].name),
                    }),
                    GEOMETRIA: Artefacto(tipo="json", ruta=destinos[GEOMETRIA], metadata={
                        "sha256": sha256Archivo(temporal / destinos[GEOMETRIA].name), "sha256_npz": contrato.sha256_npz,
                    }),
                }
                # El NPZ se mueve el último. Si falla la promoción, se retiran los resultados de esta ejecución.
                recursos = [destinos[IMAGENES], destinos[CONTRATO], destinos[GEOMETRIA], destinos[DATASET]]
                if self.parametros.generar_muestras_visuales:
                    recursos.insert(1, directorio / DIRECTORIO_MUESTRAS)
                movidos = []
                completo = False
                try:
                    for destino in recursos:
                        if destino.exists() or destino.is_symlink():
                            raise FileExistsError(f"Ya existe el resultado de preprocesamiento: {destino}")
                        (temporal / destino.name).rename(destino)
                        movidos.append(destino)
                    self._verificarPublicacion(publicados, contrato, nombres, contexto.ruta_dataset)
                    completo = True
                finally:
                    if not completo:
                        for destino in reversed(movidos):
                            destino.rename(temporal / destino.name)
        except (OSError, ValueError) as exc:
            error = f"Preprocesamiento de {artefacto.ruta}: {type(exc).__name__}: {exc}"
            return ResultadosPreprocesarImagenes(
                duracion=time.perf_counter() - inicio,
                artefactos_fallidos={clave: ErrorArtefacto(tipo=salida.tipo, error=error) for clave, salida in salidas.items()},
            )
        return ResultadosPreprocesarImagenes(duracion=time.perf_counter() - inicio, artefactos=publicados, resumen=resumen)

    def _prepararSalidas(
        self, temporal: Path, directorio: Path, artefacto: Artefacto, referencia: OrigenPreprocesamiento,
        raiz: Path, digest: str, arrays: dict[str, np.ndarray], rutas: dict[str, Path], nombres: list[str], originales: list[str],
    ) -> tuple[ContratoPreprocesamiento, dict]:
        parametros = self.parametros
        perfil = geo.obtenerPerfilBackbone(parametros.backbone, parametros.pesos)
        lado = parametros.resolucion or perfil.resolucion_nativa
        salida = lado, lado
        geometria = geo.obtenerGeometria(parametros.backbone, perfil, parametros.estrategia_geometrica, lado)
        imagenes = temporal / DIRECTORIO_IMAGENES
        imagenes.mkdir()
        muestras = temporal / DIRECTORIO_MUESTRAS
        limite_muestras = 0
        if self.parametros.generar_muestras_visuales:
            muestras.mkdir()
            limite_muestras = self.parametros.numero_muestras_visuales
        trabajos: dict[Path, DestinosPorRecorte] = {}
        dispositivos = convertirArrayATexto(arrays["dispositivo"])
        for i, (original, nombre, dispositivo) in enumerate(zip(originales, nombres, dispositivos, strict=True)):
            trabajos.setdefault(rutas[original], {}).setdefault(self._elegirPerfil(dispositivo), []).append(
                (imagenes / nombre, muestras / nombre if i < limite_muestras else None),
            )
        procesar = partial(_procesarImagen, geometria=geometria, salida=salida, recorte_solicitado=parametros.recortar_marco)
        if self.parametros.num_workers:
            with ThreadPoolExecutor(max_workers=self.parametros.num_workers) as ejecutor:
                leidos = list(ejecutor.map(procesar, trabajos.items()))
        else:
            leidos = list(map(procesar, trabajos.items()))
        hashes_origen = {ruta: huella for ruta, huella, _, _ in leidos}
        registros = {nombre: registro for _, _, _, grupo in leidos for nombre, registro in grupo.items()}
        registros = {nombre: registros[nombre] for nombre in nombres}
        perfiles = sorted({registro.perfil_recorte for registro in registros.values() if registro.perfil_recorte is not None})
        hashes_png = {}
        for nombre in nombres:
            huella, _ = verificarPNGPreparado(imagenes / nombre, salida)
            hashes_png[nombre] = huella

        ruta_npz = temporal / f"{DATASET}.npz"
        guardarNPZ({**arrays, "rutas_imagenes": np.asarray(nombres, dtype=str)}, ruta_npz)
        guardados = leerArraysNPZCanonico(ruta_npz, alias=DATASET)
        validarMetadatosConservados(arrays, guardados)
        if sha256Archivo(artefacto.ruta) != digest:
            raise ValueError("El NPZ de origen cambió durante el preprocesamiento")
        contrato = ContratoPreprocesamiento(
            version_contrato=VERSION_PREPROCESAMIENTO,
            backbone_objetivo=self.parametros.backbone, pesos=perfil.pesos, geometria=geometria,
            resolucion_salida=ResolucionImagen(ancho=lado, alto=lado, canales=3),
            recorte_marco=geo.ConfiguracionRecorteMarco(
                solicitado=parametros.recortar_marco, perfil_explicito=parametros.perfil_recorte_marco,
                perfiles={nombre: geo.PERFILES_RECORTE_MARCO[nombre] for nombre in perfiles},
            ),
            formato_imagen="png", modo_color="RGB", tipo_dato="uint8",
            transformaciones_aplicadas=geo.transformacionesGeometricas(parametros.estrategia_geometrica, parametros.recortar_marco),
            normalizacion_tensor=NormalizacionTensor(
                aplicada=False, escalado="uint8_a_0_1", media=perfil.media, desviacion=perfil.desviacion,
            ),
            sha256_npz=sha256Archivo(ruta_npz), raiz_imagenes=Path(DIRECTORIO_IMAGENES),
            procedencia=ProcedenciaPreprocesamiento(
                sha256_npz_origen=digest, rutas_origen_por_procesada=dict(zip(nombres, originales, strict=True)),
                artefacto_origen=referencia, numero_imagenes=len(nombres),
                correspondencia="orden_preservado_y_nombre_determinista", regla_nombres=REGLA_NOMBRES,
                id_ejecucion=(directorio.parent.parent if directorio.parent.name == "Resultados" else directorio.parent).name,
                id_experimento=self.parametros.id,
                raiz_imagenes_origen=raiz,
                sha256_por_ruta_origen={original: hashes_origen[ruta] for original, ruta in rutas.items()},
            ),
            integridad_imagenes=IntegridadImagenes(algoritmo="sha256", imagenes_procesadas=hashes_png),
            versiones_bibliotecas={paquete: version(paquete) for paquete in ("Pillow", "numpy", "torch", "torchvision")},
        )
        validarPreprocesamiento(contrato, self.parametros.backbone)
        reconstruidas = validarCorrespondenciaProcesada(contrato.procedencia, guardados["rutas_imagenes"].tolist(), imagenes)
        if reconstruidas != originales:
            raise ValueError("El NPZ preprocesado cambió el orden de las imágenes")
        guardarJSON(contrato, temporal / f"{CONTRATO}.json")
        guardarJSON(RootModel[dict[str, geo.GeometriaAplicada]](registros), temporal / f"{GEOMETRIA}.json")
        for original, ruta in rutas.items():
            if resolverRutaImagen(original, raiz) != ruta:
                raise ValueError(f"La imagen original cambió durante el preprocesamiento: {raiz / original}")
        for ruta, _, estado, _ in leidos:
            if estadoArchivo(ruta.stat()) != estado:
                raise ValueError(f"La imagen original cambió durante el preprocesamiento: {ruta}")
        return contrato, _resumirGeometria(registros, parametros.estrategia_geometrica, lado)

    def _verificarPublicacion(
        self, publicados: dict[str, Artefacto], esperado: ContratoPreprocesamiento,
        nombres: list[str], ruta_dataset: Path,
    ) -> None:
        npz = publicados[DATASET]
        contrato, raiz = cargarContratoPreprocesamiento(
            publicados[CONTRATO], npz, sha256Archivo(npz.ruta), self.parametros.backbone, ruta_dataset,
        )
        if contrato != esperado:
            raise ValueError("El JSON publicado difiere del contrato de preprocesamiento generado")
        geometria = publicados[GEOMETRIA]
        if sha256Archivo(geometria.ruta) != geometria.metadata["sha256"]:
            raise ValueError("El SHA-256 de la geometría publicada no coincide")
        if raiz != publicados[IMAGENES].ruta or {ruta.name for ruta in raiz.iterdir()} != set(nombres):
            raise ValueError("El directorio publicado no coincide con las rutas del NPZ procesado")
        validarArchivosImagen([resolverRutaImagen(nombre, raiz) for nombre in nombres])

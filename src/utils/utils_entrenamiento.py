"""
Created on 30/11/2026
@author: Eric Medina

Backbones congelados, extracción, pérdidas ponderadas y checkpoints de PyTorch.
"""

from __future__ import annotations

import os
import sys
import tempfile
from hashlib import sha256
from heapq import nsmallest
from io import BytesIO
from math import inf
from pathlib import Path
from typing import Annotated, Literal, Mapping, Sequence
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from models.mod_artefactos import Artefacto
from models.mod_clasificadores import ADAPTADOR_CLASIFICADOR, ClasificadorLinear, ConfiguracionClasificador
from models.mod_comparacion_congelados import OptimizadorCongelado
from models.mod_experimentos import BackboneVisual
from models.mod_pipeline import ParametrosPipeline
from src.utils.reproducibilidad import EstadoArchivo, estadoArchivo, sha256Archivo
from src.utils.utils_dataset import CLASES_EXPERIMENTALES, rutaRelativa
from src.utils.utils_preprocesamiento import (
    DESVIACION_IMAGENET, MEDIA_IMAGENET, PERFILES_BACKBONE, TRANSFORMACIONES_NATIVAS,
    ConfiguracionRecorteMarco, GeometriaImagen, obtenerGeometria, obtenerPerfilBackbone,
    transformacionesGeometricas, validarResolucionBackbone,
)


DINO_REPOSITORIO = "facebookresearch/dinov2"
DINO_REVISION = "e1277af2ba9496fbadf7aec6eba56e8d882d1e35"
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
FORMATO_CHECKPOINT = 1
FORMATO_CHECKPOINT_REFERENCIA = 2
FORMATO_CHECKPOINT_DIAGNOSTICO = 3
CAMPOS_ENTRENAMIENTO_CHECKPOINT = frozenset({
    "entrenamiento", "metadata_entrenamiento", "optimizador", "estado_optimizador",
    "scheduler", "estado_scheduler", "historial", "historial_entrenamiento",
    "epoca", "epocas", "epoca_seleccionada", "semilla_efectiva", "learning_rate", "weight_decay", "perdida",
})
SHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
VERSION_PREPROCESAMIENTO = 3
REGLA_NOMBRES = "{indice:06d}_{sha256(ruta_posix_utf8)[:8]}.png"


class ResolucionImagen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    ancho: int = Field(gt=0, strict=True)
    alto: int = Field(gt=0, strict=True)
    canales: Literal[3]


class NormalizacionTensor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    aplicada: bool = Field(strict=True)
    media: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    desviacion: tuple[Annotated[FiniteFloat, Field(gt=0)], ...] = Field(
        min_length=3, max_length=3
    )
    escalado: Literal["uint8_a_0_1"] | None = None


class OrigenPreprocesamiento(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id_experimento: int = Field(ge=0)
    clave: str = Field(min_length=1)
    archivo: str = Field(min_length=1)


class ProcedenciaPreprocesamiento(BaseModel):
    """Vincula cada ruta del NPZ procesado con la ruta del NPZ canónico.

    Las claves son las rutas tal como aparecen en el NPZ procesado. Los valores
    son relativos a la raíz usada para leer las imágenes originales. El productor
    declara esta relación y los dos SHA-256 identifican las tablas que vincula.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    sha256_npz_origen: SHA256
    rutas_origen_por_procesada: dict[str, str] = Field(min_length=1)
    artefacto_origen: OrigenPreprocesamiento | None = None
    numero_imagenes: int | None = Field(default=None, gt=0, strict=True)
    correspondencia: Literal["orden_preservado_y_nombre_determinista"] | None = None
    regla_nombres: Literal[REGLA_NOMBRES] | None = None
    id_ejecucion: str | None = Field(default=None, min_length=1)
    id_experimento: int | None = Field(default=None, ge=0)
    raiz_imagenes_origen: Path | None = None
    sha256_por_ruta_origen: dict[str, SHA256] | None = None


class IntegridadImagenes(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    algoritmo: Literal["sha256"]
    imagenes_procesadas: dict[str, SHA256] = Field(min_length=1)


class ContratoPreprocesamiento(BaseModel):
    """Perfil geométrico y numérico de las imágenes almacenadas.

    sha256_npz identifica los bytes del NPZ asociado. raiz_imagenes admite una
    ruta absoluta en contratos sin versión. Los contratos versionados publican
    una ruta relativa al JSON de origen.
    Si el NPZ publica una raíz, ambas deben resolver al mismo directorio.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    backbone_objetivo: BackboneVisual
    pesos: str = Field(min_length=1)
    resolucion_salida: ResolucionImagen
    formato_imagen: Literal["png", "jpeg"]
    modo_color: Literal["RGB"]
    tipo_dato: Literal["uint8"]
    transformaciones_aplicadas: tuple[str, ...]
    geometria: GeometriaImagen
    normalizacion_tensor: NormalizacionTensor
    sha256_npz: SHA256
    raiz_imagenes: Path
    procedencia: ProcedenciaPreprocesamiento | None = None
    version_contrato: Literal[1, 2, 3] | None = None
    perfil: Literal["evaluacion_nativa"] | None = None
    versiones_bibliotecas: dict[str, str] | None = None
    integridad_imagenes: IntegridadImagenes | None = None

    recorte_marco: ConfiguracionRecorteMarco | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def procedencia_ordenada(self) -> bool:
        return self.version_contrato is not None


def perfilEntrada(contrato: ContratoPreprocesamiento) -> dict:
    """Describe el perfil general sin los datos de las filas ni los perfiles observados."""
    perfil = contrato.model_dump(mode="json", exclude={
        "raiz_imagenes", "sha256_npz", "procedencia", "integridad_imagenes", "versiones_bibliotecas", "recorte_marco",
    })
    if contrato.recorte_marco is not None:
        perfil["recorte_marco"] = contrato.recorte_marco.model_dump(mode="json", exclude={"perfiles"})
    return perfil


def _tratamientoImagen(contrato: ContratoPreprocesamiento) -> dict:
    geometria = contrato.geometria.model_dump(exclude={"antialias_efectivo"})
    if contrato.geometria.estrategia is None:
        # Los contratos históricos describen un resize de lado corto y recorte central.
        geometria["estrategia"] = "evaluacion_nativa"
        geometria.setdefault("conservar_aspecto", True)
        geometria.setdefault("center_crop", (contrato.resolucion_salida.ancho, contrato.resolucion_salida.alto))
    normalizacion = contrato.normalizacion_tensor.model_dump()
    # El lector histórico también convierte uint8 dividiendo por 255.
    normalizacion["escalado"] = normalizacion["escalado"] or "uint8_a_0_1"
    recorte = contrato.recorte_marco
    return {
        "resolución": contrato.resolucion_salida,
        "formato, color y tipo de píxel": (contrato.formato_imagen, contrato.modo_color, contrato.tipo_dato),
        "geometría": geometria,
        "política de recorte de marco": (recorte.solicitado, recorte.perfil_explicito) if recorte else (False, None),
        "transformaciones aplicadas": contrato.transformaciones_aplicadas,
        "normalización": normalizacion,
    }


def validarCompatibilidadPreprocesamiento(
    esperado: ContratoPreprocesamiento, recibido: ContratoPreprocesamiento, *, misma_entrada: bool = False,
) -> None:
    """Compara el tratamiento de contratos ya validados y sus perfiles de recorte comunes."""
    if misma_entrada and (esperado.backbone_objetivo, esperado.pesos) != (recibido.backbone_objetivo, recibido.pesos):
        raise ValueError("Preprocesamiento incompatible: los folds deben compartir backbone y pesos")
    tratamiento = _tratamientoImagen(recibido)
    diferencias = [campo for campo, valor in _tratamientoImagen(esperado).items() if valor != tratamiento[campo]]
    if diferencias:
        raise ValueError(f"Preprocesamiento incompatible: difieren {', '.join(diferencias)}")
    if esperado.recorte_marco is not None and recibido.recorte_marco is not None:
        referencia, evaluacion = esperado.recorte_marco.perfiles, recibido.recorte_marco.perfiles
        distintos = sorted(nombre for nombre in referencia.keys() & evaluacion.keys() if referencia[nombre] != evaluacion[nombre])
        if distintos:
            raise ValueError(f"Preprocesamiento incompatible: difieren los perfiles de recorte compartidos {distintos}")


def validarPreprocesamiento(contrato: ContratoPreprocesamiento, nombre: BackboneVisual) -> None:
    """Valida los campos de archivo, geometría y procedencia por separado."""
    if contrato.backbone_objetivo != nombre:
        raise ValueError(f"El contrato debe corresponder a {nombre} con pesos compatibles")
    perfil = obtenerPerfilBackbone(nombre, contrato.pesos)
    ancho, alto = contrato.resolucion_salida.ancho, contrato.resolucion_salida.alto
    validarResolucionBackbone(nombre, ancho, alto)
    geometria = contrato.geometria
    procedencia = contrato.procedencia
    version = contrato.version_contrato
    normalizacion = contrato.normalizacion_tensor
    if normalizacion.aplicada or normalizacion.media != perfil.media or normalizacion.desviacion != perfil.desviacion:
        raise ValueError(f"Normalización incompatible con {nombre}: se espera la media y desviación ImageNet pendientes de aplicar")
    if version == VERSION_PREPROCESAMIENTO:
        recorte = contrato.recorte_marco
        if contrato.perfil is not None or geometria.estrategia is None or recorte is None or ancho != alto:
            raise ValueError("El contrato requiere estrategia geométrica, recorte del marco y salida cuadrada")
        esperada = obtenerGeometria(nombre, perfil, geometria.estrategia, ancho)
        if geometria != esperada or contrato.transformaciones_aplicadas != transformacionesGeometricas(geometria.estrategia, recorte.solicitado):
            raise ValueError(f"Transformaciones geométricas incompatibles con {nombre} y pesos {perfil.pesos}")
    else:
        _validarGeometriaHistorica(contrato, nombre, ancho, alto)
    if contrato.procedencia_ordenada:
        if contrato.formato_imagen != "png" or normalizacion.escalado != "uint8_a_0_1":
            raise ValueError("El contrato versionado requiere PNG y escalado pendiente uint8_a_0_1")
        if (
            procedencia is None or procedencia.numero_imagenes != len(procedencia.rutas_origen_por_procesada)
            or procedencia.regla_nombres is None or procedencia.correspondencia is None
            or procedencia.artefacto_origen is None or procedencia.id_ejecucion is None or procedencia.id_experimento is None
        ):
            raise ValueError(f"El contrato versión {version} requiere una procedencia completa")
        if not contrato.versiones_bibliotecas or any(
            not contrato.versiones_bibliotecas.get(paquete) for paquete in ("Pillow", "numpy", "torch", "torchvision")
        ):
            raise ValueError(f"El contrato versión {version} debe declarar las versiones de las bibliotecas")
        if contrato.raiz_imagenes != Path("imagenes"):
            raise ValueError(f"raiz_imagenes del contrato versión {version} debe ser el directorio relativo imagenes")
    if version in (2, VERSION_PREPROCESAMIENTO):
        _validarHuellasDeclaradas(contrato.integridad_imagenes, procedencia)
    elif contrato.integridad_imagenes is not None or (
        procedencia is not None and (procedencia.raiz_imagenes_origen is not None or procedencia.sha256_por_ruta_origen is not None)
    ):
        raise ValueError("La integridad de imágenes requiere el contrato versión 2 o posterior")


def _validarGeometriaHistorica(contrato: ContratoPreprocesamiento, nombre: BackboneVisual, ancho: int, alto: int) -> None:
    perfil = obtenerPerfilBackbone(nombre, contrato.pesos)
    geometria = contrato.geometria
    if geometria.estrategia is not None or contrato.recorte_marco is not None:
        raise ValueError("La geometría configurable requiere el contrato versión 3")
    if contrato.procedencia_ordenada:
        esperada = obtenerGeometria(nombre, perfil, "evaluacion_nativa", ancho).model_copy(update={"estrategia": None})
        if contrato.perfil != "evaluacion_nativa" or ancho != alto or geometria != esperada or contrato.transformaciones_aplicadas != TRANSFORMACIONES_NATIVAS:
            raise ValueError(f"El contrato versión {contrato.version_contrato} requiere el perfil de evaluación nativa de {nombre}")
    elif perfil.lado_corto is None:
        if geometria.lado_corto < min(ancho, alto):
            raise ValueError("El lado corto del redimensionado no puede ser menor que el lado corto del recorte")
    elif (ancho, alto) != (224, 224) or geometria.lado_corto != perfil.lado_corto:
        raise ValueError(f"Resolución y geometría de {nombre}: recorte de 224 × 224 tras redimensionar el lado corto a {perfil.lado_corto}")
    transformaciones = contrato.transformaciones_aplicadas
    previas = transformaciones[:-2]
    if (
        geometria.interpolacion != perfil.interpolacion
        or transformaciones[-2:] != ("redimensionado", "recorte_central")
        or len(set(previas)) != len(previas)
        or set(previas) - {"correccion_orientacion", "conversion_rgb"}
    ):
        raise ValueError(f"Transformaciones geométricas incompatibles con {nombre}")


def _validarHuellasDeclaradas(integridad: IntegridadImagenes | None, procedencia: ProcedenciaPreprocesamiento) -> None:
    raiz = procedencia.raiz_imagenes_origen
    if raiz is None or not raiz.is_absolute() or ".." in raiz.parts or "\x00" in str(raiz):
        raise ValueError("El contrato de integridad requiere una raíz absoluta y segura de imágenes originales")
    mapa = procedencia.rutas_origen_por_procesada
    originales = set(mapa.values())
    if any(original != rutaRelativa(original, raiz) for original in originales):
        raise ValueError("Correspondencia de imagen inválida: se requieren rutas originales relativas normalizadas")
    if integridad is None or integridad.imagenes_procesadas.keys() != mapa.keys():
        raise ValueError("El contrato de integridad requiere un SHA-256 por cada imagen procesada, sin claves adicionales")
    hashes_origen = procedencia.sha256_por_ruta_origen
    if hashes_origen is None or hashes_origen.keys() != originales:
        raise ValueError("El contrato de integridad requiere un SHA-256 por cada ruta original, sin claves adicionales")


def resolverRaizPublicada(npz: Artefacto) -> Path | None:
    if "raiz_imagenes" not in npz.metadata:
        return None
    publicada = npz.metadata["raiz_imagenes"]
    if not isinstance(publicada, str) or not Path(publicada).is_absolute() or ".." in Path(publicada).parts:
        raise ValueError("El metadato raiz_imagenes del NPZ debe ser una ruta absoluta sin '..'")
    return Path(publicada).resolve()


def normalizarRutaImagen(valor: object, raiz: Path) -> str:
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"Ruta de imagen ausente o no textual: {valor!r}")
    return rutaRelativa(valor, raiz)


def resolverRutaImagen(valor: object, raiz: Path) -> Path:
    """Valida la ruta y el destino de los enlaces sin abrir la imagen."""
    ruta = (raiz / normalizarRutaImagen(valor, raiz)).resolve()
    if not ruta.is_relative_to(raiz):
        raise ValueError(f"Ruta de imagen fuera de la raíz de preprocesamiento: {valor!r}")
    return ruta


def validarArchivosImagen(rutas: Sequence[Path], *, nombre: str = "Imagen procesada") -> None:
    """Comprueba la existencia de las imágenes sin decodificarlas."""
    for ruta in rutas:
        if not ruta.is_file():
            if ruta.exists():
                raise ValueError(f"{nombre}: no es un archivo regular: {ruta}")
            raise FileNotFoundError(f"{nombre} inexistente: {ruta}")


def nombreImagenProcesada(indice: int, ruta_original: str) -> str:
    digest = sha256(ruta_original.encode("utf-8")).hexdigest()[:8]
    return f"{indice:06d}_{digest}.png"


def validarCorrespondenciaProcesada(
    procedencia: ProcedenciaPreprocesamiento, rutas: Sequence[str], raiz: Path,
) -> list[str]:
    """Verifica el mapa completo y reconstruye las rutas originales en orden."""
    mapa = procedencia.rutas_origen_por_procesada
    if len(rutas) != procedencia.numero_imagenes or set(rutas) != mapa.keys():
        raise ValueError("La correspondencia debe identificar exactamente las filas del NPZ procesado")
    originales = []
    for indice, ruta in enumerate(rutas):
        original = mapa[ruta]
        if original != rutaRelativa(original, raiz) or nombreImagenProcesada(indice, original) != ruta:
            raise ValueError(f"Correspondencia de imagen inválida en la fila {indice}: {ruta!r}")
        originales.append(original)
    return originales


def identificarArtefactoEntrada(artefacto: Artefacto, alias: str, tipo: str) -> dict:
    if artefacto.tipo != tipo:
        raise ValueError(f"Tipo incorrecto para {alias}: se esperaba {tipo}, llegó {artefacto.tipo}")
    if not artefacto.ruta.is_file():
        raise FileNotFoundError(f"No existe {alias}: {artefacto.ruta}")
    digest = sha256Archivo(artefacto.ruta)
    if artefacto.metadata.get("sha256") not in (None, digest):
        raise ValueError(f"El SHA-256 de {alias} no coincide con el artefacto publicado")
    fuente = {"ruta": str(artefacto.ruta), "tipo": tipo, "sha256": digest}
    if "framework_importacion" in artefacto.metadata:
        fuente["importacion"] = artefacto.metadata["framework_importacion"]
    return fuente


def cargarContratoPreprocesamiento(
    documento: Artefacto, npz: Artefacto, sha256_npz: str,
    nombre: BackboneVisual | None, ruta_dataset: Path,
) -> tuple[ContratoPreprocesamiento, Path]:
    """Lee el contrato, comprueba su NPZ y resuelve la raíz directa o importada."""
    contrato = ContratoPreprocesamiento.model_validate_json(documento.ruta.read_text(encoding="utf-8"))
    validarPreprocesamiento(contrato, contrato.backbone_objetivo if nombre is None else nombre)
    if sha256_npz != contrato.sha256_npz:
        raise ValueError("sha256_npz no coincide con el NPZ asociado")
    declarada = contrato.raiz_imagenes
    if ".." in declarada.parts:
        raise ValueError(f"raiz_imagenes insegura: {declarada}")
    publicada = resolverRaizPublicada(npz)
    if (
        contrato.version_contrato == VERSION_PREPROCESAMIENTO and publicada is not None
        and _mismoPreprocesadorImportado(documento, npz, contrato.procedencia.id_experimento)
    ):
        raiz = publicada
    elif contrato.version_contrato is not None:
        raiz = (documento.ruta.parent / declarada).resolve()
        if not raiz.is_relative_to(documento.ruta.parent):
            raise ValueError(f"raiz_imagenes fuera del directorio del contrato: {declarada}")
    elif declarada.is_absolute():
        raiz = declarada.resolve()
    else:
        base = Path(ruta_dataset).resolve()
        if "framework_importacion" in documento.metadata:
            procedencia = documento.metadata["framework_importacion"]
            origen = procedencia.get("ruta_run_origen") if isinstance(procedencia, dict) else None
            if not isinstance(origen, str) or not Path(origen).is_absolute():
                raise ValueError("La procedencia del JSON debe indicar una ruta_run_origen absoluta")
            base = Path(origen).resolve()
        raiz = (base / rutaRelativa(str(declarada), base, admitir_raiz=True)).resolve()
        if not raiz.is_relative_to(base):
            raise ValueError(f"raiz_imagenes fuera de su directorio de referencia: {declarada}")
    if publicada is not None and raiz != publicada:
        raise ValueError("La raiz_imagenes del contrato no coincide con la raíz publicada por el NPZ")
    if not raiz.is_dir():
        raise ValueError(f"No existe la raíz de imágenes procesadas: {raiz}")
    return contrato, raiz


def _mismoPreprocesadorImportado(documento: Artefacto, npz: Artefacto, id_experimento: int) -> bool:
    origen_json = documento.metadata.get("framework_importacion")
    origen_npz = npz.metadata.get("framework_importacion")
    if not isinstance(origen_json, dict) or not isinstance(origen_npz, dict):
        return False
    ruta = origen_json.get("ruta_run_origen")
    return (
        isinstance(ruta, str) and Path(ruta).is_absolute() and ruta == origen_npz.get("ruta_run_origen")
        and origen_json.get("id_experimento_origen") == origen_npz.get("id_experimento_origen") == id_experimento
    )


def mismaEjecucionPreprocesamiento(directorio: Path | str, *documentos: Artefacto) -> bool:
    resultados = Path(directorio).resolve().parent
    return resultados.name == "Resultados" and all(
        documento.ruta.parent.parent == resultados and "framework_importacion" not in documento.metadata
        for documento in documentos
    )


def validarOrigenesDisjuntos(
    train: ProcedenciaPreprocesamiento | None, validacion: ProcedenciaPreprocesamiento | None, *,
    misma_ejecucion: bool,
) -> None:
    """Compara la procedencia registrada sin consultar las fotografías originales."""
    if train is None or validacion is None:
        return
    rutas_train = set(train.rutas_origen_por_procesada.values())
    rutas_validacion = set(validacion.rutas_origen_por_procesada.values())
    raiz_train, raiz_validacion = train.raiz_imagenes_origen, validacion.raiz_imagenes_origen
    if raiz_train is not None and raiz_validacion is not None:
        compartidas = {raiz_train / ruta for ruta in rutas_train} & {raiz_validacion / ruta for ruta in rutas_validacion}
    elif (
        misma_ejecucion and train.id_ejecucion is not None and train.id_ejecucion == validacion.id_ejecucion
        and train.artefacto_origen is not None and train.artefacto_origen == validacion.artefacto_origen
        and train.sha256_npz_origen == validacion.sha256_npz_origen
    ):
        compartidas = {Path(ruta) for ruta in rutas_train} & {Path(ruta) for ruta in rutas_validacion}
    else:
        compartidas = set()

    hashes = set((train.sha256_por_ruta_origen or {}).values())
    hashes.intersection_update((validacion.sha256_por_ruta_origen or {}).values())
    coincidencias = []
    for criterio, valores in (("ruta de origen", compartidas), ("SHA-256 de origen", hashes)):
        if valores:
            ejemplos = ", ".join(map(str, nsmallest(8, valores, key=str)))
            coincidencias.append(f"{criterio}: {len(valores)} coincidencias ({ejemplos})")
    if coincidencias:
        raise ValueError("Imágenes compartidas entre train y validación por " + ". ".join(coincidencias))


def obtenerSemillaEfectiva(especifica: int | None) -> int:
    """Usa la semilla específica o la global que fijó el pipeline."""
    if especifica is not None:
        return especifica
    heredada = os.environ.get("PYTHONHASHSEED", "")
    if heredada.isascii() and heredada.isdecimal() and len(heredada) <= 10:
        semilla = int(heredada)
        if semilla <= 2**32 - 1:
            return semilla
    return ParametrosPipeline.model_fields["global_seed"].default


def seleccionarDispositivo(preferencia: str) -> torch.device:
    if preferencia == "auto":
        preferencia = "cuda" if torch.cuda.is_available() else "cpu"
    if preferencia not in ("cuda", "cpu"):
        raise ValueError(f"Dispositivo de cálculo desconocido: {preferencia}")
    if preferencia == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se ha solicitado CUDA y PyTorch no detecta un dispositivo disponible")
    return torch.device(preferencia)


def _crearDinov2(restaurar: bool, *, pesos_incluidos: bool = True) -> nn.Module:
    """Carga la revisión fijada. La restauración solo usa código local."""
    carpeta_cache = Path(torch.hub.get_dir()) / f"{DINO_REPOSITORIO.replace('/', '_')}_{DINO_REVISION}"
    if restaurar and not (carpeta_cache / "hubconf.py").is_file():
        mensaje_pesos = (
            "El checkpoint ya contiene los pesos." if pesos_incluidos
            else "El checkpoint referencia el archivo local de pesos oficiales."
        )
        raise FileNotFoundError(
            f"Falta el código de DINOv2 en la revisión {DINO_REVISION}. "
            f"Coloca una copia de esa revisión con hubconf.py en {carpeta_cache}, "
            "o selecciona la caché preparada mediante torch.hub.set_dir(). "
            + mensaje_pesos
        )
    paquete = sys.modules.get("dinov2")
    if paquete is not None:
        rutas = [Path(ruta).resolve() for ruta in getattr(paquete, "__path__", ())]
        if rutas != [(carpeta_cache / "dinov2").resolve()]:
            raise RuntimeError(
                "Ya se importó código de DINOv2 ajeno a la revisión fijada. "
                "Inicia un proceso nuevo con la caché de la revisión requerida."
            )
    if restaurar:
        return torch.hub.load(str(carpeta_cache), "dinov2_vitb14", source="local", pretrained=False)
    return torch.hub.load(
        f"{DINO_REPOSITORIO}:{DINO_REVISION}", "dinov2_vitb14", pretrained=False,
        trust_repo=True, skip_validation=True,
    )


def crearBackbone(
    nombre: BackboneVisual, dispositivo: torch.device, *,
    estado: Mapping[str, Tensor] | None = None,
    referencia_pesos: Mapping[str, str] | None = None,
    identificador_pesos: str | None = None,
) -> tuple[nn.Module, int, dict]:
    """Carga los pesos oficiales o restaura un checkpoint por estado o referencia."""
    if estado is not None and referencia_pesos is not None:
        raise ValueError("La restauración admite un estado o una referencia de pesos")
    perfil = obtenerPerfilBackbone(nombre, identificador_pesos)
    restaurar = estado is not None or referencia_pesos is not None
    try:
        if nombre == "dinov2_vitb14":
            modelo = _crearDinov2(restaurar, pesos_incluidos=referencia_pesos is None)
            dimension = modelo.embed_dim
            if tuple(modelo.patch_embed.patch_size) != (14, 14) or not isinstance(modelo.head, nn.Identity):
                raise ValueError("La arquitectura DINOv2 no corresponde al ViT-B/14 con salida CLS normalizada")
            url = DINO_URL
            repositorio, revision = f"https://github.com/{DINO_REPOSITORIO}", DINO_REVISION
        else:
            import torchvision
            from torchvision import models

            pesos = models.get_model_weights(nombre)[perfil.pesos]
            modelo = models.get_model(nombre, weights=None)
            url = pesos.url
            repositorio, revision = "https://github.com/pytorch/vision", str(torchvision.__version__)
            if nombre == "resnet50":
                clasificador = modelo.fc
            elif nombre == "vit_b_16":
                if modelo.image_size != 224:
                    raise ValueError("La arquitectura ViT-B/16 requiere la variante de 224 × 224")
                clasificador = modelo.heads.head
            else:
                clasificador = modelo.classifier[-1]
            dimension = clasificador.in_features

        if dimension != perfil.dimension:
            raise ValueError(f"Dimensión de embedding inesperada: {dimension}, se esperaba {perfil.dimension}")
        fuente = {"identificador": perfil.pesos, "repositorio": repositorio, "revision": revision, "url": url}
        if estado is None:
            nombre_archivo = Path(urlparse(url).path).name
            ruta_pesos = Path(torch.hub.get_dir()) / "checkpoints" / nombre_archivo
            if referencia_pesos is None:
                prefijo_hash = None if nombre == "dinov2_vitb14" else ruta_pesos.stem.rsplit("-", 1)[1]
                if prefijo_hash and ruta_pesos.is_file() and not sha256Archivo(ruta_pesos).startswith(prefijo_hash):
                    raise ValueError(f"El SHA-256 de los pesos oficiales no coincide: {ruta_pesos}")
                pesos_oficiales = torch.hub.load_state_dict_from_url(
                    url, map_location="cpu", weights_only=True, check_hash=bool(prefijo_hash),
                )
                fuente["sha256"] = sha256Archivo(ruta_pesos)
            else:
                if any(referencia_pesos.get(clave) != valor for clave, valor in fuente.items()):
                    raise ValueError("La referencia no coincide con la fuente o revisión de pesos esperada")
                if not ruta_pesos.is_file():
                    raise FileNotFoundError(f"Falta el archivo de pesos referenciado: {ruta_pesos}. URL: {url}")
                fuente["sha256"] = sha256Archivo(ruta_pesos)
                if fuente["sha256"] != referencia_pesos.get("sha256"):
                    raise ValueError(f"El SHA-256 del archivo de pesos referenciado no coincide: {ruta_pesos}")
                pesos_oficiales = torch.load(ruta_pesos, map_location="cpu", weights_only=True)
            modelo.load_state_dict(pesos_oficiales, strict=True)

        # Con los pesos oficiales cargados, se retira solo el clasificador ImageNet.
        if nombre == "resnet50":
            modelo.fc = nn.Identity()
        elif nombre == "vit_b_16":
            modelo.heads = nn.Identity()
        elif nombre == "convnext_base":
            modelo.classifier[-1] = nn.Identity()
        # El forward público de DINOv2 devuelve x_norm_clstoken si head es Identity.
        if estado is not None:
            modelo.load_state_dict(estado, strict=True)
        modelo.requires_grad_(False)
        return modelo.to(dispositivo).eval(), dimension, fuente
    except Exception as exc:
        etapa = "restaurar el backbone" if restaurar else "cargar los pesos preentrenados"
        raise RuntimeError(f"No se pudo {etapa} de {nombre} ({perfil.pesos}): {exc}") from exc


def leerPixelesImagenPreparada(
    ruta: Path, tamano: tuple[int, int], formato: str | None, *, contenido: bytes | None = None,
    estado_verificado: EstadoArchivo | None = None,
) -> np.ndarray:
    """Decodifica y valida los píxeles almacenados antes de convertirlos a tensor."""
    try:
        with (ruta.open("rb") if contenido is None else BytesIO(contenido)) as archivo:
            if estado_verificado is not None and estadoArchivo(os.fstat(archivo.fileno())) != estado_verificado:
                raise ValueError("El archivo cambió después de verificar su SHA-256")
            cabecera = archivo.read(26)
            archivo.seek(0)
            with Image.open(archivo) as imagen:
                if imagen.size != tamano:
                    raise ValueError(f"resolución {imagen.size}, esperada {tamano}")
                if formato is not None and (
                    imagen.format != formato or imagen.mode != "RGB" or "transparency" in imagen.info
                ):
                    raise ValueError(f"formato o modo {imagen.format}/{imagen.mode}, esperado {formato}/RGB")
                # Pillow puede entregar RGB de 8 bits al decodificar un PNG de 16 bits.
                if imagen.format == "PNG" and formato is not None and cabecera[24:26] != bytes((8, 2)):
                    raise ValueError("el PNG debe almacenar tres canales RGB de 8 bits")
                if formato is None and (
                    imagen.mode in ("I", "F") or imagen.mode.startswith("I;16")
                    or (imagen.format == "PNG" and cabecera[24:25] == bytes((16,)))
                ):
                    raise ValueError("el escalado requiere píxeles de hasta 8 bits por canal")
                pixeles = np.array(imagen if imagen.mode == "RGB" else imagen.convert("RGB"))
                if pixeles.dtype != np.uint8 or pixeles.shape != (*tamano[::-1], 3):
                    raise ValueError("se esperaban tres canales RGB uint8")
            if estado_verificado is not None and estadoArchivo(os.fstat(archivo.fileno())) != estado_verificado:
                raise ValueError("El archivo cambió durante la lectura de píxeles")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Imagen procesada incompatible ({ruta}): {exc}") from exc
    return pixeles


def verificarPNGPreparado(ruta: Path, tamano: tuple[int, int]) -> tuple[str, EstadoArchivo]:
    """Valida el PNG y calcula su huella sobre los mismos bytes, con una sola lectura."""
    with ruta.open("rb") as archivo:
        estado = estadoArchivo(os.fstat(archivo.fileno()))
        contenido = archivo.read()
        if estadoArchivo(os.fstat(archivo.fileno())) != estado:
            raise ValueError(f"La imagen procesada cambió durante la verificación de su SHA-256: {ruta}")
    leerPixelesImagenPreparada(ruta, tamano, "PNG", contenido=contenido)
    return sha256(contenido).hexdigest(), estado


def validarImagenesProcesadas(
    contrato: ContratoPreprocesamiento, nombres: Sequence[str], rutas: Sequence[Path],
) -> dict[Path, EstadoArchivo]:
    """Verifica las rutas resueltas del NPZ antes de cargar el backbone."""
    validarArchivosImagen(rutas)
    integridad = contrato.integridad_imagenes
    if integridad is None:
        return {}
    tamano = contrato.resolucion_salida.ancho, contrato.resolucion_salida.alto
    return verificarHuellasPNG(rutas, [integridad.imagenes_procesadas[nombre] for nombre in nombres], tamano)


def leerIntegridadPublicada(
    artefacto: Artefacto, nombres: Sequence[str], contrato: ContratoPreprocesamiento | None = None,
) -> IntegridadImagenes | None:
    publicada = artefacto.metadata.get("integridad_imagenes")
    integridad = IntegridadImagenes.model_validate(publicada) if "integridad_imagenes" in artefacto.metadata else None
    declarada = contrato.integridad_imagenes if contrato is not None else None
    if declarada is not None and integridad is not None and declarada != integridad:
        raise ValueError("La integridad del NPZ no coincide con la del contrato de preprocesamiento")
    integridad = declarada or integridad
    if integridad is not None and integridad.imagenes_procesadas.keys() != set(nombres):
        raise ValueError("La integridad publicada debe identificar todas las rutas del NPZ")
    return integridad


def verificarHuellasPNG(
    rutas: Sequence[Path], huellas: Sequence[str], tamano: tuple[int, int],
) -> dict[Path, EstadoArchivo]:
    estados = {}
    for ruta, esperada in zip(rutas, huellas, strict=True):
        huella, estado = verificarPNGPreparado(ruta, tamano)
        if huella != esperada:
            raise ValueError(f"El SHA-256 de la imagen procesada no coincide: {ruta}")
        estados[ruta] = estado
    return estados


class ImagenesPreparadas(Dataset):
    """Lee píxeles RGB de 8 bits y aplica únicamente la transformación numérica."""

    def __init__(
        self, rutas: Sequence[Path], contrato: ContratoPreprocesamiento, *,
        estados_verificados: Mapping[Path, EstadoArchivo] | None = None,
        exigir_formato: bool = True, huellas_png: Sequence[str] | None = None,
    ) -> None:
        if huellas_png is not None and (len(huellas_png) != len(rutas) or estados_verificados):
            raise ValueError("Se requiere una huella por imagen o estados ya verificados")
        self.rutas = rutas
        self.huellas_png = huellas_png
        self.estados_verificados = estados_verificados or None
        self.tamano = contrato.resolucion_salida.ancho, contrato.resolucion_salida.alto
        self.formato = contrato.formato_imagen.upper() if exigir_formato else None
        self.media = torch.tensor(contrato.normalizacion_tensor.media, dtype=torch.float32)[:, None, None]
        self.desviacion = torch.tensor(contrato.normalizacion_tensor.desviacion, dtype=torch.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.rutas)

    def __getitem__(self, indice: int) -> Tensor:
        ruta = self.rutas[indice]
        estado = None if self.estados_verificados is None else self.estados_verificados[ruta]
        contenido = None
        if self.huellas_png is not None:
            contenido = ruta.read_bytes()
            if sha256(contenido).hexdigest() != self.huellas_png[indice]:
                raise ValueError(f"El SHA-256 de la imagen procesada no coincide: {ruta}")
        pixeles = leerPixelesImagenPreparada(
            ruta, self.tamano, self.formato, contenido=contenido, estado_verificado=estado,
        )
        tensor = torch.from_numpy(pixeles).permute(2, 0, 1).to(torch.float32).div_(255)
        return tensor.sub_(self.media).div_(self.desviacion)


def extraerEmbeddings(
    modelo: nn.Module, dimension: int, imagenes: ImagenesPreparadas,
    dispositivo: torch.device, batch_size: int, num_workers: int,
) -> Tensor:
    """Recorre las imágenes una sola vez y guarda en RAM solo los embeddings."""
    lotes = DataLoader(imagenes, batch_size=batch_size, num_workers=num_workers)
    try:
        # Se reserva fuera de inference_mode: la cabeza necesita guardar la entrada
        # para calcular el gradiente de sus pesos durante el entrenamiento.
        embeddings = torch.empty((len(imagenes), dimension), dtype=torch.float32)
        modelo.eval()
        inicio = 0
        with torch.inference_mode():
            for lote in lotes:
                salida = modelo(lote.to(dispositivo))
                if salida.shape != (len(lote), dimension) or not torch.isfinite(salida).all():
                    raise ValueError("El backbone devolvió embeddings con dimensiones o valores inválidos")
                embeddings[inicio:inicio + len(lote)].copy_(salida)
                inicio += len(lote)
    except (MemoryError, RuntimeError) as exc:
        mensaje = str(exc).lower()
        if isinstance(exc, (MemoryError, torch.OutOfMemoryError)) or any(
            texto in mensaje for texto in ("out of memory", "not enough memory", "can't allocate memory")
        ):
            mib = len(imagenes) * dimension * 4 / 2**20
            raise RuntimeError(
                f"Memoria insuficiente en {dispositivo} para extraer embeddings "
                f"({mib:.1f} MiB de RAM para los vectores). Reduce batch_size si falla un lote."
            ) from exc
        raise
    return embeddings


def construirClasificador(
    configuracion: ConfiguracionClasificador, entrada: int, salida: int,
) -> nn.Module:
    if isinstance(configuracion, ClasificadorLinear):
        return nn.Linear(entrada, salida)

    activaciones = {
        "relu": nn.ReLU, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU, "silu": nn.SiLU, "tanh": nn.Tanh,
    }
    capas = []
    anterior = entrada
    for dimension in configuracion.capas_ocultas:
        capas.append(nn.Linear(anterior, dimension, bias=configuracion.bias))
        if configuracion.normalizacion == "layer_norm":
            capas.append(nn.LayerNorm(dimension))
        capas.extend((activaciones[configuracion.activacion](), nn.Dropout(configuracion.dropout)))
        anterior = dimension
    capas.append(nn.Linear(anterior, salida, bias=configuracion.bias))
    return nn.Sequential(*capas)


def construirOptimizador(
    configuracion: OptimizadorCongelado, parametros, learning_rate: float, weight_decay: float,
) -> torch.optim.Optimizer:
    clases = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop}
    return clases[configuracion.tipo](
        parametros, lr=learning_rate, weight_decay=weight_decay, **configuracion.model_dump(exclude={"tipo"}),
    )


def divisoresPorPaciente(pacientes: np.ndarray) -> np.ndarray:
    _, inversos, frecuencias = np.unique(pacientes, return_inverse=True, return_counts=True)
    return frecuencias[inversos]


def pesosClasificacion(
    pacientes: np.ndarray, etiquetas: np.ndarray, ponderar_por_paciente: bool, balancear_clases: bool,
) -> Tensor:
    """Calcula pesos por imagen usando exclusivamente las muestras de entrenamiento."""
    pesos = np.ones(len(etiquetas), dtype=np.float64)
    if ponderar_por_paciente:
        pesos /= divisoresPorPaciente(pacientes)
    if balancear_clases:
        pesos /= np.bincount(etiquetas, weights=pesos)[etiquetas]
    return torch.as_tensor(pesos / pesos.mean(), dtype=torch.float32)


def recorrerPerdidas(
    cabeza: nn.Module, lotes: DataLoader, criterio: nn.Module, dispositivo: torch.device,
    optimizador: torch.optim.Optimizer | None = None, *, divisor_entrenamiento: int | None = None,
) -> float:
    """Calcula la media ponderada global y, si procede, actualiza la cabeza."""
    entrenar = optimizador is not None
    cabeza.train(entrenar)
    suma_perdidas = suma_pesos = 0.0
    with torch.set_grad_enabled(entrenar):
        for vectores, etiquetas, pesos in lotes:
            vectores, etiquetas, pesos = vectores.to(dispositivo), etiquetas.to(dispositivo), pesos.to(dispositivo)
            perdidas = criterio(cabeza(vectores), etiquetas).reshape_as(pesos)
            suma_lote = (perdidas * pesos).sum()
            if not torch.isfinite(suma_lote):
                raise ValueError("Pérdida no finita durante el entrenamiento o la validación")
            if optimizador is not None:
                optimizador.zero_grad(set_to_none=True)
                # Los pesos tienen media global 1. El divisor puede mantenerse
                # fijo también en el último lote, sin renormalizar los pesos.
                (suma_lote / (divisor_entrenamiento or len(vectores))).backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in cabeza.parameters()):
                    raise ValueError("Gradiente no finito en la cabeza")
                optimizador.step()
            suma_perdidas += suma_lote.detach().item()
            suma_pesos += pesos.sum().item()
    if not suma_pesos or any(not torch.isfinite(p).all() for p in cabeza.parameters()):
        raise ValueError("La época no tiene muestras utilizables o produjo pesos no finitos")
    return suma_perdidas / suma_pesos


def guardarCheckpoint(contenido: dict, ruta: Path) -> None:
    """Publica un state_dict con metadatos simples mediante reemplazo atómico."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=ruta.parent, suffix=".tmp", delete=False
        ) as archivo:
            temporal = Path(archivo.name)
            torch.save(contenido, archivo)
            archivo.flush()
            os.fsync(archivo.fileno())
        temporal.replace(ruta)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)


def cargarCheckpoint(
    ruta: Path | str, dispositivo: str = "cpu",
) -> tuple[nn.Module, nn.Module, dict]:
    """Restaura los estados y metadatos sin acceso a la red.

    El formato 1 contiene el estado del backbone. El formato 2 referencia el
    archivo oficial en checkpoints/ bajo torch.hub.get_dir(), con el nombre
    de la URL guardada y su SHA-256 completo. Ambos formatos requieren el
    código de DINOv2 en la revisión fijada si ese es el backbone.
    """
    return restaurarCheckpoint(leerCheckpoint(ruta), dispositivo)


def leerCheckpoint(ruta: Path | str) -> dict:
    """Deserializa en CPU y admite solo las versiones de checkpoint conocidas."""
    datos = torch.load(ruta, map_location="cpu", weights_only=True)
    if not isinstance(datos, dict):
        raise ValueError("El checkpoint debe ser un diccionario")
    version = datos.get("version_formato")
    if type(version) is not int or version not in (
        FORMATO_CHECKPOINT, FORMATO_CHECKPOINT_REFERENCIA, FORMATO_CHECKPOINT_DIAGNOSTICO,
    ):
        raise ValueError(f"Versión de checkpoint desconocida: {version!r}")
    if not isinstance(datos.get("metadata"), dict):
        raise ValueError("El checkpoint no contiene un diccionario metadata")
    return datos


def _componenteDesactivado(valor: object) -> bool:
    return valor is None or valor is False or (isinstance(valor, Mapping) and valor.get("activo") is False)


def _validarComponentesCheckpoint(datos: dict, metadata: dict) -> None:
    """Comprueba que la restauración cubre toda la inferencia declarada."""
    tipo = metadata.get("tipo_modelo", "nn_linear")
    if tipo != "nn_linear" and (tipo != "nn_mlp" or datos["version_formato"] != FORMATO_CHECKPOINT_DIAGNOSTICO):
        raise ValueError(f"Arquitectura de checkpoint no soportada: {tipo!r}")

    if "clasificador" in metadata:
        configuracion = ADAPTADOR_CLASIFICADOR.validate_python(metadata["clasificador"])
        if tipo != f"nn_{configuracion.tipo}" or datos["version_formato"] != FORMATO_CHECKPOINT_DIAGNOSTICO:
            raise ValueError("El clasificador declarado no coincide con la arquitectura o versión")
    elif tipo == "nn_mlp":
        raise ValueError("Falta la arquitectura del clasificador MLP")

    internos = {"calibrador", "regla_decision"}
    campos_checkpoint = {"version_formato", "metadata", "estado_backbone", "estado_cabeza"} | internos
    campos_metadata = {
        "tipo_modelo", "tipo_tarea", "diagnostico", "unidad_prediccion", "vocabulario",
        "backbone", "pesos", "dimension_embedding", "dimension_salida", "preprocesamiento",
        CLASES_EXPERIMENTALES, "caracteristica", "normalizacion_edad", "componentes_inferencia", "clasificador",
    } | internos
    for contenido, campos, prefijo in ((datos, campos_checkpoint, ""), (metadata, campos_metadata, "metadata.")):
        permitidos = campos | CAMPOS_ENTRENAMIENTO_CHECKPOINT
        for campo, valor in contenido.items():
            if campo not in permitidos and not _componenteDesactivado(valor):
                raise ValueError(f"Campo de checkpoint sin clasificar o componente de inferencia no soportado: {prefijo}{campo}")

    componentes = metadata.get("componentes_inferencia")
    if componentes is None:
        return
    if not isinstance(componentes, Mapping) or any(not isinstance(nombre, str) or not nombre for nombre in componentes):
        raise ValueError("metadata.componentes_inferencia debe ser un mapa con nombres de componentes")
    for nombre, configuracion in componentes.items():
        if not _componenteDesactivado(configuracion):
            raise ValueError(f"Componente de inferencia no soportado: metadata.componentes_inferencia.{nombre}")


def restaurarCheckpoint(datos: dict, dispositivo: str = "cpu") -> tuple[nn.Module, nn.Module, dict]:
    """Restaura el clasificador y su backbone desde un checkpoint ya leído."""
    version = datos["version_formato"]
    metadata = datos["metadata"]
    _validarComponentesCheckpoint(datos, metadata)
    destino = seleccionarDispositivo(dispositivo)
    nombre = metadata["backbone"]
    contrato = ContratoPreprocesamiento.model_validate(metadata["preprocesamiento"])
    validarPreprocesamiento(contrato, nombre)
    if metadata["pesos"]["identificador"] != contrato.pesos:
        raise ValueError("La identidad de los pesos del checkpoint no coincide con el contrato")
    if nombre == "dinov2_vitb14" and metadata["pesos"]["revision"] != DINO_REVISION:
        raise ValueError(
            f"El checkpoint requiere otra revisión del código de DINOv2 ({metadata['pesos']['revision']}). "
            f"La revisión soportada es {DINO_REVISION}."
        )
    tiene_estado = "estado_backbone" in datos
    if version == FORMATO_CHECKPOINT_REFERENCIA and tiene_estado:
        raise ValueError("El formato 2 referencia los pesos y no admite estado_backbone")
    if version == FORMATO_CHECKPOINT or tiene_estado:
        estado_backbone = datos.get("estado_backbone")
        if not isinstance(estado_backbone, Mapping):
            raise ValueError("El checkpoint no contiene el state_dict del backbone")
        backbone, dimension, _ = crearBackbone(
            nombre, destino, estado=estado_backbone, identificador_pesos=contrato.pesos,
        )
    else:
        backbone, dimension, _ = crearBackbone(
            nombre, destino, referencia_pesos=metadata["pesos"], identificador_pesos=contrato.pesos,
        )
    if dimension != metadata["dimension_embedding"]:
        raise ValueError("La dimensión del backbone restaurado no coincide con el checkpoint")
    configuracion = ADAPTADOR_CLASIFICADOR.validate_python(metadata.get("clasificador", {"tipo": "linear"}))
    cabeza = construirClasificador(configuracion, dimension, metadata["dimension_salida"])
    cabeza.load_state_dict(datos["estado_cabeza"], strict=True)
    return backbone, cabeza.to(destino).eval(), metadata


def predecirImagen(
    backbone: nn.Module, cabeza: nn.Module, contrato: ContratoPreprocesamiento, ruta: Path,
) -> Tensor:
    """Devuelve los logits o la salida de regresión en la escala del entrenamiento."""
    dispositivo = next(cabeza.parameters()).device
    with torch.inference_mode():
        tensor = ImagenesPreparadas([ruta], contrato)[0].unsqueeze(0).to(dispositivo)
        return cabeza(backbone(tensor)).cpu()


def convertirEdadAnios(salida_normalizada: Tensor | float, metadata: Mapping[str, object]) -> Tensor | float:
    """Convierte una salida de edad a años con la media y escala del checkpoint."""
    if metadata.get("caracteristica") != "edad":
        raise ValueError("La conversión a años requiere un checkpoint de edad")
    normalizacion = metadata.get("normalizacion_edad")
    if not isinstance(normalizacion, Mapping):
        raise ValueError("Falta normalizacion_edad en el checkpoint")
    media = normalizacion.get("media_edad_train")
    escala = normalizacion.get("escala_edad_train")
    if type(media) not in (float, int) or not -inf < media < inf:
        raise ValueError("media_edad_train debe ser un número finito")
    if type(escala) not in (float, int) or not 0 < escala < inf:
        raise ValueError("escala_edad_train debe ser un número finito positivo")
    return salida_normalizada * escala + media

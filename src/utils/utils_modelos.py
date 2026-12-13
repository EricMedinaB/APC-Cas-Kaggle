"""
Created on 04/12/2026
@author: Eric Medina

Carga de modelos diagnósticos y auxiliares e inferencia sobre unidades en orden.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torch.utils.data import DataLoader

from models.mod_artefactos import Artefacto
from models.mod_clasificadores import ADAPTADOR_CLASIFICADOR
from models.modelos import CampoDiagnostico, Diagnostico2, MapeoClases
from src.utils.utils_calibracion import (
    ContratoCalibrador, IdentidadPredictor, ReglaDecision, jsonCanonico, leerContratoCalibrador, leerReglaDecision,
)
from src.utils.utils_dataset import leerClasesExperimentales
from src.utils.utils_entrenamiento import (
    FORMATO_CHECKPOINT_DIAGNOSTICO, PERFILES_BACKBONE, ContratoPreprocesamiento,
    ImagenesPreparadas, leerCheckpoint, restaurarCheckpoint, verificarHuellasPNG,
)


class MetadataPredictor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version_formato: int
    tipo_modelo: str = Field(min_length=1, strict=True)
    diagnostico: CampoDiagnostico
    vocabulario: tuple[Diagnostico2, ...] = Field(min_length=1)
    unidad_prediccion: str = Field(min_length=1, strict=True)
    clases_experimentales: MapeoClases = Field(default_factory=dict)

    @model_validator(mode="after")
    def validarVocabulario(self):
        if len(set(self.vocabulario)) != len(self.vocabulario):
            raise ValueError("El vocabulario del predictor contiene clases duplicadas")
        return self


@dataclass(frozen=True)
class DatasetEvaluacion:
    id_unidad: np.ndarray
    rutas: tuple[Path, ...]
    huellas_png: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ResultadoPrediccion:
    id_unidad: np.ndarray
    probabilidades: np.ndarray
    vocabulario: tuple[str, ...]
    logits: np.ndarray | None = None


@dataclass(frozen=True, kw_only=True)
class PredictorBase(ABC):
    metadata: MetadataPredictor
    identidad: IdentidadPredictor
    dispositivo: str
    calibrador_interno: ContratoCalibrador | None = None
    regla_interna: ReglaDecision | None = None

    @property
    def preprocesamiento_esperado(self) -> ContratoPreprocesamiento | None:
        return None

    @abstractmethod
    def predecir(
        self, dataset: DatasetEvaluacion, batch_size: int, num_workers: int,
    ) -> ResultadoPrediccion:
        """Devuelve las salidas originales en el orden de las unidades y del vocabulario."""
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class PredictorMayoritario(PredictorBase):
    categoria_mayoritaria: str

    def predecir(self, dataset: DatasetEvaluacion, batch_size: int, num_workers: int) -> ResultadoPrediccion:
        vocabulario = self.metadata.vocabulario
        probabilidades = np.zeros((len(dataset.id_unidad), len(vocabulario)))
        probabilidades[:, vocabulario.index(self.categoria_mayoritaria)] = 1
        return ResultadoPrediccion(dataset.id_unidad, probabilidades, vocabulario)


def lotesModeloLineal(
    backbone: nn.Module, cabeza: nn.Module, imagenes: ImagenesPreparadas,
    dimension_salida: int, dispositivo: str, batch_size: int, num_workers: int,
) -> Iterator[torch.Tensor]:
    """Devuelve las salidas originales de la cabeza en el orden de las imágenes."""
    lotes = DataLoader(imagenes, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    backbone.eval()
    cabeza.eval()
    for lote in lotes:
        with torch.inference_mode():
            salida = cabeza(backbone(lote.to(dispositivo)))
            if salida.shape != (len(lote), dimension_salida) or not torch.isfinite(salida).all():
                raise ValueError("El modelo devolvió logits con dimensiones o valores no finitos o inválidos")
        yield salida


def _imagenesEvaluacion(
    rutas: Sequence[Path], contrato: ContratoPreprocesamiento, huellas_png: Sequence[str] | None,
) -> ImagenesPreparadas:
    tamano = contrato.resolucion_salida.ancho, contrato.resolucion_salida.alto
    estados = None if huellas_png is None else verificarHuellasPNG(rutas, huellas_png, tamano)
    return ImagenesPreparadas(rutas, contrato, exigir_formato=False, estados_verificados=estados)


@dataclass(frozen=True, kw_only=True)
class PredictorLineal(PredictorBase):
    backbone: nn.Module
    cabeza: nn.Module
    contrato_imagen: ContratoPreprocesamiento

    @property
    def preprocesamiento_esperado(self) -> ContratoPreprocesamiento:
        return self.contrato_imagen

    def predecir(self, dataset: DatasetEvaluacion, batch_size: int, num_workers: int) -> ResultadoPrediccion:
        imagenes = _imagenesEvaluacion(dataset.rutas, self.contrato_imagen, dataset.huellas_png)
        vocabulario = self.metadata.vocabulario
        logits = np.empty((len(imagenes), len(vocabulario)), dtype=np.float32)
        probabilidades = np.empty_like(logits)
        inicio = 0
        with torch.inference_mode():
            for salida in lotesModeloLineal(
                self.backbone, self.cabeza, imagenes, len(vocabulario), self.dispositivo, batch_size, num_workers,
            ):
                fin = inicio + len(salida)
                logits[inicio:fin] = salida.cpu().numpy()
                probabilidades[inicio:fin] = salida.softmax(dim=1).cpu().numpy()
                inicio = fin
        if inicio != len(dataset.id_unidad):
            raise ValueError("El número de predicciones neuronales no coincide con las unidades")
        return ResultadoPrediccion(dataset.id_unidad, probabilidades, vocabulario, logits)


def _leerMetadata(datos: dict, version: int, artefacto: Artefacto) -> MetadataPredictor:
    if "caracteristica" in datos or datos.get("tipo_tarea") == "regresion":
        raise ValueError("Se recibió un modelo auxiliar de predicción de características")
    unidad = datos.get("unidad_prediccion", "imagen" if version != FORMATO_CHECKPOINT_DIAGNOSTICO else None)
    metadata = MetadataPredictor(
        version_formato=version, tipo_modelo=datos.get("tipo_modelo"), diagnostico=datos.get("diagnostico"),
        vocabulario=datos.get("vocabulario"), unidad_prediccion=unidad,
        clases_experimentales=leerClasesExperimentales(datos),
    )
    if metadata.unidad_prediccion != "imagen":
        raise ValueError(f"Unidad de predicción no soportada: {metadata.unidad_prediccion!r}")
    for campo in ("diagnostico", "tipo_modelo"):
        if campo in artefacto.metadata and artefacto.metadata[campo] != getattr(metadata, campo):
            raise ValueError(f"{campo} del artefacto difiere del modelo")
    diagnostico = metadata.diagnostico
    mapping_artefacto = leerClasesExperimentales(artefacto.metadata)
    if diagnostico in mapping_artefacto and mapping_artefacto[diagnostico] != metadata.clases_experimentales.get(diagnostico, {}):
        raise ValueError("El mapping publicado por el artefacto difiere del modelo")
    return metadata


def _identificarPredictor(
    metadata: MetadataPredictor, configuracion: dict, estados: dict[str, Mapping[str, torch.Tensor]] | None = None,
) -> IdentidadPredictor:
    datos = metadata.model_dump(mode="json", exclude={"version_formato"})
    huella = sha256(jsonCanonico({**datos, "configuracion": configuracion}))
    for componente, estado in sorted((estados or {}).items()):
        if not isinstance(estado, Mapping) or not estado:
            raise ValueError(f"Estado inválido o ausente: {componente}")
        huella.update(jsonCanonico(componente))
        for clave, tensor in sorted(estado.items()):
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_quantized:
                raise ValueError(f"Tensor no soportado en {componente}.{clave}")
            huella.update(jsonCanonico([clave, str(tensor.dtype), list(tensor.shape)]))
            huella.update(memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return IdentidadPredictor(
        sha256_predictor=huella.hexdigest(), diagnostico=metadata.diagnostico,
        vocabulario=metadata.vocabulario, unidad_prediccion=metadata.unidad_prediccion,
    )


def _componentesInternos(
    contenido: dict, metadata: dict, identidad: IdentidadPredictor,
) -> tuple[ContratoCalibrador | None, ReglaDecision | None]:
    componentes = {}
    for nombre in ("calibrador", "regla_decision"):
        lugares = [datos[nombre] for datos in (contenido, metadata) if datos.get(nombre) is not None]
        if len(lugares) > 1:
            raise ValueError(f"{nombre} interno duplicado")
        componentes[nombre] = lugares[0] if lugares else None
    calibrador = None if componentes["calibrador"] is None else leerContratoCalibrador(componentes["calibrador"])
    regla = None if componentes["regla_decision"] is None else leerReglaDecision(componentes["regla_decision"])
    if calibrador is not None and calibrador.predictor != identidad:
        raise ValueError("El calibrador interno es incompatible con la identidad del predictor")
    if regla is not None and regla.predictor != identidad:
        raise ValueError("El umbral interno es incompatible con la identidad del predictor")
    return calibrador, regla


def cargarPredictor(artefacto: Artefacto, dispositivo: str = "auto") -> PredictorBase:
    """Adapta los formatos publicados al contrato diagnóstico sin restaurar optimizadores."""
    if artefacto.tipo == "json":
        contenido = json.loads(artefacto.ruta.read_text(encoding="utf-8"))
        if not isinstance(contenido, dict):
            raise ValueError("El artefacto JSON del predictor debe ser un objeto")
        version = contenido.get("version_formato")
        if type(version) is not int or version != 1:
            raise ValueError(f"Versión de predictor JSON desconocida: {version!r}")
        metadata = _leerMetadata(contenido, version, artefacto)
        if metadata.tipo_modelo != "mayoritaria":
            raise ValueError(f"Tipo de predictor JSON no soportado: {metadata.tipo_modelo!r}")
        categoria = contenido.get("categoria_mayoritaria")
        politica = contenido.get("politica_probabilidades")
        if categoria not in metadata.vocabulario or politica != "determinista_clase_mayoritaria":
            raise ValueError("Categoría mayoritaria o política de probabilidades inválida")
        identidad = _identificarPredictor(metadata, {"categoria": categoria, "politica": politica})
        calibrador, regla = _componentesInternos(contenido, {}, identidad)
        return PredictorMayoritario(
            metadata=metadata, identidad=identidad, dispositivo="cpu", calibrador_interno=calibrador,
            regla_interna=regla, categoria_mayoritaria=categoria,
        )

    if artefacto.tipo != "pt":
        raise ValueError(f"Formato de predictor no soportado: {artefacto.tipo!r}")
    checkpoint = leerCheckpoint(artefacto.ruta)
    datos = checkpoint["metadata"]
    metadata = _leerMetadata(datos, checkpoint["version_formato"], artefacto)
    if metadata.tipo_modelo not in ("nn_linear", "nn_mlp") or datos.get("backbone") not in PERFILES_BACKBONE:
        raise ValueError(f"Arquitectura no soportada: {metadata.tipo_modelo!r}, backbone={datos.get('backbone')!r}")
    if datos.get("tipo_tarea") not in ("clasificacion_binaria", "clasificacion_multiclase"):
        raise ValueError("El checkpoint debe declarar una tarea de clasificación diagnóstica")
    if type(datos.get("dimension_salida")) is not int or datos["dimension_salida"] != len(metadata.vocabulario):
        raise ValueError("La dimensión de salida no coincide con el vocabulario")
    if len(metadata.vocabulario) < 2 or (datos["tipo_tarea"] == "clasificacion_binaria" and len(metadata.vocabulario) != 2):
        raise ValueError("El vocabulario no coincide con el tipo de clasificación")
    contrato = ContratoPreprocesamiento.model_validate(datos.get("preprocesamiento"))
    configuracion = {
        "backbone": datos["backbone"], "dimension_embedding": datos.get("dimension_embedding"),
        "entrada": contrato.resolucion_salida.model_dump(mode="json"),
        "normalizacion": contrato.normalizacion_tensor.model_dump(mode="json"),
    }
    if metadata.tipo_modelo == "nn_mlp":
        configuracion["clasificador"] = ADAPTADOR_CLASIFICADOR.validate_python(
            datos.get("clasificador"),
        ).model_dump(mode="json")
    estados = {"cabeza": checkpoint.get("estado_cabeza")}
    if "estado_backbone" in checkpoint:
        estados["backbone"] = checkpoint["estado_backbone"]
    else:
        configuracion["referencia_pesos"] = datos.get("pesos")
    identidad = _identificarPredictor(metadata, configuracion, estados)
    calibrador, regla = _componentesInternos(checkpoint, datos, identidad)
    backbone, cabeza, _ = restaurarCheckpoint(checkpoint, dispositivo)
    for componente, modulo in (("cabeza", cabeza), ("backbone", backbone)):
        if componente in estados:
            for clave, tensor in modulo.state_dict().items():
                if clave in estados[componente] and tensor.dtype != estados[componente][clave].dtype:
                    raise ValueError(f"Tipo de tensor incompatible en {componente}.{clave}")
    return PredictorLineal(
        metadata=metadata, identidad=identidad, dispositivo=str(next(cabeza.parameters()).device),
        calibrador_interno=calibrador, regla_interna=regla,
        backbone=backbone, cabeza=cabeza.requires_grad_(False), contrato_imagen=contrato,
    )

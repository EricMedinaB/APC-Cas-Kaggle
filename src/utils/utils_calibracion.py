"""
Created on 04/12/2026
@author: Eric Medina

Contratos serializables para calibración y reglas de decisión diagnosticadas.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

from models.modelos import CampoDiagnostico, Diagnostico2


HuellaSHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


def jsonCanonico(datos: JsonValue) -> bytes:
    return json.dumps(datos, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


class IdentidadPredictor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256_predictor: HuellaSHA256
    diagnostico: CampoDiagnostico
    vocabulario: tuple[Diagnostico2, ...] = Field(min_length=1)
    unidad_prediccion: Literal["imagen", "paciente"]


class ContratoCalibrador(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version_formato: Literal[1]
    tipo_calibrador: str = Field(min_length=1, strict=True)
    tipo_entrada: Literal["probabilidades", "logits"]
    predictor: IdentidadPredictor
    parametros: dict[str, JsonValue]
    procedencia_ajuste: dict[str, JsonValue] = Field(min_length=1)

    def huella(self) -> str:
        return sha256(jsonCanonico(self.model_dump(mode="json"))).hexdigest()


class CalibradorBase(ABC):
    @abstractmethod
    def ajustar(
        self, etiquetas_reales: np.ndarray, probabilidades: np.ndarray, logits: np.ndarray | None = None,
    ) -> None:
        """Ajusta sobre datos de desarrollo."""
        raise NotImplementedError

    @abstractmethod
    def calibrar(self, probabilidades: np.ndarray, logits: np.ndarray | None = None) -> np.ndarray:
        """Devuelve probabilidades N × C en el orden de entrada."""
        raise NotImplementedError


# Cada constructor interpreta y valida los parámetros de su método.
CARGADORES_CALIBRADORES: dict[str, Callable[[ContratoCalibrador], CalibradorBase]] = {}


def cargarCalibrador(
    contrato: ContratoCalibrador, predictor: IdentidadPredictor,
) -> CalibradorBase:
    if contrato.predictor != predictor:
        raise ValueError("El calibrador es incompatible con la identidad, el diagnóstico, el vocabulario o la unidad del predictor")
    contrato.huella()  # Comprueba también que los parámetros y la procedencia sean JSON finito.
    constructor = CARGADORES_CALIBRADORES.get(contrato.tipo_calibrador)
    if constructor is None:
        raise ValueError(f"Tipo de calibrador no soportado: {contrato.tipo_calibrador!r}")
    calibrador = constructor(contrato)
    if not isinstance(calibrador, CalibradorBase):
        raise TypeError("El cargador debe devolver un CalibradorBase")
    return calibrador


class ReglaDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version_formato: Literal[1]
    metodo: Literal["threshold_binario"]
    predictor: IdentidadPredictor
    clase_positiva: Diagnostico2
    umbral: FiniteFloat = Field(ge=0, le=1, strict=True)
    operador: Literal[">=", ">"]
    espacio: Literal["probabilidades_originales", "probabilidades_calibradas"]
    sha256_calibrador: HuellaSHA256 | None = None

    @model_validator(mode="after")
    def validarEspacio(self):
        if (self.espacio == "probabilidades_calibradas") != (self.sha256_calibrador is not None):
            raise ValueError("El espacio calibrado exige la huella del calibrador y el espacio original no la admite")
        return self

    def validarCompatibilidad(self, predictor: IdentidadPredictor, calibrador: ContratoCalibrador | None) -> None:
        if self.predictor != predictor:
            raise ValueError("El umbral es incompatible con la identidad, el diagnóstico, el vocabulario o la unidad del predictor")
        if len(predictor.vocabulario) != 2 or self.clase_positiva not in predictor.vocabulario:
            raise ValueError("El umbral binario requiere dos clases y una clase positiva del vocabulario")
        huella = calibrador.huella() if calibrador is not None else None
        if self.sha256_calibrador != huella:
            raise ValueError("El espacio o la huella del umbral no corresponde al calibrador efectivo")

    def decidir(self, probabilidades: np.ndarray) -> np.ndarray:
        positiva = self.predictor.vocabulario.index(self.clase_positiva)
        puntuaciones = probabilidades[:, positiva]
        supera = puntuaciones >= self.umbral if self.operador == ">=" else puntuaciones > self.umbral
        return np.where(supera, positiva, 1 - positiva)


def leerContratoCalibrador(fuente: Path | dict) -> ContratoCalibrador:
    if isinstance(fuente, Path):
        return ContratoCalibrador.model_validate_json(fuente.read_text(encoding="utf-8"))
    return ContratoCalibrador.model_validate(fuente)


def leerReglaDecision(fuente: Path | dict) -> ReglaDecision:
    if isinstance(fuente, Path):
        return ReglaDecision.model_validate_json(fuente.read_text(encoding="utf-8"))
    return ReglaDecision.model_validate(fuente)

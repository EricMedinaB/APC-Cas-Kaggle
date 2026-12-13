"""
Created on 09/12/2026
@author: Eric Medina

Parámetros específicos y expansión de la comparación de modelos congelados.
"""

from dataclasses import dataclass
from itertools import product
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.mod_clasificadores import (
    Activacion, Booleano, CapasOcultas, ClasificadorLinear, ClasificadorMLP,
    ConfiguracionClasificador, Dropout, EnteroPositivo, Normalizacion,
)
from models.mod_metricas_clasificacion import (
    EvaluacionComparativa as EvaluacionCongelados,
    GraficosComparativos as GraficosCongelados,
)


Positivo = Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
NoNegativo = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]
Fraccion = Annotated[float, Field(ge=0, lt=1, strict=True)]
Alias = Annotated[str, Field(min_length=1)]


class OpcionesComparacion(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FoldCongelado(OpcionesComparacion):
    npz: Alias
    preprocesamiento: Alias


class GridClasificadorMLP(OpcionesComparacion):
    tipo: Literal["mlp"] = "mlp"
    capas_ocultas: list[CapasOcultas] = Field(min_length=1, default_factory=lambda: [[128]])
    activacion: list[Activacion] = Field(min_length=1, default_factory=lambda: ["relu"])
    dropout: list[Dropout] = Field(min_length=1, default_factory=lambda: [0.0])
    normalizacion: list[Normalizacion] = Field(min_length=1, default_factory=lambda: ["ninguna"])
    bias: list[Booleano] = Field(min_length=1, default_factory=lambda: [True])


GridClasificador = Annotated[ClasificadorLinear | GridClasificadorMLP, Field(discriminator="tipo")]


class GridEntrenamiento(OpcionesComparacion):
    learning_rate: list[Positivo] = Field(min_length=1, default_factory=lambda: [0.001])
    weight_decay: list[NoNegativo] = Field(min_length=1, default_factory=lambda: [0.0001])
    epocas: list[EnteroPositivo] = Field(min_length=1, default_factory=lambda: [30])
    batch_size: list[EnteroPositivo] = Field(min_length=1, default_factory=lambda: [64])
    ponderar_por_paciente: list[Booleano] = Field(min_length=1, default_factory=lambda: [True])
    balancear_clases: list[Booleano] = Field(min_length=1, default_factory=lambda: [False])


class OpcionesAdam(OpcionesComparacion):
    tipo: Literal["adam", "adamw"] = "adamw"
    betas: tuple[Fraccion, Fraccion] = (0.9, 0.999)
    eps: Positivo = 1e-8
    amsgrad: Booleano = False


class OpcionesSGD(OpcionesComparacion):
    tipo: Literal["sgd"] = "sgd"
    momentum: NoNegativo = 0.0
    dampening: NoNegativo = 0.0
    nesterov: Booleano = False

    @model_validator(mode="after")
    def validarNesterov(self):
        if self.nesterov and (self.momentum <= 0 or self.dampening != 0):
            raise ValueError("Nesterov requiere momentum positivo y dampening cero")
        return self


class OpcionesRMSprop(OpcionesComparacion):
    tipo: Literal["rmsprop"] = "rmsprop"
    alpha: Fraccion = 0.99
    eps: Positivo = 1e-8
    momentum: NoNegativo = 0.0
    centered: Booleano = False


OptimizadorCongelado = Annotated[OpcionesAdam | OpcionesSGD | OpcionesRMSprop, Field(discriminator="tipo")]


class GuardadoModelos(OpcionesComparacion):
    estrategia: Literal[
        "ninguno", "todos", "mejores_globales", "mejores_por_backbone", "mejores_por_backbone_clasificador",
    ] = "mejores_por_backbone"
    top_k: EnteroPositivo = 1


@dataclass(frozen=True)
class ConfiguracionCongelada:
    id: str
    entrada: str
    clasificador: ConfiguracionClasificador
    entrenamiento: dict


def _expandirGrid(grid: dict):
    # dict conserva el orden del contrato y elimina los valores repetidos en cada eje.
    ejes = [dict.fromkeys(tuple(v) if isinstance(v, list) else v for v in valores) for valores in grid.values()]
    for valores in product(*ejes):
        yield dict(zip(grid, valores, strict=True))


def expandirConfiguraciones(backbones, clasificadores, entrenamiento) -> list[ConfiguracionCongelada]:
    """Expande el producto cartesiano sin acceder a los datos del experimento."""
    arquitecturas = {}
    for grid in clasificadores:
        opciones = ({},) if grid.tipo == "linear" else _expandirGrid(grid.model_dump(exclude={"tipo"}))
        for valores in opciones:
            clasificador = ClasificadorLinear() if grid.tipo == "linear" else ClasificadorMLP(**valores)
            arquitecturas.setdefault(clasificador.model_dump_json(), clasificador)
    hiperparametros = list(_expandirGrid(entrenamiento.model_dump()))
    combinaciones = product(backbones, arquitecturas.values(), hiperparametros)
    return [
        ConfiguracionCongelada(f"c{i:03d}", entrada.id, clasificador, valores)
        for i, (entrada, clasificador, valores) in enumerate(combinaciones, 1)
    ]

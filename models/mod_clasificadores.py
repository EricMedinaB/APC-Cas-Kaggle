"""
Created on 09/12/2026
@author: Eric Medina

Arquitecturas concretas de las cabezas diagnósticas.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


EnteroPositivo = Annotated[int, Field(gt=0, strict=True)]
Dropout = Annotated[float, Field(ge=0, lt=1, strict=True)]
Booleano = Annotated[bool, Field(strict=True)]
CapasOcultas = Annotated[list[EnteroPositivo], Field(min_length=1)]
Activacion = Literal["relu", "gelu", "leaky_relu", "silu", "tanh"]
Normalizacion = Literal["ninguna", "layer_norm"]


class ClasificadorLinear(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipo: Literal["linear"] = "linear"


class ClasificadorMLP(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipo: Literal["mlp"] = "mlp"
    capas_ocultas: CapasOcultas = Field(default_factory=lambda: [128])
    activacion: Activacion = "relu"
    dropout: Dropout = 0.0
    normalizacion: Normalizacion = "ninguna"
    bias: Booleano = True


ConfiguracionClasificador = Annotated[ClasificadorLinear | ClasificadorMLP, Field(discriminator="tipo")]
ADAPTADOR_CLASIFICADOR = TypeAdapter(ConfiguracionClasificador)

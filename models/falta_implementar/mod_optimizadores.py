"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

# ==================
# OPTIMIZADORES
# ==================

# AdamW

class ParametrosOptimizadorAdamW (BaseModel):
    lr: float = 0.001
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-08
    weight_decay: float = 0.01
    amsgrad: bool = False
    maximize: bool = False
    foreach: bool | None = None
    capturable: bool = False
    differentiable: bool = False
    fused: bool | None = None

# SGD

class ParametrosSGD (BaseModel):
    lr: float = 0.001
    momentum: float = 0
    dampening: float = 0
    weight_decay: float = 0
    nesterov: bool = False
    maximize: bool = False
    foreach: bool | None = None
    differentiable: bool = False
    fused: bool | None = None

# Configuración por tipo de optimizador

class AdamWConfig(BaseModel):
    type: Literal["AdamW"] = "AdamW"
    params: ParametrosOptimizadorAdamW  = Field(default_factory=ParametrosOptimizadorAdamW)

class SGDConfig(BaseModel):
    type: Literal["SGD"] = "SGD"
    params: ParametrosSGD  = Field(default_factory=ParametrosSGD)

OptimizerConfig = Annotated[
    AdamWConfig | SGDConfig,
    Field(discriminator="type")
]

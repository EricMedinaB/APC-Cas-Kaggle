"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from models.falta_implementar.mod_optimizadores import OptimizerConfig

# ===============
# HIPERPARÁMETROS
# ===============

class HiperparametrosBase(BaseModel):
    pass

# Parámetros de entrenamiento

class HiperparametrosModelo(BaseModel):
    peso_regularizacion: float
    batch_size: int
    optimizador: OptimizerConfig
    resolucion: Resolucion = 224

# Resoluciones admitidas para las imágenes

Resolucion = Literal[224, 384, 392, 448]


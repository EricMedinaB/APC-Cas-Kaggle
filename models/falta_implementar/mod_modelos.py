"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

# ==========
# MODELOS
# ==========

# Backbone

BackBone = Literal[
    "ResNet-50 V1",
    "ResNet-50 V2",
    "ResNet-152 V2",

    "ViT-Base/16 224",
    "ViT-Large/16 224",
    "ViT-Large/14 registres",

    "ConvNeXt-Base",
    "ConvNeXt-Large",
    "ConvNeXt V2-Base",

    "Swin-Base",
    "Swin V2-Base",
    "Swin V2-Large",

    "DINOv2 ViT-Base/14",
    "DINOv2 ViT-Large/14",

    "PanDerm-Base",
    "PanDerm-Large",
    "DermLIP-PanDerm"
]

# Clasificador

ActivationFunction = Literal[
    "relu"
]

class ClasificadorLinear(BaseModel):
    type: Literal["linear"] = "linear"
    in_features: int
    

Clasificador = Literal["linear", "KNN", "hidden"]

class Modelo(BaseModel):
    backbone = BackBone
    clasificador: None
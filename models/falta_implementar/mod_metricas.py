"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from models.modelos import Diagnostico1, Diagnostico2

# ========
# MÉTRICAS
# ========

# Rendimiento

class MetricasRendimiento(BaseModel):
    confusion_matrix: np.ndarray # Mejor no guardar esto en JSON, mejor guardar la ruta al NPZ
    accuracy: float
    balanced_accuracy: float
    precision: dict[Diagnostico1 | Diagnostico2, float]
    recall: dict[Diagnostico1 | Diagnostico2, float]
    auroc: float
    aupr: float

# Mapas de características

class MetricasMapasCaracteristicas(BaseModel):
    silhouette_score: float
    davies_bouldin_index: float
    calinski_harabasz_index: float
    knn: MetricasRendimiento
    kmeans: None | MetricasKMeans

class MetricasKMeans(BaseModel):
    ari: float
    nmi: float
    ami: float

# Calibración

class MetricasCalibraje(BaseModel):
    ece: float
    classwise_ece: float
    brier_score: float
    nll: float
    calibration_intercept: float | None
    calibration_slope: float | None

# XAI local

class MetricasXaiLocal(BaseModel):
    pass
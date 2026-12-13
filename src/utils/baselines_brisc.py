"""Transformación fija y estimadores de referencia de BRISC."""

from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.utils.preprocesamiento_brisc import prepararImagen

LADO_KNN = 64
VECINOS_KNN = 5


def vectorKNN(imagen: Image.Image) -> np.ndarray:
    preparada, _ = prepararImagen(imagen, (LADO_KNN, LADO_KNN), "L", "bilinear")
    return np.asarray(preparada, dtype=np.float32).reshape(-1) / 255


def vectoresKNN(rutas) -> np.ndarray:
    """Transformador serializable para la inferencia sobre rutas de imágenes."""
    vectores = []
    for ruta in rutas:
        with Image.open(Path(ruta)) as imagen:
            vectores.append(vectorKNN(imagen))
    return np.stack(vectores)


def crearBaseline(tipo):
    if tipo == "mayoritaria":
        return DummyClassifier(strategy="most_frequent")
    if tipo == "knn":
        return KNeighborsClassifier(n_neighbors=VECINOS_KNN, metric="euclidean", weights="uniform", algorithm="brute",
                                    n_jobs=1)
    raise ValueError(f"Baseline desconocida: {tipo}")


def pipelineKNN(clasificador):
    """Combina un transformador sin estado con el KNN ajustado en los vectores equivalentes."""
    return Pipeline([("pixeles", FunctionTransformer(vectoresKNN, validate=False)), ("knn", clasificador)])

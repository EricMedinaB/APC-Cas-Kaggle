"""Datos sintéticos para probar contratos BRISC sin depender de datos locales."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.utils.utils_brisc import DIAGNOSTICOS, SPLITS, TUMORES


def crearEstructura(raiz: Path) -> Path:
    for split in SPLITS:
        for diagnostico in DIAGNOSTICOS:
            (raiz / split / diagnostico).mkdir(parents=True)
    return raiz


def crearImagen(raiz, split, indice, tumor="gl", plano="ax", *, pixeles=None, tamano=(23, 19)):
    ruta = raiz / split / TUMORES[tumor] / f"brisc2025_{split}_{indice:05d}_{tumor}_{plano}_t1.jpg"
    if pixeles is None:
        desplazamiento = indice + (1000 if split == "test" else 0)
        pixeles = np.random.default_rng(desplazamiento).integers(0, 256, tamano[::-1], dtype=np.uint8)
    Image.fromarray(pixeles).save(ruta, format="JPEG")
    return ruta


@pytest.fixture
def sintetico(tmp_path):
    raiz = crearEstructura(tmp_path / "brisc2025")
    for split, repeticiones in (("train", 6), ("test", 1)):
        indice = 1
        for tumor in TUMORES:
            for plano in ("ax", "co", "sa"):
                for repeticion in range(repeticiones):
                    lado = 20 + indice % 3
                    tamano = (512, 512) if split == "train" and repeticion == 0 else (lado, lado + indice % 2)
                    crearImagen(raiz, split, indice, tumor, plano, tamano=tamano)
                    indice += 1
    return raiz

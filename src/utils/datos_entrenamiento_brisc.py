"""Identidad y procedencia de train y de las asignaciones publicadas por el EDA."""

import csv
import io
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from models.mod_artefactos import Artefacto, EspecificacionArtefacto
from models.mod_experimentos import ASIGNACIONES_BRISC
from src.utils.importacion_artefactos import sha256Recurso
from src.utils.utils_brisc import DIAGNOSTICOS, PATRON_HASH, cargarManifest

COLUMNAS_FOLDS = ("relative_path", "fold")


def publicar(tipo: str, ruta: Path, origen: dict) -> Artefacto:
    return Artefacto(tipo=tipo, ruta=ruta, metadata={**origen, "sha256": sha256Recurso(ruta)})


def salidas(tipos: dict[str, str]) -> dict[str, EspecificacionArtefacto]:
    return {clave: EspecificacionArtefacto(tipo=tipo) for clave, tipo in tipos.items()}


def validarTipos(esperados: dict[str, str], recibidos: dict[str, str]) -> None:
    if esperados != recibidos:
        raise ValueError(f"Tipos de artefactos incompatibles. Esperados {esperados}, recibidos {recibidos}.")


def verificarOrigen(artefacto: Artefacto, tipo: str, origen: dict) -> str:
    if artefacto.tipo != tipo:
        raise ValueError(f"Se esperaba {tipo} en {artefacto.ruta}")
    if any(artefacto.metadata.get(campo) != valor for campo, valor in origen.items()):
        raise ValueError(f"Procedencia incompatible: {artefacto.ruta}")
    huella = artefacto.metadata.get("sha256")
    if not isinstance(huella, str) or not PATRON_HASH.fullmatch(huella):
        raise ValueError(f"Falta un SHA-256 válido del artefacto: {artefacto.ruta}")
    return huella


def leerArtefacto(artefacto: Artefacto, tipo: str, origen: dict) -> tuple[bytes, str]:
    esperado = verificarOrigen(artefacto, tipo, origen)
    datos = artefacto.ruta.read_bytes()
    if sha256(datos).hexdigest() != esperado:
        raise ValueError(f"El SHA-256 del artefacto ha cambiado: {artefacto.ruta}")
    return datos, esperado


def leerTabla(contenido: bytes, columnas: tuple[str, ...]) -> list[dict[str, str]]:
    lector = csv.DictReader(io.StringIO(contenido.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(lector.fieldnames or ()) != columnas:
        raise ValueError(f"Columnas esperadas: {columnas}")
    filas = list(lector)
    if any(None in fila or not all(fila.values()) for fila in filas):
        raise ValueError("El CSV contiene filas incompletas o columnas adicionales")
    return filas


def validarCobertura(rutas: list[str], esperadas: tuple[str, ...]) -> None:
    if any(not ruta.startswith("train/") for ruta in rutas):
        raise ValueError("Las entradas de entrenamiento solo admiten rutas de train")
    presentes = set(rutas)
    if len(presentes) != len(rutas):
        raise ValueError("Hay rutas duplicadas en el artefacto")
    faltan, sobran = set(esperadas) - presentes, presentes - set(esperadas)
    if faltan or sobran:
        raise ValueError(f"Cobertura de train incompatible. Faltan {len(faltan)} rutas y sobran {len(sobran)}")


@dataclass(frozen=True)
class DatosTrainBRISC:
    filas: list[dict]
    rutas: tuple[str, ...]
    etiquetas: np.ndarray
    origen: dict[str, str]
    folds: np.ndarray | None = None

    def indices(self, fold: int) -> tuple[np.ndarray, np.ndarray]:
        if self.folds is None or fold not in self.folds:
            raise ValueError(f"No existe el fold de validación {fold}")
        return np.flatnonzero(self.folds != fold), np.flatnonzero(self.folds == fold)


def validarAsignaciones(contenido: bytes, rutas: tuple[str, ...], etiquetas: np.ndarray, n_folds: int) -> np.ndarray:
    if etiquetas.shape != (len(rutas),):
        raise ValueError("Las etiquetas no corresponden a las rutas de train")
    filas = leerTabla(contenido, COLUMNAS_FOLDS)
    validarCobertura([r["relative_path"] for r in filas], rutas)
    if type(n_folds) is not int or n_folds < 2 or any(not re.fullmatch(r"0|[1-9][0-9]{0,8}", r["fold"]) for r in filas):
        raise ValueError("Se requieren identificadores de fold enteros desde cero")
    por_ruta = {r["relative_path"]: int(r["fold"]) for r in filas}
    folds = np.array([por_ruta[ruta] for ruta in rutas], dtype=int)
    if n_folds > len(rutas) or set(folds.tolist()) != set(range(n_folds)):
        raise ValueError("Las asignaciones no coinciden con los folds publicados")
    clases = set(range(len(DIAGNOSTICOS)))
    for k in range(n_folds):
        if set(etiquetas[folds == k].tolist()) != clases:
            raise ValueError(f"Faltan clases reales en la validación del fold {k}")
    return folds


def cargarTrain(contexto, *, con_folds: bool) -> DatosTrainBRISC:
    if not contexto.ruta_manifest or not contexto.hash_manifest or not contexto.hash_dataset:
        raise ValueError("El entrenamiento requiere el manifest y las huellas de reproducibilidad del pipeline")
    manifest = cargarManifest(contexto.ruta_manifest, contexto.hash_manifest)
    filas = manifest.train()
    rutas = tuple(r["relative_path"] for r in filas)
    etiquetas = np.array([DIAGNOSTICOS.index(r["tumor_label"]) for r in filas], dtype=int)
    if len(set(etiquetas.tolist())) != len(DIAGNOSTICOS) or any(r["sha256"] is None for r in filas):
        raise ValueError("Train debe contener los cuatro diagnósticos y un SHA-256 válido por imagen")
    origen = {"sha256_manifest": manifest.sha256, "sha256_dataset": contexto.hash_dataset}
    folds = None
    if con_folds:
        artefacto = contexto.entradas[ASIGNACIONES_BRISC]
        contenido, huella = leerArtefacto(artefacto, "csv", {**origen, "split": "train"})
        folds = validarAsignaciones(contenido, rutas, etiquetas, artefacto.metadata.get("n_folds"))
        fold_por_hash = {}
        for fila, fold in zip(filas, folds, strict=True):
            if fold_por_hash.setdefault(fila["sha256"], fold) != fold:
                raise ValueError("Hay duplicados exactos de train repartidos entre folds")
        origen["sha256_asignaciones"] = huella
    return DatosTrainBRISC(filas, rutas, etiquetas, origen, folds)

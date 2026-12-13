"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

"""Captura de procedencia y fijación de semillas cuando están disponibles las librerías."""

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from models.mod_reproducibilidad import Equipo
from models.modelos import Seed

def fijarSemilla(semilla: int | Seed, *, actualizar_entorno: bool = True) -> None:
    """Fija la semilla en Python, NumPy y PyTorch y configura su determinismo."""
    if semilla < 0:
        raise ValueError("La semilla debe ser un entero no negativo.")
    
    # Los nuevos intérpretes heredan la variable. El proceso actual fija su hash al arrancar.
    if actualizar_entorno:
        os.environ["PYTHONHASHSEED"] = str(semilla)
    
    
    random.seed(semilla)
    
    np.random.seed(semilla)
    
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    print(f'Semilla fijada: {semilla}')

def obtenerFechaInicioUTC() -> datetime:
    return datetime.now(timezone.utc)

def obtenerCommitGit(carpeta: Path) -> str | None:
    """Devuelve el commit del repositorio que contiene la carpeta, si está disponible."""
    try:
        proceso = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=carpeta,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return proceso.stdout.strip() or None

def obtenerGitDirty(carpeta: Path | str) -> bool | None:
    try:
        # Localizar la raíz del repositorio
        proceso_raiz = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=carpeta,
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        )

        raiz_git = Path(proceso_raiz.stdout.strip())

        # Comprobar modificaciones
        proceso_estado = subprocess.run(
            [
                "git",
                "status",
                "--porcelain=v1",
                "--untracked-files=normal"
            ],
            cwd=raiz_git,
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        )

        return bool(proceso_estado.stdout.strip())
    except (
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired
    ):
        return None

def obtenerVersionesPaquetes() -> dict[str, str]:
    return {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
    }

def obtenerVersionPython() -> str:
    return sys.version

def obtenerEjecutablePython() -> str:
    return sys.executable

def obtenerEquipo() -> Equipo:
    equipo = Equipo(
        plataforma= platform.platform(),
        procesador= platform.processor(),
        gpu= None,
        cuda= None,
        vram_bytes= None
    )

    if torch.cuda.is_available():
        equipo.gpu = torch.cuda.get_device_name(0)
        equipo.cuda = torch.version.cuda
        equipo.vram_bytes = torch.cuda.get_device_properties(0).total_memory
    
    return equipo

# Guardar pip freeze (Para generar requirements-freeze.txt)
def guardarDependencias(ruta: Path | str) -> None:
    ruta = Path(ruta)

    resultado = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True
    )

    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        resultado.stdout,
        encoding="utf-8"
    )

def obtenerConfiguracionDeterminismo(
) -> dict[str, bool | str | None]:

    return {
        "torch_deterministic_algorithms":
            torch.are_deterministic_algorithms_enabled(),

        "torch_warn_only":
            torch.is_deterministic_algorithms_warn_only_enabled(),

        "cudnn_deterministic":
            torch.backends.cudnn.deterministic,

        "cudnn_benchmark":
            torch.backends.cudnn.benchmark,

        "pythonhashseed_entorno":
            os.environ.get("PYTHONHASHSEED"),

        "cublas_workspace_config":
            os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    }

# ========
# DATASET
# ========

EstadoArchivo = tuple[int, int, int, int, int]


def estadoArchivo(datos: os.stat_result) -> EstadoArchivo:
    """Identidad y atributos del archivo para detectar cambios entre lecturas."""
    return datos.st_dev, datos.st_ino, datos.st_size, datos.st_mtime_ns, datos.st_ctime_ns


def sha256Archivo(ruta: Path | str) -> str:
    ruta = Path(ruta)
    
    if not ruta.is_file():
        raise ValueError(f"No existe el archivo para calcular SHA-256: {ruta}")
    resumen = hashlib.sha256()
    with ruta.open("rb") as fichero:
        for bloque in iter(lambda: fichero.read(1024 * 1024), b""):
            resumen.update(bloque)
    return resumen.hexdigest()



def generarManifestDataset(
    ruta_dataset: Path | str, *, permitir_vacio: bool = False, omitir_enlaces: bool = False,
) -> dict:
    """
    Genera un manifest determinista del dataset.

    Incluye la ruta relativa y el SHA-256 de
    los archivos de imágenes y CSV.

    Los archivos se ordenan por su ruta relativa
    para obtener un resultado determinista.
    """

    ruta_dataset = Path(ruta_dataset)

    if not ruta_dataset.is_dir():
        raise ValueError(
            f"No existe el directorio: {ruta_dataset}"
        )

    # Extensiones incluidas en el dataset
    extensiones = {
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
        ".dcm",
        ".csv"
    }

    archivos = sorted(
        (
            ruta
            for ruta in ruta_dataset.rglob("*")
            if (
                ruta.is_file()
                and ruta.suffix.lower() in extensiones
                and (not omitir_enlaces or ruta.resolve() == ruta.absolute())
            )
        ),
        key=lambda ruta: (
            ruta.relative_to(ruta_dataset).as_posix()
        )
    )

    if not archivos and not permitir_vacio:
        raise ValueError(
            f"No se encontraron archivos compatibles "
            f"en el dataset: {ruta_dataset}"
        )

    manifest = {
        "version": "1",
        "files": [
            {
                "path": ruta.relative_to(
                    ruta_dataset
                ).as_posix(),

                "sha256": sha256Archivo(ruta)
            }
            for ruta in archivos
        ]
    }

    return manifest



def sha256Dataset(
    ruta_dataset: Path | str,
    manifest: dict | None = None
) -> str:
    """
    Calcula el SHA-256 del dataset a partir de su manifest.

    Si se proporciona un manifest, evita recalcular
    los hashes individuales de las imágenes.
    """

    if manifest is None:
        manifest = generarManifestDataset(ruta_dataset)

    contenido = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False
    ).encode("utf-8")

    return hashlib.sha256(contenido).hexdigest()

"""
Created on 24/11/2026
@author: Eric Medina

Lectura, normalización y comprobaciones previas al Pipeline.

No crea directorios de ejecución ni calcula hashes del dataset.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch

from models.mod_pipeline import ParametrosPipeline


RAIZ_PROYECTO = Path(__file__).resolve().parents[2]


def _rutaAbsoluta(ruta: Path | str, relativa_a: Path) -> Path:
    ruta_obj = Path(ruta).expanduser()
    if not ruta_obj.is_absolute():
        ruta_obj = relativa_a / ruta_obj
    return ruta_obj.resolve()


def cargarParametrosPipeline(ruta_config: Path | str) -> ParametrosPipeline:
    """Carga el JSON y valida los modelos con la ruta del JSON como contexto.

    Cada modelo de experimento puede resolver sus rutas relativas sin que
    este cargador tenga que conocer los tipos o campos de los experimentos.
    """
    ruta_config = Path(ruta_config).expanduser().resolve()
    if not ruta_config.is_file():
        raise FileNotFoundError(f"No existe el JSON de configuración: {ruta_config}")

    try:
        datos = json.loads(ruta_config.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON mal formado en {ruta_config}: {exc}") from exc

    if not isinstance(datos, dict):
        raise ValueError("El JSON de configuración debe contener un objeto.")

    return ParametrosPipeline.model_validate(
        datos,
        context={"directorio_configuracion": ruta_config.parent},
    )


def prepararParametrosPipeline(
    parametros: ParametrosPipeline,
    ruta_config: Path | str,
    salida: Path | str | None = None,
) -> ParametrosPipeline:
    """Devuelve una configuración validada con rutas absolutas.

    Prioridad de destino: --salida > ruta del JSON > destino único automático.
    Rutas relativas del JSON: respecto al JSON.
    --salida relativa: respecto al directorio actual de la consola.
    """
    directorio_config = Path(ruta_config).expanduser().resolve().parent

    dataset = _rutaAbsoluta(parametros.ruta_dataset, directorio_config)
    if salida is not None:
        destino = _rutaAbsoluta(salida, Path.cwd())
    elif parametros.ruta is not None:
        destino = _rutaAbsoluta(parametros.ruta, directorio_config)
    else:
        marca_tiempo = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        sufijo = uuid4().hex[:8]
        destino = (
            RAIZ_PROYECTO / "Resultados_Experimentos"
            / f"pipeline_{parametros.id}_{marca_tiempo}_{sufijo}"
        )

    datos = parametros.model_dump(mode="python")
    datos["ruta_dataset"] = dataset
    if parametros.ruta_manifest is not None:
        datos["ruta_manifest"] = _rutaAbsoluta(parametros.ruta_manifest, directorio_config)
    datos["ruta"] = destino
    return ParametrosPipeline.model_validate(datos)


def validarPreparacionPipeline(parametros: ParametrosPipeline) -> bool:
    """Valida el acceso al dataset e informa de GPU; no exige tener una.

    Retorna True si existe GPU compatible con PyTorch (CUDA o MPS).
    """
    ruta_dataset = Path(parametros.ruta_dataset).expanduser().resolve()
    if not ruta_dataset.is_dir():
        raise NotADirectoryError(
            f"El dataset no existe o no es un directorio: {ruta_dataset}"
        )
    if not os.access(ruta_dataset, os.R_OK | os.X_OK):
        raise PermissionError(f"No hay permisos para leer el dataset: {ruta_dataset}")
    try:
        with os.scandir(ruta_dataset) as entradas:
            next(entradas, None)
    except OSError as exc:
        raise PermissionError(
            f"No se puede acceder al contenido del dataset: {ruta_dataset}"
        ) from exc

    print(f"    [OK        ] Dataset accesible: {ruta_dataset}", flush=True)

    if parametros.ruta_manifest is not None:
        manifest = Path(parametros.ruta_manifest)
        if manifest.suffix.lower() != ".csv":
            raise ValueError(f"ruta_manifest debe señalar a un CSV: {manifest}")
        with manifest.open("rb") as fichero:
            fichero.read(1)
        print(f"    [OK        ] Manifest accesible: {manifest}", flush=True)

    cuda = torch.cuda.is_available()
    mps = bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )
    if cuda:
        nombre = torch.cuda.get_device_name(0)
        print(f"    [GPU       ] CUDA disponible: {nombre}", flush=True)
    elif mps:
        print("    [GPU       ] Apple MPS disponible.", flush=True)
    else:
        print(
            "    [AVISO     ] No se detecta GPU compatible con PyTorch; "
            "podrás ejecutar experimentos que admitan CPU.",
            flush=True,
        )
    return cuda or mps

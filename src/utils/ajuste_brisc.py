"""Ajuste de cabezas AdamW y checkpoints BRISC con pesos congelados verificables."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.mod_entrenamiento_brisc import ConfiguracionGanadoraBRISC
from src.utils.reproducibilidad import fijarSemilla
from src.utils.utils_brisc import DIAGNOSTICOS
from src.utils.utils_entrenamiento import (
    FORMATO_CHECKPOINT_BRISC, construirClasificador, crearBackbone, guardarCheckpoint,
    recorrerPerdidas, seleccionarDispositivo,
)


def pesosCabeza(etiquetas: np.ndarray, balancear: bool) -> torch.Tensor:
    """Calcula pesos exclusivamente a partir de las etiquetas entregadas para ajustar."""
    clases = len(DIAGNOSTICOS)
    if set(etiquetas.tolist()) != set(range(clases)):
        raise ValueError("El ajuste requiere etiquetas de las cuatro clases BRISC")
    if not balancear:
        return torch.ones(len(etiquetas))
    cuentas = np.bincount(etiquetas, minlength=clases)
    return torch.as_tensor(len(etiquetas) / (clases * cuentas[etiquetas]), dtype=torch.float32)


def ajustarCabeza(embeddings, etiquetas, clasificador, hiperparametros, semilla, dispositivo):
    """Inicializa una cabeza nueva y la ajusta durante el número fijo de épocas."""
    if embeddings.ndim != 2 or not embeddings.shape[1] or len(embeddings) != len(etiquetas):
        raise ValueError("Los embeddings de ajuste deben corresponder a las etiquetas")
    fijarSemilla(semilla, actualizar_entorno=False)
    cabeza = construirClasificador(clasificador, embeddings.shape[1], len(DIAGNOSTICOS)).to(dispositivo)
    optimizador = torch.optim.AdamW(cabeza.parameters(), lr=hiperparametros.learning_rate,
                                   weight_decay=hiperparametros.weight_decay)
    pesos = pesosCabeza(etiquetas, hiperparametros.balancear_clases)
    lotes = DataLoader(
        TensorDataset(embeddings, torch.as_tensor(etiquetas, dtype=torch.long), pesos),
        batch_size=hiperparametros.batch_size, shuffle=True, generator=torch.Generator().manual_seed(semilla),
    )
    perdida = nn.CrossEntropyLoss(reduction="none")
    historial = []
    for epoca in range(1, hiperparametros.epocas + 1):
        inicio = perf_counter()
        valor = recorrerPerdidas(cabeza, lotes, perdida, dispositivo, optimizador)
        historial.append({"epoca": epoca, "perdida_train": valor, "segundos": perf_counter() - inicio})
    return cabeza.eval(), historial


def predecirCabeza(cabeza, embeddings, dispositivo, batch_size):
    cabeza.eval()
    with torch.inference_mode():
        logits = torch.cat([cabeza(lote.to(dispositivo)).cpu() for lote in embeddings.split(batch_size)])
        if logits.shape != (len(embeddings), len(DIAGNOSTICOS)) or not torch.isfinite(logits).all():
            raise ValueError("La cabeza produjo puntuaciones inválidas")
        return logits.numpy(), logits.softmax(dim=1).numpy()


def publicarCheckpointBRISC(
    ruta: Path, estado_cabeza: dict, seleccion: ConfiguracionGanadoraBRISC,
    dimension: int, semilla: int, fold: int | None,
) -> None:
    guardarCheckpoint({
        "version_formato": FORMATO_CHECKPOINT_BRISC,
        "metadata": {
            "seleccion": seleccion.model_dump(mode="json"),
            "tipo_tarea": "clasificacion", "atributo_objetivo": "tumor_label",
            "dimension_embedding": dimension, "semilla": semilla, "fold_validacion": fold,
        },
        "estado_cabeza": estado_cabeza,
    }, ruta)


def restaurarCheckpointBRISC(datos, dispositivo):
    """Restaura la cabeza y los mismos pesos preentrenados desde la caché local."""
    if set(datos) != {"version_formato", "metadata", "estado_cabeza"}:
        raise ValueError("Contenido de checkpoint BRISC incompatible")
    metadata = datos["metadata"]
    if (set(metadata) != {"seleccion", "tipo_tarea", "atributo_objetivo",
                         "dimension_embedding", "semilla", "fold_validacion"}
            or metadata["tipo_tarea"] != "clasificacion" or metadata["atributo_objetivo"] != "tumor_label"):
        raise ValueError("Metadatos de checkpoint BRISC incompatibles")
    seleccion = ConfiguracionGanadoraBRISC.model_validate(metadata["seleccion"])
    destino = dispositivo if isinstance(dispositivo, torch.device) else seleccionarDispositivo(dispositivo)
    backbone, dimension, _ = crearBackbone(
        seleccion.preprocesamiento.backbone, destino, identificador_pesos=seleccion.preprocesamiento.pesos,
        referencia_pesos=seleccion.pesos.model_dump(),
    )
    if dimension != metadata["dimension_embedding"]:
        raise ValueError("Dimensión del backbone incompatible con el checkpoint BRISC")
    cabeza = construirClasificador(seleccion.clasificador, dimension, len(DIAGNOSTICOS))
    cabeza.load_state_dict(datos["estado_cabeza"], strict=True)
    return backbone, cabeza.to(destino).eval(), metadata

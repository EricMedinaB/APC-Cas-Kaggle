"""
Created on 09/12/2026
@author: Eric Medina

Folds preprocesados y extracción compartida de sus embeddings.
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from models.mod_experimentos import EntradaBackboneCongelado, ParametrosCompararModelosCongelados
from src.experimentos.contexto_experimento import ContextoExperimento
from src.utils.utils_dataset import (
    convertirArrayATexto, interpretarMetadatos, leerArraysNPZCanonico,
    leerClasesExperimentales, ordenarClasesDiagnosticas,
)
from src.utils.utils_entrenamiento import (
    ContratoPreprocesamiento, ImagenesPreparadas, cargarContratoPreprocesamiento, crearBackbone,
    extraerEmbeddings, identificarArtefactoEntrada, normalizarRutaImagen, resolverRutaImagen,
    mismaEjecucionPreprocesamiento, validarCompatibilidadPreprocesamiento, validarCorrespondenciaProcesada,
    validarOrigenesDisjuntos,
)


@dataclass
class FoldPreparado:
    numero: int
    contrato: ContratoPreprocesamiento
    fuente: dict
    pacientes: np.ndarray
    originales: np.ndarray
    clases: np.ndarray
    mapping: dict[str, str]
    nombres: tuple[str, ...]
    rutas: tuple[Path, ...]
    imagenes_originales: tuple[str, ...] | None
    huellas_originales: tuple[str, ...] | None
    huellas_png: tuple[str, ...] | None
    ids: np.ndarray
    etiquetas: np.ndarray | None = None

    @property
    def identidad_extraccion(self) -> tuple:
        return self.rutas, self.huellas_png


def _leerFold(contexto, referencia, diagnostico, entrada, numero, inicio) -> FoldPreparado:
    npz, documento = contexto.entradas[referencia.npz], contexto.entradas[referencia.preprocesamiento]
    fuente = identificarArtefactoEntrada(npz, referencia.npz, "npz")
    fuente_contrato = identificarArtefactoEntrada(documento, referencia.preprocesamiento, "json")
    contrato, raiz = cargarContratoPreprocesamiento(documento, npz, fuente["sha256"], entrada.backbone, contexto.ruta_dataset)
    arrays = leerArraysNPZCanonico(npz.ruta, alias=referencia.npz)
    nombres = tuple(normalizarRutaImagen(valor, raiz) for valor in convertirArrayATexto(arrays["rutas_imagenes"]))
    if not nombres or len(set(nombres)) != len(nombres):
        raise ValueError("El fold está vacío o contiene rutas de imagen duplicadas")
    rutas = tuple(resolverRutaImagen(nombre, raiz) for nombre in nombres)
    if len(set(rutas)) != len(rutas):
        raise ValueError("El fold contiene varias rutas a la misma imagen")

    tabla = pd.DataFrame({campo: pd.Series(convertirArrayATexto(array), dtype="string") for campo, array in arrays.items()})
    datos, calidad = interpretarMetadatos(tabla)
    for campo in ("id_paciente", diagnostico):
        if calidad[campo].ne("valido").any():
            raise ValueError(f"{campo} contiene etiquetas o identificadores ausentes o inválidos. Revisa los filtros de T")
    mapping = leerClasesExperimentales(npz.metadata).get(diagnostico, {})
    clases = datos[diagnostico].replace(mapping).to_numpy(dtype=str)
    origen = contrato.procedencia
    originales = hashes = None
    fuente_original = None
    if origen is not None:
        nombres_originales = validarCorrespondenciaProcesada(origen, nombres, raiz)
        if len(set(nombres_originales)) != len(nombres):
            raise ValueError("El fold contiene varias filas para la misma imagen original")
        base = origen.raiz_imagenes_origen
        originales = tuple((base / r).as_posix() if base is not None else r for r in nombres_originales)
        if origen.sha256_por_ruta_origen is not None:
            hashes = tuple(origen.sha256_por_ruta_origen[r] for r in nombres_originales)
        fuente_original = origen.model_dump(mode="json", exclude={"rutas_origen_por_procesada", "sha256_por_ruta_origen"})
    huellas = None
    if contrato.integridad_imagenes is not None:
        por_nombre = contrato.integridad_imagenes.imagenes_procesadas
        if por_nombre.keys() != set(nombres):
            raise ValueError("La integridad del contrato debe identificar todas las rutas del NPZ")
        huellas = tuple(por_nombre[n] for n in nombres)
    return FoldPreparado(
        numero, contrato, {
            "fold": numero,
            "npz": {"alias": referencia.npz, **fuente}, "preprocesamiento": {"alias": referencia.preprocesamiento, **fuente_contrato},
            "raiz_imagenes": str(raiz), "origen": fuente_original,
        },
        datos["id_paciente"].to_numpy(dtype=str), tabla[diagnostico].to_numpy(dtype=str), clases, mapping,
        nombres, rutas, originales, hashes, huellas, np.arange(inicio, inicio + len(nombres)),
    )


def _validarFoldEquivalente(referencia: FoldPreparado, fold: FoldPreparado) -> None:
    if len(referencia.ids) != len(fold.ids):
        raise ValueError("El número de imágenes difiere del fold equivalente de la primera entrada")
    if not np.array_equal(referencia.pacientes, fold.pacientes):
        raise ValueError("Los pacientes difieren del fold equivalente de la primera entrada")
    if not np.array_equal(referencia.originales, fold.originales):
        raise ValueError("Las etiquetas clínicas difieren del fold equivalente de la primera entrada")
    if referencia.imagenes_originales is not None and fold.imagenes_originales is not None:
        if referencia.imagenes_originales != fold.imagenes_originales or (
            referencia.huellas_originales is not None and fold.huellas_originales is not None
            and referencia.huellas_originales != fold.huellas_originales
        ):
            raise ValueError("La identidad o el orden de las imágenes originales difiere entre entradas")
        fold.fuente["correspondencia"] = "rutas_de_origen"
    elif referencia.nombres == fold.nombres and referencia.rutas == fold.rutas:
        fold.fuente["correspondencia"] = "rutas_coincidentes"
    else:
        fold.fuente["correspondencia"] = "orden_pacientes_y_etiquetas"


def prepararFolds(
    parametros: ParametrosCompararModelosCongelados, contexto: ContextoExperimento,
) -> tuple[dict[str, list[FoldPreparado]], tuple[str, ...], dict]:
    preparados = {}
    mapping = None
    primero = parametros.backbones[0].id
    for entrada in parametros.backbones:
        pacientes = set()
        imagenes = set()
        folds = []
        documentos = []
        inicio = 0
        for numero, referencia in enumerate(entrada.folds, 1):
            try:
                fold = _leerFold(contexto, referencia, parametros.diagnostico, entrada, numero, inicio)
                inicio += len(fold.ids)
                if pacientes.intersection(fold.pacientes):
                    raise ValueError("Hay pacientes compartidos entre folds")
                pacientes.update(fold.pacientes)
                if imagenes.intersection(fold.rutas):
                    raise ValueError("Hay imágenes compartidas entre folds")
                imagenes.update(fold.rutas)
                efectivo = {original: clase for original, clase in fold.mapping.items() if original != clase}
                if mapping is None:
                    mapping, mapping_efectivo = fold.mapping.copy(), efectivo
                elif mapping_efectivo != efectivo:
                    raise ValueError("Mapping de clases experimentales incompatible")
                else:
                    mapping.update(fold.mapping)
                documento = contexto.entradas[referencia.preprocesamiento]
                for anterior, documento_anterior in zip(folds, documentos, strict=True):
                    try:
                        validarOrigenesDisjuntos(
                            anterior.contrato.procedencia, fold.contrato.procedencia,
                            misma_ejecucion=mismaEjecucionPreprocesamiento(contexto.directorio, documento_anterior, documento),
                        )
                        validarCompatibilidadPreprocesamiento(anterior.contrato, fold.contrato, misma_entrada=True)
                    except ValueError as exc:
                        raise ValueError(f"respecto al fold {anterior.numero}: {exc}") from exc
                if entrada.id != primero:
                    _validarFoldEquivalente(preparados[primero][numero - 1], fold)
                folds.append(fold)
                documentos.append(documento)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Entrada {entrada.id}, fold {numero} ({referencia.npz}): {exc}") from exc
        preparados[entrada.id] = folds

    vocabulario = tuple(ordenarClasesDiagnosticas(
        parametros.diagnostico, np.concatenate([fold.clases for fold in preparados[primero]]).tolist(), mapping,
    ))
    if len(vocabulario) < 2:
        raise ValueError("El diagnóstico requiere al menos dos clases experimentales")
    indices = {clase: i for i, clase in enumerate(vocabulario)}
    for entrada, folds in preparados.items():
        recuentos = np.asarray([
            [(fold.clases == clase).sum() for clase in vocabulario] for fold in folds
        ])
        for fold, cuentas in zip(folds, recuentos, strict=True):
            if np.any(recuentos.sum(axis=0) == cuentas):
                raise ValueError(f"Entrada {entrada}, fold {fold.numero}: faltan clases en los folds de entrenamiento")
            fold.etiquetas = np.asarray([indices[clase] for clase in fold.clases], dtype=np.int64)
    return preparados, vocabulario, {parametros.diagnostico: mapping} if mapping else {}


def extraerFolds(
    entrada: EntradaBackboneCongelado, folds: list[FoldPreparado],
    dispositivo: torch.device, batch_size: int, num_workers: int,
) -> tuple[list[torch.Tensor], dict]:
    backbone, dimension, pesos = crearBackbone(
        entrada.backbone, dispositivo, identificador_pesos=folds[0].contrato.pesos,
    )
    backbone.requires_grad_(False).eval()
    embeddings, duraciones = [], []
    for fold in folds:
        inicio = perf_counter()
        try:
            imagenes = ImagenesPreparadas(fold.rutas, fold.contrato, huellas_png=fold.huellas_png)
            embeddings.append(extraerEmbeddings(backbone, dimension, imagenes, dispositivo, batch_size, num_workers))
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Entrada {entrada.id}, fold {fold.numero}: {exc}") from exc
        duraciones.append(perf_counter() - inicio)
    return embeddings, {
        "dimension_embedding": dimension, "pesos": pesos,
        "tiempo_extraccion_segundos": sum(duraciones), "tiempos_extraccion_folds": duraciones,
        "batch_size_embeddings": batch_size,
    }


def arraysFolds(folds: list[FoldPreparado]) -> dict[str, np.ndarray]:
    """Datos por imagen compartidos por los artefactos de embeddings y OOF."""
    return {
        "id_unidad": np.concatenate([fold.ids for fold in folds]),
        "id_paciente": np.concatenate([fold.pacientes for fold in folds]),
        "rutas_imagenes": np.concatenate([fold.nombres for fold in folds]),
        "rutas_imagenes_originales": np.concatenate([
            fold.imagenes_originales or ("",) * len(fold.ids) for fold in folds
        ]),
        "fold_validacion": np.concatenate([np.full(len(fold.ids), fold.numero) for fold in folds]),
        "etiquetas_originales": np.concatenate([fold.originales for fold in folds]),
        "etiquetas_reales": np.concatenate([fold.clases for fold in folds]),
        "indices_etiquetas_reales": np.concatenate([fold.etiquetas for fold in folds]),
    }

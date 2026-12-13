"""Carga los tres modelos fijados y ejecuta una pasada de inferencia final."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from torch.utils.data import DataLoader, Dataset

from models.mod_entrenamiento_brisc import ConfiguracionGanadoraBRISC, ContratoBRISC, Huella
from src.utils.baselines_brisc import LADO_KNN, VECINOS_KNN, vectoresKNN
from src.utils.datos_entrenamiento_brisc import leerArtefacto, verificarOrigen
from src.utils.importacion_artefactos import sha256Recurso
from src.utils.predicciones_brisc import INDICES, PrediccionesTest
from src.utils.preprocesamiento_brisc import abrirOriginal, prepararImagen
from src.utils.utils_brisc import DIAGNOSTICOS, rutaImagen
from src.utils.utils_entrenamiento import (
    FORMATO_CHECKPOINT_BRISC, leerCheckpoint, normalizarRGB, restaurarCheckpoint, seleccionarDispositivo,
)


class ConfiguracionFinalBRISC(ContratoBRISC):
    version_checkpoint: int
    seleccion: ConfiguracionGanadoraBRISC
    sha256_checkpoint: Huella
    dimension_embedding: int
    semilla: int
    procedencia: dict[str, Huella]


def leerModeloFinal(entradas, origen):
    """Comprueba el checkpoint y el JSON de reconstrucción antes de cargar pesos."""
    cuerpo, sha_config = leerArtefacto(entradas["configuracion_modelo_final"], "json", origen)
    config = ConfiguracionFinalBRISC.model_validate_json(cuerpo)
    esperada = config.seleccion.preprocesamiento.procedencia.model_dump()
    artefacto = entradas["modelo_final"]
    huella = verificarOrigen(artefacto, "pt", config.procedencia)
    verificarOrigen(entradas["configuracion_modelo_final"], "json", config.procedencia)
    if (any(config.procedencia.get(k) != v for k, v in esperada.items())
            or config.sha256_checkpoint != huella or sha256Recurso(artefacto.ruta) != huella):
        raise ValueError("Procedencia o huella del modelo final incompatible")
    checkpoint = leerCheckpoint(artefacto.ruta)
    metadata = checkpoint["metadata"]
    if (config.version_checkpoint != FORMATO_CHECKPOINT_BRISC
            or checkpoint["version_formato"] != config.version_checkpoint
            or "fold_validacion" not in metadata or metadata["fold_validacion"] is not None
            or metadata.get("seleccion") != config.seleccion.model_dump(mode="json")
            or metadata.get("semilla") != config.semilla
            or metadata.get("dimension_embedding") != config.dimension_embedding):
        raise ValueError("Se requiere el checkpoint BRISC reajustado y su configuración exacta")
    return config, checkpoint, sha_config


class ImagenesTest(Dataset):
    """Prepara JPEG verificados en memoria con la misma geometría y normalización de train."""

    def __init__(self, rutas, filas, contrato):
        self.rutas, self.filas = rutas, filas
        self.tamano = (contrato.resolucion_salida.ancho, contrato.resolucion_salida.alto)
        self.interpolacion = contrato.interpolacion
        n = contrato.normalizacion_tensor
        self.media = torch.tensor(n.media, dtype=torch.float32)[:, None, None]
        self.desviacion = torch.tensor(n.desviacion, dtype=torch.float32)[:, None, None]

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        f = self.filas[i]
        imagen = abrirOriginal(self.rutas[i], f["sha256"], (f["width"], f["height"]))
        preparada, _ = prepararImagen(imagen, self.tamano, "RGB", self.interpolacion)
        return normalizarRGB(np.array(preparada), self.media, self.desviacion)


def inferirNeuronal(backbone, cabeza, imagenes, dispositivo, batch_size, workers):
    if any(p.requires_grad for p in backbone.parameters()):
        raise ValueError("El backbone debe estar congelado")
    backbone.eval()
    cabeza.eval()
    lotes = DataLoader(imagenes, batch_size=batch_size, num_workers=workers)
    logits = []
    with torch.inference_mode():
        for lote in lotes:
            salida = cabeza(backbone(lote.to(dispositivo)))
            logits.append(salida.cpu())
    puntuaciones = torch.cat(logits)
    # La CV toma argmax tras softmax en CPU, incluso si el ajuste se ejecuta en CUDA.
    probabilidades = puntuaciones.softmax(dim=1).numpy()
    return probabilidades.argmax(axis=1), probabilidades, puntuaciones.numpy()


def _validarBaseline(doc, origen):
    if (doc.get("version") != 1 or tuple(doc.get("vocabulario", ())) != DIAGNOSTICOS
            or doc.get("atributo_objetivo") != "tumor_label" or doc.get("procedencia") != origen):
        raise ValueError("La baseline debe proceder del mismo train y usar el vocabulario canónico")


def cargarMayoritaria(artefacto, datos, origen):
    contenido, huella = leerArtefacto(artefacto, "json", origen)
    doc = json.loads(contenido)
    _validarBaseline(doc, origen)
    clase = doc.get("clase_predicha")
    mayoria = max(DIAGNOSTICOS, key=datos.soporte_train.__getitem__)
    if (doc.get("tipo_modelo") != "mayoritaria_brisc" or clase != mayoria
            or doc.get("soporte_por_clase") != datos.soporte_train):
        raise ValueError("La clase mayoritaria o su soporte no corresponden a train")
    return clase, huella


def prediccionMayoritaria(clase, huella, n, meta):
    y = np.full(n, INDICES[clase], dtype=int)
    return PrediccionesTest(y, np.eye(len(DIAGNOSTICOS))[y],
                            {**meta, "sha256_modelo": huella, "clase_predicha": clase, "configuracion": "most_frequent"})


def cargarKNN(artefacto, datos, origen):
    huella = verificarOrigen(artefacto, "joblib", origen)
    if sha256Recurso(artefacto.ruta) != huella:
        raise ValueError("La huella del KNN no coincide con la publicada")
    # Joblib se reserva a los artefactos locales de confianza fijados antes de test.
    doc = joblib.load(artefacto.ruta)
    _validarBaseline(doc, origen)
    pipeline = doc.get("pipeline")
    if not isinstance(pipeline, Pipeline) or [n for n, _ in pipeline.steps] != ["pixeles", "knn"]:
        raise ValueError("Se esperaba el pipeline de píxeles BRISC ajustado")
    transformador, knn = (paso for _, paso in pipeline.steps)
    if (not isinstance(transformador, FunctionTransformer) or transformador.func is not vectoresKNN
            or transformador.kw_args or transformador.validate
            or not isinstance(knn, KNeighborsClassifier)
            or (knn.n_neighbors, knn.metric, knn.weights, knn.algorithm) != (VECINOS_KNN, "euclidean", "uniform", "brute")
            or getattr(knn, "_fit_X", np.empty(0)).shape != (sum(datos.soporte_train.values()), LADO_KNN**2)):
        raise ValueError("El KNN no reproduce la configuración y cobertura de train")
    clases = pipeline.classes_
    if clases.dtype.kind not in "iu" or set(clases) != set(range(len(DIAGNOSTICOS))):
        raise ValueError("Vocabulario del KNN incompatible")
    soportes = np.bincount(knn._y, minlength=len(clases))
    if any(n != datos.soporte_train[DIAGNOSTICOS[c]] for c, n in zip(clases, soportes, strict=True)):
        raise ValueError("El soporte del KNN no corresponde al manifest de train")
    return pipeline, huella


def prediccionKNN(pipeline, huella, rutas, meta, batch_size):
    clases = pipeline.classes_
    knn = pipeline.named_steps["knn"]
    # KNN uniforme rompe empates por el orden de classes_. Se usa una sola búsqueda por imagen.
    proba = np.concatenate([pipeline.predict_proba(rutas[i:i + batch_size]) for i in range(0, len(rutas), batch_size)])
    pred = clases[proba.argmax(axis=1)]
    columnas = np.argsort(clases)
    return PrediccionesTest(pred, proba[:, columnas], {**meta, "sha256_modelo": huella,
                            "orden_clases_knn": clases.tolist(), "configuracion": {
                                "vecinos": VECINOS_KNN, "metrica": knn.metric,
                                "ponderacion": knn.weights, "algoritmo": knn.algorithm,
                                "preprocesamiento": f"EXIF, gris, bilineal proporcional, padding de media individual, {LADO_KNN}² y /255",
                            }})


def inferirTest(contexto, datos, parametros):
    config, checkpoint, sha_config = leerModeloFinal(contexto.entradas, datos.origen)
    origen = config.seleccion.preprocesamiento.procedencia.model_dump()
    clase, sha_mayor = cargarMayoritaria(contexto.entradas["mayoritaria"], datos, origen)
    knn, sha_knn = cargarKNN(contexto.entradas["knn"], datos, origen)
    rutas = [rutaImagen(Path(contexto.ruta_dataset), r) for r in datos.rutas]
    if falta := next((r for r in rutas if not r.is_file()), None):
        raise FileNotFoundError(f"Falta una imagen del test oficial: {falta}")
    dispositivo = seleccionarDispositivo(parametros.dispositivo_calculo)
    backbone, cabeza, _ = restaurarCheckpoint(checkpoint, dispositivo)
    imagenes = ImagenesTest(rutas, datos.filas, config.seleccion.preprocesamiento)
    pred, proba, logits = inferirNeuronal(backbone, cabeza, imagenes, dispositivo,
                                         parametros.batch_size, parametros.num_workers)
    del backbone, cabeza
    meta = {**origen, "semilla_evaluacion": contexto.semilla_efectiva}
    return {
        "modelo_final": PrediccionesTest(pred, proba, {**meta, "sha256_modelo": config.sha256_checkpoint,
                                        "sha256_configuracion": sha_config, "semilla_ajuste": config.semilla,
                                        "configuracion": config.seleccion.model_dump(mode="json"),
                                        "dispositivo": str(dispositivo), "batch_size": parametros.batch_size}, logits),
        "mayoritaria": prediccionMayoritaria(clase, sha_mayor, len(rutas), meta),
        "knn": prediccionKNN(knn, sha_knn, rutas, meta, parametros.batch_size),
    }

"""Identidad, procedencia y contrato NPZ de las predicciones finales de BRISC."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.datos_entrenamiento_brisc import verificarOrigen
from src.utils.importacion_artefactos import sha256Recurso
from src.utils.utils_brisc import DIAGNOSTICOS, PATRON_HASH, cargarManifest, geometria
from src.utils.utils_dataset import guardarNPZ
from src.utils.utils_predicciones import validarProbabilidades

MODELOS = ("modelo_final", "mayoritaria", "knn")
INDICES = {clase: i for i, clase in enumerate(DIAGNOSTICOS)}


@dataclass(frozen=True)
class DatosTest:
    filas: list[dict]
    rutas: tuple[str, ...]
    reales: np.ndarray
    origen: dict[str, str]
    soporte_train: dict[str, int]


def cargarTest(contexto) -> DatosTest:
    if not contexto.ruta_manifest or not contexto.hash_manifest or not contexto.hash_dataset:
        raise ValueError("La evaluación requiere el manifest y las huellas del pipeline")
    manifest = cargarManifest(contexto.ruta_manifest, contexto.hash_manifest)
    filas, train = [], dict.fromkeys(DIAGNOSTICOS, 0)
    if manifest.problemas:
        raise ValueError(f"Manifest incompatible: {manifest.problemas[0]}")
    for fila, estados in zip(manifest.filas, manifest.estados, strict=True):
        if any(estado != "valido" for estado in estados.values()):
            raise ValueError(f"Metadatos incompatibles con la evaluación: {fila['relative_path']}")
        if fila["split"] == "test":
            filas.append({**fila, **geometria(fila)})
        else:
            train[fila["tumor_label"]] += 1
    filas.sort(key=lambda f: f["relative_path"])
    rutas = tuple(f["relative_path"] for f in filas)
    y = np.array([INDICES[f["tumor_label"]] for f in filas], dtype=int)
    if set(y) != set(range(len(DIAGNOSTICOS))) or not all(train.values()):
        raise ValueError("El manifest debe cubrir las cuatro clases en train y test")
    return DatosTest(filas, rutas, y, {"sha256_manifest": manifest.sha256, "sha256_dataset": contexto.hash_dataset}, train)


@dataclass(frozen=True)
class PrediccionesTest:
    predichas: np.ndarray
    probabilidades: np.ndarray
    metadata: dict
    logits: np.ndarray | None = None


def _validarPrediccion(modelo, n, prediccion):
    pred, proba, logits = prediccion.predichas, prediccion.probabilidades, prediccion.logits
    validarProbabilidades(proba)
    if (proba.shape != (n, len(DIAGNOSTICOS)) or pred.shape != (n,) or pred.dtype.kind not in "iu"
            or (pred < 0).any() or (pred >= len(DIAGNOSTICOS)).any()):
        raise ValueError("Dimensiones o etiquetas incompatibles con el vocabulario de test")
    meta = prediccion.metadata
    if modelo == "modelo_final":
        if logits is None or logits.shape != proba.shape or logits.dtype.kind != "f" or not np.isfinite(logits).all():
            raise ValueError("El modelo final requiere logits finitos para todas las clases")
        exp = np.exp(logits.astype(np.float64) - logits.max(axis=1, keepdims=True))
        if not np.allclose(proba, exp / exp.sum(axis=1, keepdims=True), atol=1e-6, rtol=0):
            raise ValueError("Las probabilidades no coinciden con softmax")
        esperadas = proba.argmax(axis=1)
    elif modelo == "knn":
        clases = np.asarray(meta.get("orden_clases_knn"))
        if clases.shape != (len(DIAGNOSTICOS),) or clases.dtype.kind not in "iu" or set(clases) != set(INDICES.values()):
            raise ValueError("Orden de clases del KNN incompatible")
        esperadas = clases[proba[:, clases].argmax(axis=1)]
    else:
        clase = meta.get("clase_predicha")
        if clase not in INDICES or not np.all(proba[:, INDICES[clase]] == 1):
            raise ValueError("La mayoritaria requiere probabilidades one-hot de su clase fija")
        esperadas = np.full(n, INDICES[clase])
    if not np.array_equal(pred, esperadas):
        raise ValueError("Las predicciones contradicen la regla de decisión registrada")


def guardarPrediccionesTest(ruta: Path, modelo: str, datos: DatosTest, prediccion: PrediccionesTest):
    _validarPrediccion(modelo, len(datos.rutas), prediccion)
    vocabulario = np.asarray(DIAGNOSTICOS)
    arrays = {
        "relative_path": np.asarray(datos.rutas), "y_true": vocabulario[datos.reales],
        "y_pred": vocabulario[prediccion.predichas], "vocabulario": vocabulario,
        "probabilidades": prediccion.probabilidades,
        "metadata": np.asarray(json.dumps({
            **prediccion.metadata, **datos.origen, "version": 1, "modelo": modelo, "split": "test",
        }, allow_nan=False)),
    }
    if prediccion.logits is not None:
        arrays["logits"] = prediccion.logits
    guardarNPZ(arrays, ruta)


def cargarPrediccionesTest(artefacto, datos: DatosTest):
    origen = {**datos.origen, "split": "test"}
    huella = verificarOrigen(artefacto, "directorio", origen)
    esperados = {f"{m}.npz" for m in MODELOS}
    if sha256Recurso(artefacto.ruta) != huella or {p.name for p in artefacto.ruta.iterdir()} != esperados:
        raise ValueError("El directorio no contiene las tres predicciones finales verificadas")
    predicciones = {}
    for modelo in MODELOS:
        with np.load(artefacto.ruta / f"{modelo}.npz", allow_pickle=False) as z:
            campos = {"relative_path", "y_true", "y_pred", "vocabulario", "probabilidades", "metadata"}
            if modelo == "modelo_final":
                campos.add("logits")
            n = len(datos.rutas)
            forma = (n, len(DIAGNOSTICOS))
            if (set(z.files) != campos or any(z[k].shape != (n,) for k in ("relative_path", "y_true", "y_pred"))
                    or z["probabilidades"].shape != forma or ("logits" in z and z["logits"].shape != forma)):
                raise ValueError(f"Esquema de las predicciones de test incompatible en {modelo}")
            rutas = tuple(z["relative_path"].tolist())
            if len(set(rutas)) != len(rutas) or set(rutas) != set(datos.rutas):
                raise ValueError(f"Cobertura incompatible o rutas duplicadas en {modelo}")
            indice = {r: i for i, r in enumerate(rutas)}
            orden = [indice[r] for r in datos.rutas]
            vocab = tuple(z["vocabulario"].tolist())
            if vocab != DIAGNOSTICOS or not np.array_equal(z["y_true"][orden], np.asarray(vocab)[datos.reales]):
                raise ValueError(f"Vocabulario o etiquetas de test inconsistentes en {modelo}")
            etiquetas = z["y_pred"]
            if etiquetas.shape != (len(rutas),) or not np.isin(etiquetas, vocab).all():
                raise ValueError(f"Etiquetas predichas inválidas en {modelo}")
            metadata = json.loads(z["metadata"].item())
            esperada = {**origen, "modelo": modelo, "version": 1,
                        "sha256_asignaciones": artefacto.metadata.get("sha256_asignaciones")}
            if (any(metadata.get(k) != v for k, v in esperada.items())
                    or not PATRON_HASH.fullmatch(str(metadata.get("sha256_modelo")))
                    or not PATRON_HASH.fullmatch(str(metadata.get("sha256_asignaciones")))):
                raise ValueError(f"Procedencia de las predicciones incompatible en {modelo}")
            prediccion = PrediccionesTest(np.array([INDICES[e] for e in etiquetas[orden]]),
                                         z["probabilidades"][orden], metadata,
                                         z["logits"][orden] if "logits" in z else None)
        _validarPrediccion(modelo, len(rutas), prediccion)
        predicciones[modelo] = prediccion
    return predicciones, huella

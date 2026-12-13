"""Verificaciones analíticas y de contratos para la evaluación final."""

from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from src.utils.baselines_brisc import crearBaseline, pipelineKNN, vectorKNN
from src.utils.datos_entrenamiento_brisc import publicar
from src.utils.inferencia_brisc import ImagenesTest, cargarKNN, inferirNeuronal, prediccionKNN
from src.utils.metricas_brisc import BMC, evaluarBRISC
from src.utils.predicciones_brisc import (
    MODELOS, DatosTest, PrediccionesTest, cargarPrediccionesTest, guardarPrediccionesTest,
)
from src.utils.preprocesamiento_brisc import abrirOriginal, prepararImagen
from src.utils.reproducibilidad import sha256Archivo
from src.utils.resultados_evaluacion_brisc import (
    analizarSubgrupos, avisoSoporte, erroresTest, seleccionarErrores, sensibilidadTest, tablaClases, tablaDeteccion,
)
from src.utils.utils_brisc import DIAGNOSTICOS, PLANOS, geometria
from src.utils.utils_dataset import guardarNPZ
from src.utils.utils_entrenamiento import ImagenesPreparadas, obtenerPerfilBackbone

ORIGEN = {"sha256_manifest": "a" * 64, "sha256_dataset": "b" * 64}
PROCEDENCIA = {**ORIGEN, "sha256_asignaciones": "c" * 64}


def test_metricas_completas_contraste_roc_ap_y_costes():
    y = np.array([0, 0, 1, 2, 2, 3])
    pred = np.array([2, 0, 3, 0, 2, 3])
    proba = 0.6 * np.eye(4)[pred] + 0.4 * np.eye(4)[y]
    m = evaluarBRISC(y, pred, proba, evaluacion_final=True)
    assert m["aciertos"] == m["errores"] == 3
    assert m[BMC] == 1
    assert sum(map(sum, m["contribuciones_coste"])) == m[BMC]
    assert m["balanced_accuracy"] == m["recall_macro"]
    assert m["matriz_binaria"]["absoluta"] == [[1, 1], [1, 3]]
    assert m["sensibilidad_tumoral"] == m["precision_binaria"] == m["f1_binario"] == 0.75
    assert m["balanced_accuracy_binaria"] == 0.625
    assert m["auroc_binario"] == pytest.approx(roc_auc_score(y != 2, 1 - proba[:, 2]))
    assert m["average_precision_binaria"] == pytest.approx(average_precision_score(y != 2, 1 - proba[:, 2]))
    for i, d in enumerate(DIAGNOSTICOS):
        assert m["por_clase"]["auroc"][d] == pytest.approx(roc_auc_score(y == i, proba[:, i]))
        assert m["por_clase"]["average_precision"][d] == pytest.approx(average_precision_score(y == i, proba[:, i]))
        assert m["curvas_pr"][d]["referencia"] == pytest.approx(np.mean(y == i))
    sensibilidad = sensibilidadTest({"knn": m})
    assert [r["penalizacion"] for r in sensibilidad] == [1, 2, 5, 10]
    assert [r[BMC] for r in sensibilidad] == [0.5, 0.625, 1.0, 1.625]
    por_clase = tablaClases(m, {})[0]
    assert (por_clase["tp"], por_clase["fp"], por_clase["fn"], por_clase["tn"]) == (1, 1, 1, 3)
    assert por_clase["coste_medio_numerador"] == 5
    assert por_clase["recall_denominador"] == 2


@pytest.mark.parametrize("etiquetas,clase", [([], 2), ([2, 2], 2), ([1], 0), ([0, 1, 3], 3)])
def test_subgrupos_sin_negativos_sin_positivos_o_vacios(etiquetas, clase):
    y = np.array(etiquetas, dtype=int)
    pred = np.full_like(y, clase)
    m = evaluarBRISC(y, pred, np.eye(4)[pred], permitir_incompleto=True)
    assert m[BMC] is None and m["balanced_accuracy"] is None
    assert m["n"] == len(y) and m["contribuciones_coste"] is None
    assert m["curva_roc_binaria"] is None and m["curva_pr_binaria"] is None
    assert m["average_precision_binaria"] is None
    for i, d in enumerate(DIAGNOSTICOS):
        if i not in y:
            assert m["matriz_confusion"]["normalizada"][i] == [None] * 4
            assert m["por_clase"]["recall"][d] is None
        if i != clase:
            assert m["por_clase"]["precision"][d] is None
    fila = next(r for r in tablaDeteccion(m, {}) if r["metrica"] == "sensibilidad_tumoral")
    assert fila["denominador"] == int(np.count_nonzero(y != 2))
    assert fila["aviso"] == avisoSoporte(fila["denominador"])


def test_constante_y_perfecto_en_cuatro_clases():
    y = np.arange(4)
    perfecto = evaluarBRISC(y, y, np.eye(4), evaluacion_final=True)
    constante = evaluarBRISC(y, np.full(4, 3), np.eye(4)[[3] * 4], evaluacion_final=True)
    assert perfecto[BMC] == 0 and perfecto["average_precision_macro"] == 1
    assert constante[BMC] == 0.75 and constante["precision_macro"] is None
    assert constante["auroc_macro"] == 0.5
    assert constante["average_precision_macro"] == 0.25
    assert constante["sensibilidad_tumoral"] == 1 and constante["especificidad_binaria"] == 0
    with pytest.raises(ValueError, match="Probabilidades inválidas"):
        evaluarBRISC(y, y, np.eye(4) * .5, evaluacion_final=True)


def _datos():
    rutas = tuple(f"test/{d}/{i}.jpg" for i, d in enumerate(DIAGNOSTICOS))
    filas = []
    for i, (d, r) in enumerate(zip(DIAGNOSTICOS, rutas, strict=True)):
        plano = ("ax", "co", "sa", "sa")[i]
        f = {"relative_path": r, "tumor_label": d, "plane_code": plano, "plane_label": PLANOS[plano],
             "width": (512, 512, 50, 20)[i], "height": (512, 480, 50, 40)[i], "file_size_bytes": 120}
        filas.append({**f, **geometria(f)})
    return DatosTest(filas, rutas, np.arange(4), ORIGEN, dict.fromkeys(DIAGNOSTICOS, 4))


def _predicciones():
    logits = 2. * np.eye(4)[[2, 3, 1, 3]]
    exp = np.exp(logits)
    meta = {**PROCEDENCIA, "sha256_modelo": "d" * 64}
    return {
        "modelo_final": PrediccionesTest(logits.argmax(axis=1), exp / exp.sum(axis=1, keepdims=True), meta, logits),
        "mayoritaria": PrediccionesTest(np.full(4, 3), np.eye(4)[[3] * 4], {**meta, "clase_predicha": "pituitary"}),
        "knn": PrediccionesTest(np.arange(4), np.eye(4), {**meta, "orden_clases_knn": [0, 1, 2, 3]}),
    }


def test_errores_y_subgrupos_con_metadatos_originales():
    datos, predicciones = _datos(), _predicciones()
    metricas = {m: evaluarBRISC(datos.reales, p.predichas, p.probabilidades, evaluacion_final=True)
                for m, p in predicciones.items()}
    tabla, errores, transiciones = erroresTest(datos, predicciones, metricas)
    titular = errores["modelo_final"]
    assert [titular[t]["n"] for t in ("tumor_no_detectado", "falsa_alarma", "confusion_tumoral")] == [1, 1, 1]
    assert sum(t["contribucion_bmc"] for t in titular.values()) == metricas["modelo_final"][BMC]
    assert seleccionarErrores(tabla, "knn", "falsa_alarma") == []
    candidatos = seleccionarErrores(tabla.sample(frac=1, random_state=42), "mayoritaria", "confusion_tumoral")
    assert [f["relative_path"] for f in candidatos] == sorted(f["relative_path"] for f in candidatos)
    assert transiciones[0]["n"] == 1 and transiciones[1]["n"] == 0
    res = analizarSubgrupos(datos, predicciones)
    assert res["resoluciones"]["512 × 512"]["knn"]["n"] == 1
    assert res["geometria"]["horizontal"]["modelo_final"]["soporte"]["meningioma"] == 1
    assert res["diagnostico_plano"]["glioma / co"]["knn"]["n"] == 0
    assert res["geometria"]["horizontal"]["knn"]["accuracy"] == 1
    assert res["geometria"]["horizontal"]["knn"][BMC] is None
    assert [avisoSoporte(n) for n in (0, 9, 10, 29, 30)] == [
        "sin soporte", "soporte muy reducido", "soporte reducido", "soporte reducido", None,
    ]


def test_contrato_npz_reordena_y_rechaza_cobertura_y_procedencia(tmp_path):
    datos, predicciones = _datos(), _predicciones()
    orden = [2, 0, 3, 1]
    alterados = DatosTest(datos.filas, tuple(datos.rutas[i] for i in orden), datos.reales[orden], ORIGEN, datos.soporte_train)
    for m in MODELOS:
        p = predicciones[m]
        guardarPrediccionesTest(tmp_path / f"{m}.npz", m, alterados, PrediccionesTest(
            p.predichas[orden], p.probabilidades[orden], p.metadata, p.logits[orden] if p.logits is not None else None,
        ))
    origen = {**PROCEDENCIA, "split": "test"}
    artefacto = publicar("directorio", tmp_path, origen)
    restauradas, huella = cargarPrediccionesTest(artefacto, datos)
    assert huella == artefacto.metadata["sha256"]
    np.testing.assert_array_equal(restauradas["modelo_final"].predichas, predicciones["modelo_final"].predichas)
    ruta = tmp_path / "knn.npz"
    with np.load(ruta, allow_pickle=False) as z:
        arrays = dict(z)
    for clave, nuevo, mensaje in (
        ("relative_path", np.repeat(arrays["relative_path"][:1], 4), "rutas duplicadas"),
        ("y_true", np.roll(arrays["y_true"], 1), "etiquetas de test"),
        ("probabilidades", arrays["probabilidades"] * 2, "Probabilidades inválidas"),
    ):
        guardarNPZ(arrays | {clave: nuevo}, ruta)
        with pytest.raises(ValueError, match=mensaje):
            cargarPrediccionesTest(publicar("directorio", tmp_path, origen), datos)
    guardarNPZ(arrays, ruta)
    with pytest.raises(ValueError, match="Procedencia"):
        cargarPrediccionesTest(publicar("directorio", tmp_path, origen | {"sha256_manifest": "e" * 64}), datos)


def test_knn_pipeline_serializado_reproduce_empates(tmp_path):
    vectores = []
    etiquetas = np.array([0, 0, 1, 1, 2, 3, 3, 3])
    for intensidad in (50, 50, 50, 50, 50, 220, 220, 220):
        vectores.append(vectorKNN(Image.new("L", (8, 8), intensidad)))
    original = pipelineKNN(crearBaseline("knn").fit(np.stack(vectores), etiquetas))
    ruta = tmp_path / "modelo.joblib"
    joblib.dump({"version": 1, "pipeline": original, "atributo_objetivo": "tumor_label",
                 "vocabulario": DIAGNOSTICOS, "procedencia": PROCEDENCIA}, ruta)
    datos = SimpleNamespace(soporte_train=dict(zip(DIAGNOSTICOS, (2, 2, 1, 3), strict=True)))
    knn, sha = cargarKNN(publicar("joblib", ruta, PROCEDENCIA), datos, PROCEDENCIA)
    imagen = tmp_path / "sintetica.png"
    Image.new("L", (8, 8), 50).save(imagen)
    pred = prediccionKNN(knn, sha, [imagen], {}, 2)
    assert pred.probabilidades.tolist() == [[0.4, 0.4, 0.2, 0]]
    assert pred.predichas.tolist() == original.predict([imagen]).tolist() == [0]


def test_tensor_de_test_igual_al_png_de_train(tmp_path):
    perfil = obtenerPerfilBackbone("convnext_base")
    original, png = tmp_path / "original.jpg", tmp_path / "preparada.png"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(np.random.default_rng(42).integers(0, 256, (16, 40, 3), dtype=np.uint8)).save(original, exif=exif)
    huella = sha256Archivo(original)
    preparado, g = prepararImagen(abrirOriginal(original, huella), (224, 224), "RGB", perfil.interpolacion)
    assert g["dimensiones_con_exif"] == (16, 40)
    preparado.save(png)
    contrato = SimpleNamespace(resolucion_salida=SimpleNamespace(ancho=224, alto=224), formato_imagen="png",
                               interpolacion=perfil.interpolacion, normalizacion_tensor=perfil)
    ds = ImagenesTest([original], [{"sha256": huella, "width": 40, "height": 16}], contrato)
    assert torch.equal(ds[0], ImagenesPreparadas([Path(png)], contrato)[0])
    original.write_bytes(original.read_bytes() + b"x")
    with pytest.raises(ValueError, match="cambiado"):
        ds[0]


def test_decision_neuronal_conserva_empates_despues_de_softmax():
    logits = torch.tensor([[0.0, 1.e-9, 0.0, -0.01]])
    y, proba, puntuaciones = inferirNeuronal(torch.nn.Identity(), torch.nn.Identity(),
                                             logits, torch.device("cpu"), 1, 0)
    assert puntuaciones.argmax(axis=1).tolist() == [1]
    assert proba[0, 0] == proba[0, 1]
    assert y.tolist() == [0]

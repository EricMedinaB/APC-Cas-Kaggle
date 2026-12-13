"""Pruebas analíticas de coste, detección y selección sobre datos ficticios."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.utils.metricas_brisc import (
    BMC, COSTE_PRINCIPAL, calcularBMC, evaluarBRISC, matrizConfusionBRISC, matrizCostes,
)
from src.utils.resultados_cv_brisc import guardarOOF, rankingBRISC, resumirCV, sensibilidadCostes
from src.utils.utils_brisc import DIAGNOSTICOS


def _evaluar(matriz):
    reales, predichas = [], []
    for (i, j), n in np.ndenumerate(matriz):
        reales.extend([i] * n)
        predichas.extend([j] * n)
    return evaluarBRISC(np.array(reales), np.array(predichas), np.eye(4)[predichas])


@pytest.mark.parametrize(("predicha", "coste"), [(0, 0.75), (2, 3.75)])
def test_clasificador_constante_desbalanceado(predicha, coste):
    reales = np.repeat(np.arange(4), [3, 5, 80, 12])
    assert calcularBMC(matrizConfusionBRISC(reales, np.full_like(reales, predicha)))["valor"] == coste
    assert calcularBMC(matrizConfusionBRISC(reales, reales))["valor"] == 0


def test_ejemplo_ilustrativo_y_sensibilidad():
    a, b = np.diag([100] * 4), np.diag([100] * 4)
    a[0] = [84, 8, 8, 0]
    b[0] = [76, 24, 0, 0]
    detalles = {}
    for clave, matriz in (("a", a), ("b", b)):
        m = _evaluar(matriz)
        folds = [{"estado": "completo", "metricas": m, "segundos": 1}] * 2
        identidad = {"id_configuracion": clave, "backbone": "b", "clasificador": "linear"}
        detalles[clave] = {"folds": folds, "resumen": resumirCV(identidad, folds, m, 2)}
    ranking = rankingBRISC([d["resumen"] for d in detalles.values()])
    assert [r["bmc_media"] for r in ranking] == pytest.approx([0.06, 0.12])
    assert ranking[0]["id_configuracion"] == "b"
    variantes = sensibilidadCostes(ranking, detalles)
    assert {r["penalizacion"] for r in variantes} == {1, 2, 5, 10}
    assert [r["id_configuracion"] for r in variantes if r["posicion"] == 1] == ["a", "a", "b", "b"]
    assert {r["penalizacion"] for r in variantes if r["escenario_principal"]} == {COSTE_PRINCIPAL}
    for penalizacion in (1, 2, 5, 10):
        diferencia = np.argwhere(matrizCostes(penalizacion) != matrizCostes(1))
        assert diferencia.tolist() == ([] if penalizacion == 1 else [[0, 2], [1, 2], [3, 2]])
    from src.utils.graficos_entrenamiento_brisc import ganadoresPorEscenario

    ganadores = ganadoresPorEscenario(variantes)
    assert [ganadores[coste, "b"]["id_configuracion"] for coste in (1, 2, 5, 10)] == ["a", "a", "b", "b"]
    assert ganadores[5, "global"]["id_configuracion"] == ranking[0]["id_configuracion"] == "b"


def test_metricas_tumorales_y_normalizacion_por_clase():
    matriz = np.array([[8, 1, 1, 0], [1, 1, 0, 0], [2, 0, 6, 0], [0, 0, 2, 2]])
    m = _evaluar(matriz)
    assert m[BMC] == pytest.approx((0.6 + 0.5 + 0.25 + 2.5) / 4)
    assert sum(map(sum, m["contribuciones_coste"])) == pytest.approx(m[BMC])
    assert calcularBMC(matriz, matrizCostes(1))["valor"] == pytest.approx(1 - m["balanced_accuracy"])
    assert m["matriz_binaria"]["absoluta"] == [[6, 2], [3, 13]]
    assert m["por_clase"]["recall"]["glioma"] == 0.8
    assert m["por_tipo_tumoral"]["glioma"]["sensibilidad_deteccion"] == 0.9
    assert m["sensibilidad_tumoral"] == 13 / 16 and m["especificidad_binaria"] == 6 / 8
    assert m["sensibilidad_tumoral_macro"] == pytest.approx((0.9 + 1 + 0.5) / 3)
    assert m["proporcion_no_detectados"] == 1 - m["sensibilidad_tumoral"]
    assert m["falsas_alarmas_tumorales"] == 2


def test_coste_y_etiquetas_invalidas():
    for costes in (np.zeros((3, 3)), np.eye(4), np.full((4, 4), np.nan), -matrizCostes()):
        with pytest.raises(ValueError, match="Matriz de costes"):
            calcularBMC(np.eye(4, dtype=int), costes)
    with pytest.raises(ValueError, match="vocabulario"):
        calcularBMC(np.eye(4, dtype=int), vocabulario=DIAGNOSTICOS[::-1])
    with pytest.raises(ValueError, match="faltan clases"):
        calcularBMC(np.diag([1, 0, 1, 1]))
    for reales, predichas in (([0], [4]), (["otra"], [0]), ([4], [2])):
        with pytest.raises(ValueError, match="Etiquetas desconocidas"):
            matrizConfusionBRISC(reales, predichas)


def test_seleccion_fold_vs_oof_y_desempates():
    identidad = {"id_configuracion": "c", "backbone": "b", "clasificador": "mlp"}
    m1 = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    m2 = np.diag([9, 1, 1, 1])
    folds = [{"estado": "completo", "metricas": _evaluar(m), "segundos": 0} for m in (m1, m2)]
    resumido = resumirCV(identidad, folds, _evaluar(m1 + m2), 2)
    assert (resumido["bmc_media"], resumido["bmc_oof"]) == pytest.approx((0.625, 0.125))
    incompleto = resumirCV(identidad, folds[:1], None, 2)
    alternativas = [resumido, incompleto, resumido | {"id_configuracion": "b", "f1_macro_media": 1.0},
                    resumido | {"id_configuracion": "a", "f1_macro_media": 1.0},
                    resumido | {"id_configuracion": "d", "bmc_media": 0.624999999, "f1_macro_media": 0.0}]
    assert [r["id_configuracion"] for r in rankingBRISC(alternativas)] == ["d", "a", "b", "c"]


def test_oof_requiere_indices_exactos_y_guarda_rutas(tmp_path):
    etiquetas = np.tile(np.arange(4), 2)
    folds = np.repeat([0, 1], 4)
    datos = SimpleNamespace(
        etiquetas=etiquetas, folds=folds, rutas=tuple(f"train/{i}.jpg" for i in range(8)), origen={},
        indices=lambda k: (np.flatnonzero(folds != k), np.flatnonzero(folds == k)),
    )
    bloques = {k: (datos.indices(k)[1], np.eye(4), None) for k in (0, 1)}
    with pytest.raises(ValueError, match="Cobertura OOF"):
        guardarOOF(datos, bloques | {0: (np.array([0, 1, 2, 2]), np.eye(4), None)},
                   {"id_configuracion": "p"}, tmp_path)
    guardarOOF(datos, bloques, {"id_configuracion": "p"}, tmp_path)
    with np.load(tmp_path / "p.npz", allow_pickle=False) as archivo:
        assert archivo["y_pred"].tolist() == list(DIAGNOSTICOS) * 2
        assert archivo["relative_path"].tolist() == list(datos.rutas)
        assert np.array_equal(archivo["fold"], folds)



def test_publicacion_y_figuras_cv_sobre_predicciones_ficticias(tmp_path, monkeypatch):
    import json
    from src.utils import graficos_entrenamiento_brisc as graficos
    from src.utils.graficos_brisc import guardarFigura
    from src.utils.resultados_cv_brisc import publicarCV

    etiquetas = np.tile(np.arange(4), 2)
    folds = np.repeat([0, 1], 4)
    datos = SimpleNamespace(
        etiquetas=etiquetas, folds=folds, rutas=tuple(f"train/{i}.jpg" for i in range(8)), origen={},
        indices=lambda k: (np.flatnonzero(folds != k), np.flatnonzero(folds == k)),
    )
    probabilidades = np.eye(4)[[2, 1, 0, 3]]
    identidad = {"id_configuracion": "c001", "backbone": "resnet50", "clasificador": "linear"}
    resultado = evaluarBRISC(np.arange(4), probabilidades.argmax(axis=1), probabilidades)
    bloques = {k: (datos.indices(k)[1], probabilidades, None) for k in (0, 1)}
    metricas = guardarOOF(datos, bloques, identidad, tmp_path / "predicciones_oof")
    por_fold = [
        {"fold": k, "estado": "completo", "metricas": resultado, "segundos": 1.0,
         "historial": [{"epoca": 1, "perdida_train": 0.8}], "bmc_train": 0.5}
        for k in (0, 1)
    ]
    resumen = resumirCV(identidad, por_fold, metricas, 2)
    detalles = {"c001": {"folds": por_fold, "resumen": resumen, "oof": metricas}}
    ranking = rankingBRISC([resumen])
    sensibilidad = sensibilidadCostes(ranking, detalles)
    artefactos = publicarCV(tmp_path, {}, detalles, ranking, sensibilidad)
    publicado = json.loads(artefactos["resultados_detallados"].ruta.read_text(encoding="utf-8"))
    assert publicado["configuraciones"]["c001"]["oof"]["tumores_no_detectados"] == 2
    figuras = {}

    def guardar(figura, contexto, nombre, formato):
        figuras[nombre] = figura
        guardarFigura(figura, contexto, nombre, formato)

    monkeypatch.setattr(graficos, "guardarFigura", guardar)
    graficos.graficarCV(ranking, detalles, sensibilidad, SimpleNamespace(directorio=tmp_path, mostrar_imagenes=False))
    assert {p.stem for p in (tmp_path / "graficos").glob("*.png")} == {
        "ranking_bmc", "metricas_cv_y_deteccion", "sensibilidad_costes", "confusiones_c001",
        "curvas_roc_oof", "ajuste_y_tiempos_cv", "linear_mlp_por_backbone", "ganadores_por_coste",
    }

    eje_cabezas = figuras["linear_mlp_por_backbone"].axes[0]
    ausente = next(t for t in eje_cabezas.texts if t.get_text() == "s/d")
    assert eje_cabezas.get_xlim()[0] < ausente.xy[0] < eje_cabezas.get_xlim()[1]
    for nombre in ("metricas_cv_y_deteccion", "sensibilidad_costes", "ajuste_y_tiempos_cv"):
        figura = figuras[nombre]
        assert len(figura.legends) == 1
        linea = figura.axes[0].lines[0]
        assert (linea.get_color(), linea.get_marker()) == (graficos.COLORES_CABEZA["linear"], graficos.MARCADORES["resnet50"])
    celdas = figuras["ganadores_por_coste"].axes[0].tables[0].get_celld()
    assert celdas[1, 2].get_text().get_text() == "c001 · Linear"


def test_representantes_por_backbone_y_cabeza_usan_orden_oficial():
    from src.utils.graficos_entrenamiento_brisc import representantesPorCabeza

    lineal = {"backbone": "resnet50", "clasificador": "linear", "estado": "completa"}
    filas = [dict(lineal, id_configuracion=clave, bmc_media=bmc, f1_macro_media=f1)
             for clave, bmc, f1 in (("x", 0.1, 0.6), ("z", 0.1, 0.8), ("a", 0.2, 1), ("b", 0.1, 0.8))]
    filas.append(dict(lineal, id_configuracion="m", bmc_media=0.3, f1_macro_media=0.95, clasificador="mlp"))
    seleccionadas = representantesPorCabeza(rankingBRISC(filas))
    assert {clave: fila["id_configuracion"] for clave, fila in seleccionadas.items()} == {
        ("resnet50", "linear"): "b", ("resnet50", "mlp"): "m",
    }

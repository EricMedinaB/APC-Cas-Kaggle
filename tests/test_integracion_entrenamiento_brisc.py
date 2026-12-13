"""Integración: ejecuta el framework y ajusta cabezas pequeñas con datos ficticios."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from main import main
from scripts.generar_manifest import generarManifest
from src.experimentos.entrenamiento_clasificadores import comparar_modelos_congelados, entrenar_modelo_final
from src.utils import ajuste_brisc, inferencia_brisc
from src.utils.graficos_evaluacion_brisc import MODELOS
from src.utils.utils_brisc import DIAGNOSTICOS
from src.utils.utils_entrenamiento import cargarCheckpoint

REPO = Path(__file__).resolve().parents[1]


def _config(ruta, contenido):
    ruta.write_text(json.dumps(contenido), encoding="utf-8")
    return str(ruta)


def _leer(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def test_pipelines_cv_y_ajuste_final_con_backbone_doble(sintetico, tmp_path, monkeypatch):
    def backbone_sintetico(nombre, dispositivo, *, identificador_pesos, referencia_pesos=None):
        pesos = {"identificador": identificador_pesos, "url": "https://example.invalid/sintetico",
                 "sha256": "a" * 64, "repositorio": "fixture", "revision": "fixture"}
        assert referencia_pesos is None or referencia_pesos == pesos
        modelo = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()).requires_grad_(False)
        return modelo.to(dispositivo).eval(), 3, pesos

    for modulo in (comparar_modelos_congelados, entrenar_modelo_final):
        monkeypatch.setattr(modulo, "crearBackbone", backbone_sintetico)

    monkeypatch.setattr(ajuste_brisc, "crearBackbone", backbone_sintetico)
    ajustes = []

    def registrar_ajuste(x, y, *args):
        ajustes.append((x.numpy().copy(), y.copy()))
        return ajuste_brisc.ajustarCabeza(x, y, *args)

    for modulo in (comparar_modelos_congelados, entrenar_modelo_final):
        monkeypatch.setattr(modulo, "ajustarCabeza", registrar_ajuste)

    manifiesto = tmp_path / "manifest"
    generarManifest(sintetico, manifiesto)
    comun = {
        "ruta_dataset": str(sintetico), "ruta_manifest": str(manifiesto / "manifest.csv"),
        "politica_resultados": "blando", "mostrar_imagenes": False, "global_seed": 42,
    }
    eda = tmp_path / "eda"
    particiones = {**comun, "id": 700, "experimentos": {"5": {"id": 5, "type": "generar_particiones", "n_folds": 2}}}
    assert main(["--config", _config(tmp_path / "p.json", particiones), "--salida", str(eda)]) == 0

    cv = tmp_path / "cv"
    comparacion = _leer(REPO / "configuraciones/entrenamiento_brisc.json") | comun
    comparacion["experimentos"]["1"]["ruta_run_origen"] = str(eda)
    params = comparacion["experimentos"]["7"]
    params["clasificadores"] = [{"tipo": "linear"}]
    params["grid_entrenamiento"] = {"learning_rate": [0.001], "epocas": [1]}
    params["dispositivo_calculo"] = "cpu"
    repetida = params["backbones"][0] | {"id": "resnet50_mismo_perfil"}
    deps = next(d["artefactos"] for d in params["dependencias"] if d["id_experimento"] == 3)
    nuevos_alias = [r | {"entrada": r["entrada"] + "_repetido"} for r in deps]
    for r in nuevos_alias:
        repetida[r["clave"]] = r["entrada"]
    deps.extend(nuevos_alias)
    params["backbones"].append(repetida)
    assert main(["--config", _config(tmp_path / "c.json", comparacion), "--salida", str(cv)]) == 0
    raiz_cv = cv / "Resultados/comparar_modelos_congelados_7"
    ganadora = _leer(raiz_cv / "configuracion_ganadora.json")
    comparativa = _leer(raiz_cv / "resumen_comparacion.json")
    assert comparativa["comparacion_completa"]
    assert comparativa["configuraciones_completas"] == 5
    with (eda / "Resultados/generar_particiones_5/asignaciones_particiones.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        asignaciones = {r["relative_path"]: int(r["fold"]) for r in csv.DictReader(f)}

    for directorio, total in ((raiz_cv, 5), (cv / "Resultados/baselines_2", 2)):
        archivos = sorted((directorio / "predicciones_oof").glob("*.npz"))
        assert len(archivos) == total
        for ruta in archivos:
            with np.load(ruta, allow_pickle=False) as archivo:
                rutas = archivo["relative_path"].tolist()
                assert len(rutas) == len(set(rutas)) == 72
                assert all(r.startswith("train/") for r in rutas)
                assert dict(zip(rutas, archivo["fold"], strict=True)) == asignaciones
                assert archivo["vocabulario"].tolist() == list(DIAGNOSTICOS)

    assert len(list((raiz_cv / "embeddings").glob("*.npz"))) == 4
    perfiles = comparativa["perfiles"]
    assert perfiles["resnet50_mismo_perfil"]["archivo_embeddings"] == perfiles["resnet50"]["archivo_embeddings"]
    assert perfiles["resnet50_mismo_perfil"]["segundos_extraccion_embeddings"] is None
    for i, perfil in enumerate(params["backbones"]):
        entrada = perfiles[perfil["id"]]
        with np.load(raiz_cv / "embeddings" / entrada["archivo_embeddings"], allow_pickle=False) as archivo:
            rutas = archivo["relative_path"].tolist()
            x = archivo["embeddings"]
            assert set(rutas) == asignaciones.keys() and x.shape == (72, 3) and np.isfinite(x).all()
            assert json.loads(archivo["metadata"].item())["preprocesamiento"]["backbone"] == entrada["backbone"]
            for fold in (0, 1):
                indices = [j for j, r in enumerate(rutas) if asignaciones[r] != fold]
                np.testing.assert_array_equal(ajustes[2 * i + fold][0], x[indices])
                np.testing.assert_array_equal(ajustes[2 * i + fold][1], [
                    DIAGNOSTICOS.index(rutas[j].split("/")[1]) for j in indices
                ])
    for i in range(3, 7):
        assert (cv / f"Resultados/preprocesar_imagenes_{i}/graficos/muestras_preprocesamiento.png").is_file()

    elegido = next(i for i, p in comparacion["experimentos"].items()
                  if p.get("backbone") == ganadora["preprocesamiento"]["backbone"])

    fin = tmp_path / "final"
    final = _leer(REPO / "configuraciones/entrenamiento_final_brisc.json") | comun
    final["experimentos"]["1"].update(ruta_run_origen=str(cv), id_experimento_origen=7)
    final["experimentos"]["2"].update(ruta_run_origen=str(cv), id_experimento_origen=int(elegido))
    final["experimentos"]["3"]["dispositivo_calculo"] = "cpu"
    assert main(["--config", _config(tmp_path / "f.json", final), "--salida", str(fin)]) == 0
    raiz = fin / "Resultados/entrenar_modelo_final_3"
    resumen = _leer(raiz / "resumen_entrenamiento.json")
    assert resumen["n_imagenes"] == 72
    assert resumen["id_configuracion"] == ganadora["id_configuracion"]
    assert len(ajustes) == 11
    perfil_ganador = perfiles[ganadora["entrada_backbone"]]
    with np.load(raiz_cv / "embeddings" / perfil_ganador["archivo_embeddings"], allow_pickle=False) as archivo:
        np.testing.assert_allclose(ajustes[-1][0], archivo["embeddings"])
        np.testing.assert_array_equal(ajustes[-1][1], [
            DIAGNOSTICOS.index(r.split("/")[1]) for r in archivo["relative_path"]
        ])
    assert _leer(raiz / "configuracion_modelo_final.json")["seleccion"] == ganadora
    backbone, cabeza, metadata = cargarCheckpoint(raiz / "modelo_final.pt")
    assert metadata["fold_validacion"] is None and not backbone.training
    assert cabeza(torch.from_numpy(ajustes[-1][0])).shape == (72, 4)

    historias = (raiz / "historial_entrenamiento.csv").read_text(encoding="utf-8").splitlines()
    assert historias[0] == "epoca,perdida_train,segundos" and len(historias) == 2

    eval_config = _leer(REPO / "configuraciones/evaluacion_final_brisc.json") | comun
    eval_config["experimentos"]["1"]["ruta_run_origen"] = str(fin)
    eval_config["experimentos"]["2"].update(ruta_run_origen=str(cv), id_experimento_origen=2)
    eval_config["experimentos"]["3"].update(dispositivo_calculo="cpu", batch_size=5)
    cargas, pasadas, lotes_knn = [], [], []
    restaurar = inferencia_brisc.restaurarCheckpoint

    def registrar_carga(*args):
        backbone, cabeza, meta = restaurar(*args)
        cargas.append(meta["semilla"])

        def registrar_lote(modelo, entradas, salida):
            assert not torch.is_grad_enabled() and not modelo.training
            assert not any(p.requires_grad for p in modelo.parameters())
            pasadas.append(len(entradas[0]))

        backbone.register_forward_hook(registrar_lote)
        return backbone, cabeza, meta

    from sklearn.pipeline import Pipeline
    predict_proba = Pipeline.predict_proba

    def registrar_knn(self, rutas):
        assert all(r.parent.parent.name == "test" for r in rutas)
        lotes_knn.extend(rutas)
        return predict_proba(self, rutas)

    def prohibido(*args, **kwargs):
        raise AssertionError("El análisis no debe ajustar ni cargar un modelo adicional")

    monkeypatch.setattr(inferencia_brisc, "restaurarCheckpoint", registrar_carga)
    monkeypatch.setattr(Pipeline, "predict_proba", registrar_knn)
    monkeypatch.setattr(Pipeline, "fit", prohibido)
    monkeypatch.setattr(Pipeline, "predict", prohibido)
    evaluacion = tmp_path / "eval"
    cfg = _config(tmp_path / "v.json", eval_config)
    assert main(["--config", cfg, "--check", "--salida", str(evaluacion)]) == 0
    assert main(["--config", cfg, "--salida", str(evaluacion)]) == 0
    assert len(cargas) == 1 and pasadas == [5, 5, 2]
    assert len(lotes_knn) == len(set(lotes_knn)) == 12
    e = evaluacion / "Resultados/evaluar_clasificadores_3"
    assert sorted(p.stem for p in (e / "predicciones").glob("*.npz")) == sorted(MODELOS)
    for modelo in MODELOS:
        with np.load(e / "predicciones" / f"{modelo}.npz", allow_pickle=False) as z:
            rutas = list(z["relative_path"])
            assert len(rutas) == len(set(rutas)) == 12
            assert np.array_equal(z["y_true"], [r.split("/")[1] for r in rutas])
            assert ("logits" in z) == (modelo == "modelo_final")
            np.testing.assert_allclose(z["probabilidades"].sum(axis=1), 1, atol=1e-6)
    detalle = _leer(e / "resultados_detallados.json")["modelos"]
    assert detalle["modelo_final"]["curvas_roc"]["glioma"]
    assert detalle["knn"]["curvas_pr"]["glioma"]
    assert (e / "graficos/comparaciones/roc_multiclase.png").is_file()
    assert (e / "graficos/mayoritaria/ejemplos_tumor_no_detectado.png").is_file()
    sub = evaluacion / "Resultados/evaluar_por_subgrupos_4"
    assert len(_leer(sub / "resumen_subgrupos.json")["soportes"]) == 20
    assert (sub / "graficos/diagnostico_plano/modelo_final.png").is_file()

    # Otra ejecución importa solo las predicciones, tras retirar el checkpoint de prueba.
    (raiz / "modelo_final.pt").unlink()
    (evaluacion / "Resultados/importar_artefactos_1/artefactos_importados/modelo_final.pt").unlink()
    monkeypatch.setattr(inferencia_brisc, "restaurarCheckpoint", prohibido)
    solo = eval_config | {"experimentos": {"1": {
        "id": 1, "type": "importar_artefactos", "ruta_run_origen": str(evaluacion), "id_experimento_origen": 3,
        "artefactos_a_importar": [{"clave_origen": "predicciones", "clave_salida": "predicciones", "tipo": "directorio"}],
    }, "4": {"id": 4, "type": "evaluar_por_subgrupos",
              "dependencias": [{"id_experimento": 1, "artefactos": [{"clave": "predicciones"}]}]}}}
    # Reutiliza el ejercicio del grafo y los contratos sin repetir las figuras en esta operación.
    from src.experimentos.evaluacion_clasificadores import evaluar_por_subgrupos
    def publicar_figuras_de_prueba(resultados, contexto, formato):
        carpeta = Path(contexto.directorio) / "graficos"
        carpeta.mkdir()
        (carpeta / "fixture.txt").write_text("Figuras verificadas en la ejecución anterior", encoding="utf-8")

    monkeypatch.setattr(evaluar_por_subgrupos, "graficarSubgrupos", publicar_figuras_de_prueba)
    solo_run = tmp_path / "sub"
    assert main(["--config", _config(tmp_path / "s.json", solo), "--salida", str(solo_run)]) == 0
    nombre = "Resultados/evaluar_por_subgrupos_4/resultados_detallados.json"
    assert _leer(solo_run / nombre) == _leer(evaluacion / nombre)



def test_ajuste_sintetico_inicializa_adamw_y_cabezas_independientes(monkeypatch):
    llamadas = []
    clase_adamw = torch.optim.AdamW

    def optimizador(parametros, **kwargs):
        llamadas.append(kwargs)
        return clase_adamw(parametros, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", optimizador)
    from models.mod_clasificadores import ClasificadorLinear
    from models.mod_comparacion_congelados import HiperparametrosCabeza

    x = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 24
    y = np.tile(np.arange(4), 2)
    h = HiperparametrosCabeza(learning_rate=0.01, weight_decay=0.1, epocas=2, batch_size=4, balancear_clases=False)
    m1, historial = ajuste_brisc.ajustarCabeza(x[:4], y[:4], ClasificadorLinear(), h, 11, torch.device("cpu"))
    m2, _ = ajuste_brisc.ajustarCabeza(x, y, ClasificadorLinear(), h, 12, torch.device("cpu"))
    assert [r["epoca"] for r in historial] == [1, 2]
    assert llamadas == [{"lr": 0.01, "weight_decay": 0.1}] * 2
    assert m1 is not m2 and not torch.equal(m1.weight, m2.weight)

"""CLI, grafo, resultados, importación de artefactos y controles de fuga."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from main import main
from models.mod_pipeline import ParametrosPipeline
from scripts.generar_manifest import generarManifest

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parents[1]


def _configurar(tmp_path, sintetico, manifest, plantilla, experimentos=None):
    config = json.loads((REPO / "configuraciones" / plantilla).read_text(encoding="utf-8"))
    config.update(ruta_dataset=sintetico.name, ruta_manifest=manifest.relative_to(tmp_path).as_posix())
    if experimentos is not None:
        config["experimentos"] = experimentos
    ruta = tmp_path / plantilla
    ruta.write_text(json.dumps(config), encoding="utf-8")
    return ruta


def _registro(salida, tipo, id_experimento):
    p = salida / "Resultados" / f"{tipo}_{id_experimento}" / "resultados.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _artefacto(registro, clave):
    return Path(registro["resultados"]["artefactos"][clave]["ruta"])


def test_pipeline_real_e_importacion(sintetico, tmp_path):
    directorio_manifest = tmp_path / "bisrc_manifest"
    assert not generarManifest(sintetico, directorio_manifest)
    csv_path = directorio_manifest / "manifest.csv"
    config = _configurar(tmp_path, sintetico, csv_path, "eda_brisc.json")
    datos = json.loads(config.read_text(encoding="utf-8"))
    invalido = json.loads(json.dumps(datos))
    invalido["experimentos"]["1"]["comprobar_calidad_visual"] = True
    with pytest.raises(ValidationError, match="comprobar_calidad_visual"):
        ParametrosPipeline.model_validate(invalido)
    invalido = json.loads(json.dumps(datos))
    invalido.pop("ruta_manifest")
    with pytest.raises(ValidationError, match="requieren ruta_manifest"):
        ParametrosPipeline.model_validate(invalido)
    datos["experimentos"]["5"]["seed_especifica"] = 73
    config.write_text(json.dumps(datos), encoding="utf-8")

    original = _configurar(tmp_path, sintetico, csv_path, "auditoria_brisc_original.json")
    original_salida = tmp_path / "inicial"
    assert main(["--config", str(original), "--salida", str(original_salida), "--check"]) == 0
    assert not original_salida.exists()
    assert main(["--config", str(original), "--salida", str(original_salida)]) == 0

    salida = tmp_path / "ejecucion"
    assert main(["--config", str(config), "--salida", str(salida), "--check"]) == 0
    assert not salida.exists()
    assert main(["--config", str(config), "--salida", str(salida)]) == 0
    auditoria, estadisticas, caracteristicas, correlaciones, folds = (
        _registro(salida, exp["type"], exp["id"]) for exp in datos["experimentos"].values()
    )
    for registro in (auditoria, estadisticas, caracteristicas, correlaciones, folds):
        assert registro["estado"] == "exitoso"
        graficos = _artefacto(registro, "graficos")
        assert list(graficos.glob("*.png"))
        for figura in graficos.glob("*.png"):
            with Image.open(figura) as imagen:
                assert min(imagen.size) > 400
                assert np.asarray(imagen.convert("L")).std() > 5
        for artefacto in registro["resultados"]["artefactos"].values():
            if artefacto["tipo"] == "json":
                def invalido_json(valor):
                    pytest.fail(f"JSON no estándar: {valor}")

                json.loads(Path(artefacto["ruta"]).read_text(encoding="utf-8"), parse_constant=invalido_json)
    huella = sha256(csv_path.read_bytes()).hexdigest()
    reproducibilidad = json.loads((salida / "reproducibilidad.json").read_text(encoding="utf-8"))
    assert reproducibilidad["hash_manifest"] == huella
    assert len(reproducibilidad["manifest_dataset"]["files"]) == 84

    for registro, clave in ((caracteristicas, "caracteristicas_imagenes"), (folds, "asignaciones_particiones")):
        ruta = _artefacto(registro, clave)
        with ruta.open(encoding="utf-8", newline="") as fichero:
            filas = list(csv.DictReader(fichero))
        assert len(filas) == 72 and all(f["relative_path"].startswith("train/") for f in filas)
    fold_resumen = json.loads(_artefacto(folds, "resumen_particiones").read_text(encoding="utf-8"))
    assert fold_resumen["configuracion"]["semilla"] == 73
    suma = json.loads(_artefacto(correlaciones, "resumen_correlaciones").read_text(encoding="utf-8"))
    assert suma["n_imagenes"] == 72 and suma["split"] == "train"
    comun = json.loads(_artefacto(correlaciones, "correlaciones_resolucion_comun").read_text(encoding="utf-8"))
    assert comun["512x512"]["n_imagenes"] == 12
    assert all(v["n"] == 3 for v in comun["512x512"]["cobertura_diagnostico"].values())

    reutilizar = {
        "3": {"id": 3, "type": "importar_artefactos", "ruta_run_origen": salida.name, "id_experimento_origen": 3,
              "artefactos_a_importar": [{"clave_origen": "caracteristicas_imagenes",
                                        "clave_salida": "caracteristicas_imagenes", "tipo": "csv"}]},
        "4": datos["experimentos"]["4"],
    }
    config_reuso = _configurar(tmp_path, sintetico, csv_path, "eda_brisc.json", reutilizar)
    assert main(["--config", str(config_reuso), "--check"]) == 0
    reuso = tmp_path / "reuso"
    assert main(["--config", str(config_reuso), "--salida", str(reuso)]) == 0
    nueva = _registro(reuso, "correlaciones", 4)
    for clave in ("correlaciones_numericas", "asociaciones_categoricas", "resumen_correlaciones"):
        assert _artefacto(nueva, clave).read_bytes() == _artefacto(correlaciones, clave).read_bytes()


def test_pipeline_falla_folds_y_publica_auditoria(sintetico, tmp_path):
    train = next((sintetico / "train/glioma").glob("*.jpg"))
    test = next((sintetico / "test/glioma").glob("*.jpg"))
    train.write_bytes(test.read_bytes())
    manifiesto = tmp_path / "bisrc_manifest"
    generarManifest(sintetico, manifiesto)
    config = _configurar(tmp_path, sintetico, manifiesto / "manifest.csv", "eda_brisc.json", {
        "1": {"id": 1, "type": "auditoria_calidad"},
        "5": {"id": 5, "type": "generar_particiones"},
    })
    salida = tmp_path / "ejecucion"
    assert main(["--config", str(config), "--salida", str(salida)]) == 2
    auditoria = _registro(salida, "auditoria_calidad", 1)
    folds = _registro(salida, "generar_particiones", 5)
    assert auditoria["estado"] == "exitoso"
    assert json.loads(_artefacto(auditoria, "resumen_auditoria").read_text(encoding="utf-8"))["estado_calidad"] == "no_apto"
    assert folds["estado"] == "fallido" and "compartidos entre train y test" in folds["error"]["mensaje"]

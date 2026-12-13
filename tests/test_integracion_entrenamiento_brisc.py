"""Integración pendiente: ejecuta el framework y ajusta cabezas pequeñas con datos ficticios."""

import json
from pathlib import Path

import torch
from torch import nn

from main import main
from scripts.generar_manifest import generarManifest
from src.experimentos.entrenamiento_clasificadores import comparar_modelos_congelados, entrenar_modelo_final
from src.utils import ajuste_brisc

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
    params["guardar_embeddings"] = True
    assert main(["--config", _config(tmp_path / "c.json", comparacion), "--salida", str(cv)]) == 0
    ganadora = _leer(cv / "Resultados/comparar_modelos_congelados_7/configuracion_ganadora.json")
    elegido = next(i for i, p in comparacion["experimentos"].items()
                  if p.get("backbone") == ganadora["preprocesamiento"]["backbone"])

    fin = tmp_path / "final"
    final = _leer(REPO / "configuraciones/entrenamiento_final_brisc.json") | comun
    final["experimentos"]["1"]["ruta_run_origen"] = str(cv)
    final["experimentos"]["2"].update(ruta_run_origen=str(cv), id_experimento_origen=int(elegido))
    final["experimentos"]["3"]["dispositivo_calculo"] = "cpu"
    assert main(["--config", _config(tmp_path / "f.json", final), "--salida", str(fin)]) == 0
    raiz = fin / "Resultados/entrenar_modelo_final_3"
    resumen = _leer(raiz / "resumen_entrenamiento.json")
    assert resumen["n_imagenes"] == 72
    assert resumen["id_configuracion"] == ganadora["id_configuracion"]
    assert (raiz / "modelo_final.pt").is_file()


def test_ajuste_sintetico_inicializa_adamw_y_cabezas_independientes(monkeypatch):
    llamadas = []
    clase_adamw = torch.optim.AdamW

    def optimizador(parametros, **kwargs):
        llamadas.append(kwargs)
        return clase_adamw(parametros, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", optimizador)
    from models.mod_clasificadores import ClasificadorLinear
    from models.mod_comparacion_congelados import HiperparametrosCabeza
    import numpy as np

    x = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 24
    y = np.tile(np.arange(4), 2)
    h = HiperparametrosCabeza(learning_rate=0.01, weight_decay=0.1, epocas=2, batch_size=4, balancear_clases=False)
    m1, historial = ajuste_brisc.ajustarCabeza(x[:4], y[:4], ClasificadorLinear(), h, 11, torch.device("cpu"))
    m2, _ = ajuste_brisc.ajustarCabeza(x, y, ClasificadorLinear(), h, 12, torch.device("cpu"))
    assert [r["epoca"] for r in historial] == [1, 2]
    assert llamadas == [{"lr": 0.01, "weight_decay": 0.1}] * 2
    assert m1 is not m2 and not torch.equal(m1.weight, m2.weight)

"""Verificaciones aisladas de geometría, dependencias, inferencia y checkpoints."""

import io
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from torch import nn

from models.mod_comparacion_congelados import expandirConfiguraciones
from models.mod_entrenamiento_brisc import ConfiguracionGanadoraBRISC, PreprocesamientoBRISC
from src.experimentos.entrenamiento_clasificadores.comparar_modelos_congelados import (
    _resumenComparacion, seleccionarCheckpoints,
)
from src.experimentos.entrenamiento_clasificadores.preprocesar_imagenes import _seleccionarMuestras
from src.experimentos.entrenamiento_clasificadores.entrenar_modelo_final import validarSeleccionPreparada
from src.experimentos.registro_experimentos import resolverExperimento
from src.utils import ajuste_brisc
from src.utils.baselines_brisc import crearBaseline, pipelineKNN, vectorKNN
from src.utils.datos_entrenamiento_brisc import DatosTrainBRISC, leerArtefacto, publicar, validarAsignaciones
from src.utils.metricas_brisc import matrizCostes
from src.utils.preparacion_pipeline import cargarParametrosPipeline
from src.utils.preprocesamiento_brisc import embeddingsPreparados, prepararImagen
from src.utils.utils_entrenamiento import ImagenesPreparadas, cargarCheckpoint, construirClasificador

REPO = Path(__file__).resolve().parents[1]
HUELLA = "a" * 64
ORIGEN = dict.fromkeys(("sha256_manifest", "sha256_dataset", "sha256_asignaciones"), HUELLA)


@pytest.fixture
def perfil():
    return PreprocesamientoBRISC(
        backbone="resnet50", pesos="IMAGENET1K_V2",
        resolucion_salida={"ancho": 8, "alto": 8, "canales": 3},
        interpolacion="bilinear",
        normalizacion_tensor={"aplicada": True, "media": [0.485, 0.456, 0.406],
                              "desviacion": [0.229, 0.224, 0.225], "escalado": "uint8_a_0_1"},
        procedencia=ORIGEN, sha256_indice=HUELLA, sha256_imagenes=HUELLA,
    )


@pytest.fixture
def seleccion(perfil):
    return ConfiguracionGanadoraBRISC(
        id_configuracion="c001", entrada_backbone="resnet50", preprocesamiento=perfil, sha256_preprocesamiento=HUELLA,
        pesos={"identificador": perfil.pesos, "url": "https://example.invalid/pesos", "sha256": HUELLA,
               "repositorio": "fixture", "revision": "fixture"},
        clasificador={"tipo": "mlp", "capas_ocultas": [3]},
        hiperparametros={"learning_rate": 0.001, "weight_decay": 0.0, "epocas": 20,
                         "batch_size": 64, "balancear_clases": False},
        batch_size_embeddings=16, matriz_costes=matrizCostes().tolist(), bmc_media=0.25,
        bmc_desviacion=0.1, f1_macro_media=0.75,
    )


def test_geometria_individual_sin_recortes():
    imagen = Image.new("RGB", (4, 2), (20, 70, 150))
    imagen.putpixel((0, 0), (24, 74, 154))
    preparada, g = prepararImagen(imagen, (7, 7), "RGB", "bilinear")
    assert preparada.size == (7, 7) and g["dimensiones_redimensionadas"] == (7, 4)
    assert g["padding"] == {"izquierda": 0, "derecha": 0, "arriba": 1, "abajo": 2}
    assert g["color_padding"] == (20, 70, 150)
    assert preparada.getpixel((0, 0)) == preparada.getpixel((6, 6)) == g["color_padding"]
    assert preparada.getpixel((0, 1)) == (24, 74, 154)
    imagen.getexif()[274] = 6
    _, exif = prepararImagen(imagen, (7, 7), "RGB", "bilinear")
    assert exif["dimensiones_con_exif"] == (2, 4)


def test_png_independiente_del_orden_y_normalizacion_unica(tmp_path, perfil):
    imagenes = [Image.new("RGB", (4, 2), (20, 70, 150)), Image.new("RGB", (2, 4), (255, 0, 40))]
    rutas = [tmp_path / f"{i}.png" for i in range(2)]
    for i, imagen in enumerate(imagenes):
        preparada, _ = prepararImagen(imagen, (8, 8), "RGB", "bilinear")
        preparada.save(rutas[i])
    preparada, _ = prepararImagen(imagenes[0], (8, 8), "RGB", "bilinear")
    contenido = io.BytesIO()
    preparada.save(contenido, format="PNG")
    assert contenido.getvalue() == rutas[0].read_bytes()
    tensor = ImagenesPreparadas(rutas, perfil)[0]
    otro = ImagenesPreparadas(rutas[::-1], perfil)[1]
    normalizacion = perfil.normalizacion_tensor
    esperado = (torch.tensor([20, 70, 150]) / 255 - torch.tensor(normalizacion.media)) / torch.tensor(normalizacion.desviacion)
    assert torch.allclose(tensor[:, 0, 0], esperado) and torch.equal(tensor, otro)
    modelo = nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten()).requires_grad_(False)
    antes = {k: v.clone() for k, v in modelo.state_dict().items()}
    from hashlib import sha256
    huellas = [sha256(r.read_bytes()).hexdigest() for r in rutas]
    coleccion = SimpleNamespace(contrato=perfil, rutas=rutas, huellas=huellas)
    a = embeddingsPreparados(modelo, 3, coleccion, torch.device("cpu"), 1, 0)
    coleccion.rutas, coleccion.huellas = rutas[::-1], huellas[::-1]
    b = embeddingsPreparados(modelo, 3, coleccion, torch.device("cpu"), 2, 0)
    assert torch.allclose(a, b.flip(0))
    assert not modelo.training and all(torch.equal(v, antes[k]) for k, v in modelo.state_dict().items())


def test_compatibilidad_estricta_y_checkpoint_sintetico(perfil, seleccion, tmp_path, monkeypatch):
    campos = perfil.model_dump()
    for cambio in ({"version_contrato": 3}, {"interpolacion": "bicubica"}):
        with pytest.raises(ValidationError):
            PreprocesamientoBRISC.model_validate(campos | cambio)
    coleccion = SimpleNamespace(contrato=perfil, sha256_contrato=HUELLA)
    validarSeleccionPreparada(seleccion, coleccion)
    coleccion.sha256_contrato = "b" * 64
    with pytest.raises(ValueError, match="exactamente"):
        validarSeleccionPreparada(seleccion, coleccion)

    def cargar(backbone, dispositivo, *, identificador_pesos, referencia_pesos):
        assert backbone == perfil.backbone
        assert identificador_pesos == seleccion.pesos.identificador
        assert referencia_pesos == seleccion.pesos.model_dump()
        return nn.Identity().eval(), 3, referencia_pesos

    monkeypatch.setattr(ajuste_brisc, "crearBackbone", cargar)
    head = construirClasificador(seleccion.clasificador, 3, 4)
    ruta = tmp_path / "modelo.pt"
    ajuste_brisc.publicarCheckpointBRISC(ruta, head.state_dict(), seleccion, 3, 42, None)
    _, restaurada, metadata = cargarCheckpoint(ruta)
    assert metadata["atributo_objetivo"] == "tumor_label"
    assert metadata["fold_validacion"] is None
    assert all(torch.equal(t, head.state_dict()[k]) for k, t in restaurada.state_dict().items())


def test_asignaciones_y_procedencia(tmp_path):
    rutas = tuple(f"train/imagen{i}.jpg" for i in range(8))
    etiquetas = np.tile(np.arange(4), 2)
    contenido = ("relative_path,fold\n" + "".join(f"{r},{i // 4}\n" for i, r in reversed(list(enumerate(rutas))))).encode()
    folds = validarAsignaciones(contenido, rutas, etiquetas, 2)
    datos = DatosTrainBRISC([], rutas, etiquetas, ORIGEN, folds)
    train, val = datos.indices(0)
    assert train.tolist() == [4, 5, 6, 7] and val.tolist() == [0, 1, 2, 3]
    for variante, motivo in (
        (contenido.replace(b"train/imagen0", b"test/imagen0"), "train"),
        (contenido.replace(b"imagen0", b"imagen1"), "duplicadas"),
        (contenido.replace(b"imagen0", b"otra"), "Cobertura"),
        (contenido.replace(b"imagen0.jpg,0", b"imagen0.jpg,1"), "Faltan clases"),
    ):
        with pytest.raises(ValueError, match=motivo):
            validarAsignaciones(variante, rutas, etiquetas, 2)
    p = tmp_path / "folds.csv"
    p.write_bytes(contenido)
    artefacto = publicar("csv", p, ORIGEN)
    assert leerArtefacto(artefacto, "csv", ORIGEN)[0] == contenido
    with pytest.raises(ValueError, match="Procedencia"):
        leerArtefacto(artefacto, "csv", ORIGEN | {"sha256_manifest": "b" * 64})
    p.write_bytes(contenido + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        leerArtefacto(artefacto, "csv", ORIGEN)


def test_knn_y_mayoritaria_con_modelos_de_juguete(tmp_path):
    rutas = []
    for i, valor in enumerate(range(15, 135, 15)):
        p = tmp_path / f"{i}.png"
        Image.new("L", (4, 3), valor).save(p)
        rutas.append(p)
    x = np.stack([vectorKNN(Image.new("L", (4, 3), valor)) for valor in range(15, 135, 15)])
    y = np.array([0, 0, 0, 1, 2, 3, 1, 1])
    mayor = crearBaseline("mayoritaria").fit(x[:6], y[:6])
    assert mayor.predict(x[6:]).tolist() == [0, 0]
    base = crearBaseline("knn").fit(x[:6], y[:6])
    assert base.n_neighbors == 5 and base.metric == "euclidean" and base._fit_X.shape == (6, 4096)
    assert np.array_equal(base._fit_X, x[:6])
    f = tmp_path / "knn.joblib"
    joblib.dump(pipelineKNN(base), f)
    recargada = joblib.load(f)
    assert np.allclose(recargada.predict_proba(rutas[6:]), base.predict_proba(x[6:]))


def test_grid_y_configuraciones_sin_ejecutar():
    for nombre in ("entrenamiento_brisc.json", "entrenamiento_final_brisc.json"):
        configuracion = cargarParametrosPipeline(REPO / "configuraciones" / nombre)
        salidas = {}
        for id_experimento, params in configuracion.experimentos.items():
            experimento = resolverExperimento(params.type)(params)
            tipos = {r.entrada or r.clave: salidas[d.id_experimento][r.clave].tipo
                     for d in params.dependencias for r in d.artefactos}
            experimento.validarTiposEntradas(tipos)
            salidas[id_experimento] = experimento.obtenerSalidasPrevistas()
        if nombre == "entrenamiento_brisc.json":
            params = configuracion.experimentos[7]
            grid = expandirConfiguraciones(params.backbones, params.clasificadores, params.grid_entrenamiento)
            redes = {"resnet50", "vit_b_16", "convnext_base", "dinov2_vitb14"}
            assert {b.backbone for b in params.backbones} == redes
            assert {p.backbone for p in configuracion.experimentos.values()
                    if p.type == "preprocesar_imagenes" and p.generar_muestras_visuales
                    and p.numero_muestras_visuales == 8 and p.resolucion == 224} == redes
            assert params.guardar_embeddings
            assert Counter((c.entrada, c.clasificador.tipo) for c in grid) == {
                (red, tipo): n for red in redes for tipo, n in (("linear", 4), ("mlp", 8))
            }
            assert len(grid) * 5 == 240
            assert {c.entrenamiento.epocas for c in grid} == {20}
            assert {c.entrenamiento.learning_rate for c in grid} == {0.001, 0.0001}
            assert {c.entrenamiento.weight_decay for c in grid} == {0, 0.0001}
            assert {c.entrenamiento.batch_size for c in grid} == {64}
            assert {c.entrenamiento.balancear_clases for c in grid} == {False}
            mlp = [c.clasificador for c in grid if c.clasificador.tipo == "mlp"]
            assert {tuple(c.capas_ocultas) for c in mlp} == {(128,)}
            assert {c.activacion for c in mlp} == {"relu"}
            assert {c.dropout for c in mlp} == {0, 0.2}
            invalido = json.loads(params.model_dump_json())
            with pytest.raises(ValidationError, match="optimizador"):
                type(params).model_validate(invalido | {"optimizador": {"tipo": "sgd"}})
            candidatos = [
                {"id_configuracion": "c002", "backbone": "a", "clasificador": "linear"},
                {"id_configuracion": "c001", "backbone": "a", "clasificador": "mlp"},
                {"id_configuracion": "c003", "backbone": "b", "clasificador": "linear"},
            ]
            assert seleccionarCheckpoints(candidatos, params.guardado_modelos) == ["c002", "c003"]


def test_pesos_de_clase_se_calculan_sobre_la_muestra_de_ajuste():
    etiquetas = np.array([0, 1, 2, 3, 3, 3])
    pesos = ajuste_brisc.pesosCabeza(etiquetas, True)
    assert torch.allclose(pesos, torch.tensor([1.5, 1.5, 1.5, 0.5, 0.5, 0.5]))
    assert torch.all(ajuste_brisc.pesosCabeza(etiquetas, False) == 1)


def test_muestras_representan_geometrias_y_son_independientes_del_orden():
    variantes = [
        ((512, 512), "glioma", "ax"),
        ((40, 40), "meningioma", "co"),
        ((20, 40), "no_tumor", "sa"),
        ((40, 20), "glioma", "co"),
        ((20, 40), "pituitary", "ax"),
    ]
    filas = [{"relative_path": f"train/{i}.jpg", "tumor_label": tumor, "plane_code": plano}
             for i, (_, tumor, plano) in enumerate(variantes)]
    geometria = {fila["relative_path"]: {"dimensiones_con_exif": dims}
                 for fila, (dims, _, _) in zip(filas, variantes, strict=True)}
    elegidas = _seleccionarMuestras(filas[::-1], geometria, 8)
    assert elegidas == _seleccionarMuestras(filas, geometria, 8) == filas
    assert {fila["tumor_label"] for fila in elegidas} == {"glioma", "meningioma", "no_tumor", "pituitary"}
    assert {fila["plane_code"] for fila in elegidas} == {"ax", "co", "sa"}


def test_resumen_comparacion_parcial_identifica_backbone_y_motivo():
    completa = {"id_configuracion": "c1", "backbone": "resnet50", "entrada_backbone": "r",
                "clasificador": "linear", "estado": "completa", "folds_completos": 5}
    parcial = {"id_configuracion": "c2", "backbone": "resnet50", "estado": "incompleta", "folds_completos": 1}
    fallida = {"id_configuracion": "c3", "backbone": "vit_b_16", "estado": "incompleta", "folds_completos": 0}
    detalles = {r["id_configuracion"]: {"resumen": r} for r in (completa, parcial, fallida)}
    resumen = _resumenComparacion([completa], detalles, {}, {"c3": "No se pudo cargar el backbone"}, ORIGEN)
    assert resumen["estado_comparacion"] == "parcial" and not resumen["comparacion_completa"]
    assert resumen["ganadora"] == completa
    assert resumen["configuraciones_previstas"] == 3
    assert resumen["configuraciones_completas"] == resumen["configuraciones_incompletas"] == resumen["configuraciones_fallidas"] == 1
    assert resumen["cobertura_por_backbone"] == {
        "resnet50": {"previstas": 2, "completas": 1, "incompletas": 1, "fallidas": 0},
        "vit_b_16": {"previstas": 1, "completas": 0, "incompletas": 0, "fallidas": 1},
    }
    assert resumen["backbones_sin_configuracion_completa"] == ["vit_b_16"]
    assert resumen["incidencias"]["c3"] == "No se pudo cargar el backbone"

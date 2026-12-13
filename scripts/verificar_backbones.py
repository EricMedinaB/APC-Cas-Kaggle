"""Comprueba los pesos oficiales y checkpoints de BRISC con dos imágenes sintéticas."""

import argparse
import gc
import json
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from torch import nn

from models.mod_entrenamiento_brisc import ConfiguracionGanadoraBRISC, PreprocesamientoBRISC
from src.utils.ajuste_brisc import publicarCheckpointBRISC
from src.utils.metricas_brisc import matrizCostes
from src.utils.preprocesamiento_brisc import prepararImagen
from src.utils.reproducibilidad import fijarSemilla, sha256Archivo
from src.utils.utils_entrenamiento import (
    ImagenesPreparadas, cargarCheckpoint, construirClasificador, crearBackbone, extraerEmbeddings,
    seleccionarDispositivo,
)
from src.utils.utils_preprocesamiento import PERFILES_BACKBONE

LADO = 224


def _huellaEstado(modelo):
    huella = sha256()
    for nombre, tensor in modelo.state_dict().items():
        huella.update(nombre.encode("utf-8"))
        huella.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return huella.hexdigest()


def verificarBackbone(nombre, dispositivo, directorio):
    inicio = perf_counter()
    fijarSemilla(42, actualizar_entorno=False)
    perfil = PERFILES_BACKBONE[nombre]
    rutas = []
    rng = np.random.default_rng(42)
    for i, tamano in enumerate(((45, 70), (81, 57))):
        pixeles = rng.integers(0, 256, size=(*tamano, 3), dtype=np.uint8)
        imagen, _ = prepararImagen(Image.fromarray(pixeles), (LADO, LADO), "RGB", perfil.interpolacion)
        ruta = directorio / f"{i}.png"
        imagen.save(ruta)
        rutas.append(ruta)
    huellas = [sha256Archivo(p) for p in rutas]
    huella_fixture = sha256("".join(huellas).encode("ascii")).hexdigest()
    contrato = PreprocesamientoBRISC(
        backbone=nombre, pesos=perfil.pesos, interpolacion=perfil.interpolacion,
        resolucion_salida={"ancho": LADO, "alto": LADO, "canales": 3},
        normalizacion_tensor={"aplicada": True, "media": perfil.media, "desviacion": perfil.desviacion,
                              "escalado": "uint8_a_0_1"},
        procedencia=dict.fromkeys(("sha256_manifest", "sha256_dataset", "sha256_asignaciones"), huella_fixture),
        sha256_indice=huella_fixture, sha256_imagenes=huella_fixture,
    )
    imagenes = ImagenesPreparadas(rutas, contrato, huellas_png=huellas)
    with Image.open(rutas[0]) as imagen:
        rgb = torch.tensor(imagen.getpixel((0, 0))) / 255
    torch.testing.assert_close(imagenes[0][:, 0, 0], (rgb - torch.tensor(perfil.media)) / torch.tensor(perfil.desviacion))

    backbone, dimension, fuente = crearBackbone(nombre, dispositivo, identificador_pesos=perfil.pesos)
    assert dimension == perfil.dimension
    cabeza_original = {
        "resnet50": lambda m: m.fc, "vit_b_16": lambda m: m.heads,
        "convnext_base": lambda m: m.classifier[-1], "dinov2_vitb14": lambda m: m.head,
    }[nombre](backbone)
    assert isinstance(cabeza_original, nn.Identity)
    assert all(not m.training for m in backbone.modules()) and all(not p.requires_grad for p in backbone.parameters())
    estado = _huellaEstado(backbone)
    emb1 = extraerEmbeddings(backbone, dimension, imagenes, dispositivo, 1, 0)
    emb2 = extraerEmbeddings(backbone, dimension, imagenes, dispositivo, 2, 0)
    assert emb1.shape == emb2.shape == (len(rutas), perfil.dimension)
    assert not emb1.requires_grad and not emb2.requires_grad
    assert torch.isfinite(emb1).all() and torch.isfinite(emb2).all()
    tolerancia = {"rtol": 2e-4, "atol": 2e-4}
    torch.testing.assert_close(emb1, emb2, **tolerancia)
    assert _huellaEstado(backbone) == estado

    seleccion = ConfiguracionGanadoraBRISC(
        id_configuracion="c001", entrada_backbone=nombre, preprocesamiento=contrato,
        sha256_preprocesamiento=huella_fixture, pesos=fuente, clasificador={"tipo": "linear"},
        hiperparametros={"learning_rate": 0.001, "weight_decay": 0.0, "epocas": 1,
                         "batch_size": 2, "balancear_clases": False},
        batch_size_embeddings=2, matriz_costes=matrizCostes().tolist(), bmc_media=0,
        bmc_desviacion=0, f1_macro_media=1,
    )
    cabeza = construirClasificador(seleccion.clasificador, dimension, 4).eval()
    with torch.inference_mode():
        prediccion = cabeza(emb2)
    checkpoint = directorio / "modelo.pt"
    publicarCheckpointBRISC(checkpoint, cabeza.state_dict(), seleccion, dimension, 42, None)
    del backbone, cabeza
    gc.collect()
    if dispositivo.type == "cuda":
        torch.cuda.empty_cache()
    restaurado, cabeza, metadata = cargarCheckpoint(checkpoint, str(dispositivo))
    assert _huellaEstado(restaurado) == estado
    assert metadata["seleccion"]["pesos"] == fuente
    emb_restaurado = extraerEmbeddings(restaurado, dimension, imagenes, dispositivo, 2, 0)
    with torch.inference_mode():
        torch.testing.assert_close(cabeza(emb_restaurado.to(dispositivo)).cpu(), prediccion, **tolerancia)
    return {
        "backbone": nombre, "pesos": fuente, "dispositivo": str(dispositivo), "forma": list(emb2.shape),
        "diferencia_max_batch": float((emb1 - emb2).abs().max()), "checkpoint": "recuperado",
        "sha256_estado_congelado": estado, "segundos": round(perf_counter() - inicio, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backbone", choices=PERFILES_BACKBONE, action="append")
    args = parser.parse_args()
    dispositivo = seleccionarDispositivo(args.dispositivo)
    if dispositivo.type == "cuda":
        # El test compara tamaños de batch en FP32. La elección de kernel con
        # TF32 puede introducir diferencias mayores sin cambiar el modelo.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    fallos = 0
    for nombre in args.backbone or PERFILES_BACKBONE:
        try:
            with tempfile.TemporaryDirectory(prefix="brisc-backbone-") as temporal:
                resultado = verificarBackbone(nombre, dispositivo, Path(temporal))
            print(json.dumps({"estado": "verificado", **resultado}), flush=True)
        except (OSError, RuntimeError, ValueError, ImportError, AssertionError) as error:
            fallos += 1
            print(json.dumps({"estado": "fallido", "backbone": nombre, "tipo": type(error).__name__,
                              "error": str(error)}), flush=True)
        finally:
            gc.collect()
            if dispositivo.type == "cuda":
                torch.cuda.empty_cache()
    return int(bool(fallos))


if __name__ == "__main__":
    sys.exit(main())

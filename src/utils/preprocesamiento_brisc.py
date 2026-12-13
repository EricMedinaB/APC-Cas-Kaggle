"""Geometría por imagen para BRISC y lectura de colecciones preparadas."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, ImageStat

from models.mod_entrenamiento_brisc import PreprocesamientoBRISC
from src.utils.datos_entrenamiento_brisc import leerArtefacto, leerTabla, validarCobertura, verificarOrigen
from src.utils.importacion_artefactos import rutaArtefactoParaIO, sha256Recurso
from src.utils.utils_brisc import PATRON_HASH, rutaImagen
from src.utils.utils_entrenamiento import ImagenesPreparadas, extraerEmbeddings
from src.utils.utils_preprocesamiento import obtenerPerfilBackbone

COLUMNAS_PREPROCESADAS = ("relative_path", "processed_path", "sha256_procesado")


def abrirOriginal(ruta: Path, huella: str, dimensiones=None) -> Image.Image:
    """Abre el JPEG de train que corresponde a los bytes del manifest."""
    contenido = ruta.read_bytes()
    if sha256(contenido).hexdigest() != huella:
        raise ValueError(f"El JPEG ha cambiado respecto al manifest: {ruta}")
    with Image.open(BytesIO(contenido), formats=["JPEG"]) as imagen:
        if dimensiones and all(dimensiones) and imagen.size != dimensiones:
            raise ValueError(f"Dimensiones originales incompatibles con el manifest: {ruta}")
        imagen.load()
        return imagen.copy()


def prepararImagen(imagen: Image.Image, tamano: tuple[int, int], modo: str, interpolacion: str):
    """Aplica EXIF, conversión y letterbox con la media previa al resize."""
    if modo not in ("RGB", "L") or min(tamano) < 1:
        raise ValueError("Se requiere modo RGB o L y resolución positiva")
    filtro = {"bilinear": Image.Resampling.BILINEAR, "bicubica": Image.Resampling.BICUBIC}[interpolacion]
    orientada = ImageOps.exif_transpose(imagen).convert(modo)
    # round de Python redondea las mitades al entero par.
    medias = tuple(round(v) for v in ImageStat.Stat(orientada).mean)
    color = medias if modo == "RGB" else medias[0]
    escala = min(destino / original for destino, original in zip(tamano, orientada.size, strict=True))
    ancho, alto = [max(1, min(destino, round(original * escala)))
                   for destino, original in zip(tamano, orientada.size, strict=True)]
    izquierda, arriba = (tamano[0] - ancho) // 2, (tamano[1] - alto) // 2
    salida = Image.new(modo, tamano, color)
    salida.paste(orientada.resize((ancho, alto), filtro), (izquierda, arriba))
    return salida, {
        "dimensiones_originales": imagen.size,
        "dimensiones_con_exif": orientada.size,
        "dimensiones_redimensionadas": (ancho, alto),
        "padding": {"izquierda": izquierda, "arriba": arriba,
                    "derecha": tamano[0] - ancho - izquierda, "abajo": tamano[1] - alto - arriba},
        "color_padding": color,
    }


@dataclass(frozen=True)
class ColeccionPreparadaBRISC:
    contrato: PreprocesamientoBRISC
    sha256_contrato: str
    rutas: list[Path]
    huellas: list[str]


def cargarPreprocesado(entradas, datos_train, *, backbone=None, pesos=None) -> ColeccionPreparadaBRISC:
    """Valida las tres salidas importables y alinea los PNG por ruta original."""
    origen = datos_train.origen
    cuerpo, sha_contrato = leerArtefacto(entradas["configuracion_preprocesamiento"], "json", origen)
    contrato = PreprocesamientoBRISC.model_validate_json(cuerpo)
    procedencia = contrato.procedencia.model_dump()
    if any(procedencia.get(campo) != valor for campo, valor in origen.items()):
        raise ValueError("El contrato preprocesado pertenece a otro manifest, dataset o conjunto de folds")
    if backbone is not None and (contrato.backbone != backbone or
                                 contrato.pesos != obtenerPerfilBackbone(backbone, pesos).pesos):
        raise ValueError("El backbone o los pesos de la entrada no coinciden con el perfil preprocesado")
    csv, sha_indice = leerArtefacto(entradas["dataset_preprocesado"], "csv", procedencia)
    imagenes = entradas["imagenes_preprocesadas"]
    sha_imagenes = verificarOrigen(imagenes, "directorio", procedencia)
    raiz_imagenes = rutaArtefactoParaIO(imagenes.ruta)
    if (sha_indice != contrato.sha256_indice or sha_imagenes != contrato.sha256_imagenes
            or not raiz_imagenes.is_dir() or sha256Recurso(raiz_imagenes) != sha_imagenes):
        raise ValueError("Las huellas de la colección preparada no coinciden con el contrato")

    filas = leerTabla(csv, COLUMNAS_PREPROCESADAS)
    validarCobertura([r["relative_path"] for r in filas], datos_train.rutas)
    nombres = {r["processed_path"] for r in filas}
    if (len(nombres) != len(filas) or any(Path(n).suffix != ".png" for n in nombres)
            or any(not PATRON_HASH.fullmatch(r["sha256_procesado"]) for r in filas)):
        raise ValueError("La correspondencia de PNG debe ser uno a uno y tener huellas válidas")
    if nombres != {p.relative_to(raiz_imagenes).as_posix() for p in raiz_imagenes.rglob("*") if p.is_file()}:
        raise ValueError("El índice de imágenes preparadas debe identificar todos los archivos del directorio")
    alineadas = {r["relative_path"]: r for r in filas}
    rutas = [rutaImagen(raiz_imagenes, alineadas[r]["processed_path"]) for r in datos_train.rutas]
    huellas = [alineadas[r]["sha256_procesado"] for r in datos_train.rutas]
    return ColeccionPreparadaBRISC(contrato, sha_contrato, rutas, huellas)


def embeddingsPreparados(backbone, dimension, coleccion, dispositivo, batch_size, workers):
    imagenes = ImagenesPreparadas(coleccion.rutas, coleccion.contrato, huellas_png=coleccion.huellas)
    if any(p.requires_grad for p in backbone.parameters()):
        raise ValueError("El backbone debe estar completamente congelado")
    return extraerEmbeddings(backbone, dimension, imagenes, dispositivo, batch_size, workers)

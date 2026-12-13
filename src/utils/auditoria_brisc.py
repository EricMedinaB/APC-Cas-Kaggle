"""Comprobaciones físicas y de calidad reutilizadas por la auditoría y los folds."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.utils.utils_brisc import (
    CAMPOS_MANIFEST, ERRORES_IMAGEN, SPLITS, UMBRAL_OSCURO,
    ManifestBRISC, abrirJPEG, comprobarAcompanantes, estructuraImagen, interpretarNombre, recorrerDataset,
)

FRACCION_CASI_NEGRA = 0.99
DESVIACION_BAJO_CONTRASTE = 2.0
POLITICA_CALIDAD = {
    "umbral_oscuro_8bit": UMBRAL_OSCURO,
    "fraccion_minima_casi_negra": FRACCION_CASI_NEGRA,
    "desviacion_bajo_contraste_8bit": DESVIACION_BAJO_CONTRASTE,
}

COLUMNAS_INCIDENCIAS = ("ubicacion", "relative_path", "categoria", "codigo", "severidad", "detalle")
COLUMNAS_INVENTARIO = (
    "relative_path", "split", "tumor_label", "plane_code", "en_manifest", "existe", "legible",
    "width", "height", "file_size_bytes", "sha256", "estado_calidad", "incidencias",
)


@dataclass
class AuditoriaBRISC:
    inventario: list[dict]
    incidencias: list[dict]
    duplicados: list[dict]
    estadisticas_duplicados: dict


def _inspeccionar(ruta: Path, imagen: dict, comprobar_contenido: bool) -> list[tuple[str, str, str]]:
    incidencias = []
    try:
        contenido = ruta.read_bytes()
    except OSError as error:
        return [("archivo_ilegible", "error", str(error))]
    imagen.update(file_size_bytes=len(contenido), sha256=sha256(contenido).hexdigest())
    if not contenido:
        incidencias.append(("tamano_invalido", "error", "El archivo está vacío."))
    try:
        gris = abrirJPEG(contenido)
    except ERRORES_IMAGEN as error:
        incidencias.append(("imagen_ilegible", "error", str(error)))
        return incidencias
    imagen.update(legible=True, width=gris.width, height=gris.height)
    if min(gris.size) <= 0:
        incidencias.append(("dimensiones_invalidas", "error", "Se esperan dimensiones positivas."))
    if not comprobar_contenido:
        return incidencias

    pixeles = np.asarray(gris)
    minimo, maximo = int(pixeles.min()), int(pixeles.max())
    if minimo == maximo:
        codigo = {0: "imagen_negra", 255: "imagen_blanca"}.get(minimo, "intensidad_constante")
        incidencias.append((codigo, "error", f"Intensidad constante de {minimo} sobre 255."))
    else:
        fraccion_oscura = float(np.mean(pixeles <= UMBRAL_OSCURO))
        desviacion = float(pixeles.std())
        if fraccion_oscura >= FRACCION_CASI_NEGRA:
            incidencias.append(("imagen_casi_negra", "aviso", f"Fracción oscura: {fraccion_oscura:.4f}."))
        if desviacion < DESVIACION_BAJO_CONTRASTE:
            incidencias.append(("contraste_muy_bajo", "aviso", f"Desviación de intensidad: {desviacion:.4f}."))
    return incidencias


def agruparDuplicados(inventario: list[dict]) -> tuple[list[dict], dict]:
    por_hash = defaultdict(list)
    for imagen in inventario:
        if imagen["sha256"] is not None:
            por_hash[imagen["sha256"]].append(imagen)

    grupos = []
    afectados = Counter()
    repeticiones = Counter()
    compartidas = Counter()
    for huella, imagenes in sorted(por_hash.items()):
        if len(imagenes) < 2:
            continue
        por_split = Counter(imagen["split"] for imagen in imagenes)
        diagnosticos = {imagen["tumor_label"] for imagen in imagenes} - {None}
        planos = {imagen["plane_code"] for imagen in imagenes} - {None}
        tipos = [f"intra_{split}" for split in SPLITS if por_split[split] > 1]
        if all(por_split[split] for split in SPLITS):
            tipos.append("entre_splits")
            compartidas.update(por_split)
        if len(diagnosticos) > 1:
            tipos.append("conflicto_diagnostico")
        if len(planos) > 1:
            tipos.append("conflicto_plano")
        afectados.update(por_split)
        repeticiones.update(tipos)
        campos = ("relative_path", "split", "tumor_label", "plane_code")
        grupos.append({
            "sha256": huella, "tipos": tipos, "copias_redundantes": len(imagenes) - 1,
            "imagenes": [{campo: imagen[campo] for campo in campos} for imagen in imagenes],
        })
    total = sum(afectados.values())
    resumen = {
        "grupos": len(grupos), "imagenes_implicadas": total, "copias_redundantes": total - len(grupos),
        "imagenes_por_split": {split: afectados[split] for split in (*SPLITS, "desconocido")},
        "grupos_por_tipo": {tipo: repeticiones[tipo] for tipo in
                           ("intra_train", "intra_test", "entre_splits", "conflicto_diagnostico", "conflicto_plano")},
        "imagenes_compartidas_por_split": {split: compartidas[split] for split in SPLITS},
    }
    return grupos, resumen


def auditarDataset(raiz: Path, manifest: ManifestBRISC, *, contenido_test: bool = True) -> AuditoriaBRISC:
    """Contrasta las dos fuentes y comprueba los JPEG sin modificar el dataset.

    Los folds verifican también la integridad de test, con análisis de píxeles reservado a train.
    """
    por_ruta = defaultdict(list)
    incidencias = []
    inventario = []

    def anotar(ubicacion, codigo, detalle, categoria, severidad="error", relativa=None):
        incidencias.append(dict(zip(COLUMNAS_INCIDENCIAS, (ubicacion, relativa, categoria, codigo, severidad, detalle))))

    for problema in manifest.problemas:
        anotar(manifest.ruta.name, "esquema_manifest", problema, "manifest")
    for ruta, codigo, detalle in comprobarAcompanantes(manifest):
        anotar(ruta, codigo, detalle, "manifest", "aviso" if codigo == "firma_ausente" else "error")
    for numero, (fila, estados) in enumerate(zip(manifest.filas, manifest.estados, strict=True), start=2):
        relativa = fila["relative_path"]
        if relativa:
            por_ruta[relativa].append(fila)
        for campo in CAMPOS_MANIFEST:
            if estados[campo] != "valido":
                anotar(f"fila CSV {numero}", f"metadato_{estados[campo]}",
                       f"{campo}: {fila[campo]!r}", "metadatos", relativa=relativa)

    archivos, estructura = recorrerDataset(raiz)
    for ruta, codigo, detalle in estructura:
        anotar(ruta, codigo, detalle, "estructura")
    fisicos = {}
    for ruta in archivos:
        relativa = ruta.relative_to(raiz).as_posix()
        if ruta.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif", ".webp"):
            anotar(relativa, "archivo_inesperado", "Se esperan archivos JPEG con extensión .jpg.", "estructura")
            if relativa not in por_ruta:
                continue
        fisicos[relativa] = ruta

    for relativa in sorted(por_ruta.keys() | fisicos.keys()):
        partes = tuple(relativa.split("/"))
        filas = por_ruta[relativa]
        declarada = filas[0] if filas else {}
        valida = estructuraImagen(partes)
        split = partes[0] if partes[0] in SPLITS else "desconocido"
        diagnostico = partes[1] if valida else None
        ruta = fisicos.get(relativa)
        imagen = dict.fromkeys(COLUMNAS_INVENTARIO)
        imagen.update(relative_path=relativa, split=split, tumor_label=diagnostico, en_manifest=bool(filas),
                      existe=ruta is not None, legible=False)
        if len(filas) > 1:
            anotar(relativa, "ruta_duplicada", f"{len(filas)} filas en el manifest.", "metadatos", relativa=relativa)
        if not valida:
            anotar(relativa, "estructura_imagen", "Se espera split/diagnóstico/imagen.", "estructura", relativa=relativa)
        try:
            nombre = interpretarNombre(partes[-1])
        except ValueError as error:
            codigo = "extension_invalida" if not partes[-1].endswith(".jpg") else "nombre_invalido"
            anotar(relativa, codigo, str(error), "estructura", relativa=relativa)
        else:
            imagen["plane_code"] = nombre["plane_code"]
            if split != nombre["split"] or diagnostico != nombre["tumor_label"]:
                anotar(relativa, "nombre_carpeta_incoherente", "El nombre contradice la carpeta.",
                       "estructura", relativa=relativa)

        if ruta is None:
            anotar(relativa, "imagen_inexistente", "No se encontró el archivo físico.", "integridad", relativa=relativa)
        else:
            if not filas:
                anotar(relativa, "imagen_no_registrada", "El archivo físico no figura en el manifest.",
                       "integridad", relativa=relativa)
            for codigo, severidad, detalle in _inspeccionar(ruta, imagen, contenido_test or split == "train"):
                categoria = "contenido" if codigo.startswith(("imagen_", "intensidad_", "contraste_")) and codigo != "imagen_ilegible" else "integridad"
                anotar(relativa, codigo, detalle, categoria, severidad, relativa)
            for campo in ("width", "height", "file_size_bytes", "sha256"):
                if filas and imagen[campo] is not None and imagen[campo] != declarada[campo]:
                    anotar(relativa, f"{campo}_distinto",
                           f"Manifest: {declarada[campo]!r}, archivo: {imagen[campo]!r}.",
                           "integridad", relativa=relativa)
        inventario.append(imagen)

    for split in SPLITS:
        if not any(imagen["existe"] and imagen["split"] == split for imagen in inventario):
            anotar(split, "split_sin_imagenes", "No se encontraron archivos de imagen en el split.", "integridad")

    indices = defaultdict(list)
    for imagen in inventario:
        partes = imagen["relative_path"].split("/")
        try:
            nombre = interpretarNombre(partes[-1])
        except ValueError:
            continue
        if imagen["split"] == nombre["split"] and imagen["tumor_label"] == nombre["tumor_label"]:
            indices[imagen["split"], nombre["index"]].append(imagen["relative_path"])
    for (split, indice), rutas in indices.items():
        if len(rutas) > 1:
            for relativa in rutas:
                anotar(relativa, "indice_duplicado", f"Índice {indice} repetido en {split}.",
                       "metadatos", relativa=relativa)

    grupos, estadisticas = agruparDuplicados(inventario)
    for grupo in grupos:
        for tipo in grupo["tipos"]:
            for imagen in grupo["imagenes"]:
                if tipo.startswith("intra_") and tipo != f"intra_{imagen['split']}":
                    continue
                relativa = imagen["relative_path"]
                severidad = "error" if tipo in ("entre_splits", "conflicto_diagnostico") else "aviso"
                anotar(relativa, tipo, grupo["sha256"], "duplicados", severidad, relativa)
    por_imagen = defaultdict(list)
    for incidencia in incidencias:
        por_imagen[incidencia["relative_path"]].append(incidencia["severidad"])
    for imagen in inventario:
        severidades = por_imagen[imagen["relative_path"]]
        imagen["estado_calidad"] = "invalida" if "error" in severidades else "revision" if severidades else "valida"
        imagen["incidencias"] = len(severidades)
    return AuditoriaBRISC(inventario, incidencias, grupos, estadisticas)

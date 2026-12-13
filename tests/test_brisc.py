"""Pruebas de los cálculos, las incidencias y las garantías de partición."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from models.mod_artefactos import Artefacto
from scripts.generar_manifest import NOMBRES, generarManifest
from src.experimentos.analisis_BD.auditoria_calidad import resumirAuditoria
from src.experimentos.analisis_BD.correlaciones import (
    asociacionCategorica, asociarNumericas, correlacionesNumericas, unirCaracteristicas,
)
from src.experimentos.analisis_BD.estadisticas_bd import calcularEstadisticas
from src.experimentos.analisis_BD.extraer_caracteristicas import (
    calcularCaracteristicas, extraerTrain,
)
from src.experimentos.analisis_BD.generar_particiones import generarFolds
from src.utils.auditoria_brisc import AuditoriaBRISC, auditarDataset
from src.utils.caracteristicas_brisc import CARACTERISTICAS, VERSION_CARACTERISTICAS
from src.utils.utils_brisc import CAMPOS_MANIFEST, cargarManifest, comprobarAcompanantes, geometria, interpretarNombre
from src.utils.validacion_particiones import ErrorIntegridadParticiones, validarFoldsBRISC
from conftest import crearEstructura, crearImagen


def test_manifest_determinista_y_equivalente(sintetico, tmp_path):
    salida = tmp_path / "manifest"
    assert generarManifest(sintetico, salida) == []
    primero = {n: (salida / n).read_bytes() for n in NOMBRES}
    assert generarManifest(sintetico, salida) == []
    assert primero == {n: (salida / n).read_bytes() for n in NOMBRES}
    assert all(b"\r" not in contenido for contenido in primero.values())
    manifest = cargarManifest(salida / "manifest.csv")
    assert manifest.filas == json.loads(primero["manifest.json"])
    assert len(manifest.filas) == 84
    assert list(manifest.filas[0]) == list(CAMPOS_MANIFEST)
    assert [r["relative_path"] for r in manifest.filas] == sorted(r["relative_path"] for r in manifest.filas)
    for fila in manifest.filas:
        ruta = sintetico / fila["relative_path"]
        assert "\\" not in fila["relative_path"]
        assert interpretarNombre(ruta.name)["index"] == fila["index"]
        with Image.open(ruta) as imagen:
            assert imagen.size == (fila["width"], fila["height"])
        datos = ruta.read_bytes()
        assert (len(datos), sha256(datos).hexdigest()) == (fila["file_size_bytes"], fila["sha256"])
    assert comprobarAcompanantes(manifest) == []
    for nombre in NOMBRES[:2]:
        assert primero[nombre + ".sha256"].decode().split() == [sha256(primero[nombre]).hexdigest(), nombre]
    ruta = crearImagen(sintetico, "train", 100, "no")
    assert generarManifest(sintetico, salida) == []
    copia, = (salida / "copias_manifest").iterdir()
    assert {n: (copia / n).read_bytes() for n in NOMBRES} == primero
    assert ruta.is_file()


def test_manifest_incidentes_y_adjunto(tmp_path):
    raiz = crearEstructura(tmp_path / "brisc2025")
    corrupta = raiz / "train/glioma/brisc2025_train_00001_gl_ax_t1.jpg"
    corrupta.write_bytes(b"")
    (corrupta.parent / "ilegal.jpg").write_bytes(b"JPEG incorrecto")
    salida = tmp_path / "manifest"
    problemas = generarManifest(raiz, salida)
    assert any("Nombre BRISC inválido" in p for p in problemas)
    assert any("imagen ilegible" in p for p in problemas)
    manifest = cargarManifest(salida / "manifest.csv")
    assert comprobarAcompanantes(manifest) == []
    fila = manifest.filas[0]
    assert fila["width"] is None and fila["file_size_bytes"] == 0
    assert manifest.estados[0]["width"] == "ausente"
    assert manifest.estados[0]["file_size_bytes"] == "invalido"
    with pytest.raises(ValueError, match="durante esta ejecución"):
        cargarManifest(salida / "manifest.csv", "0" * 64)
    (salida / "manifest.json").write_text("[]", encoding="utf-8")
    assert {i[1] for i in comprobarAcompanantes(manifest)} == {"firma_incorrecta", "manifest_json_distinto"}
    with pytest.raises(ValueError, match="Nombre BRISC inválido"):
        interpretarNombre("brisc2025_train_00001_nt_ax_t1.jpg")


def test_auditoria_casos_y_grupos(tmp_path):
    raiz = crearEstructura(tmp_path / "brisc2025")
    valida = crearImagen(raiz, "train", 1)
    for i, valor in enumerate((0, 255, 80), start=2):
        crearImagen(raiz, "train", i, pixeles=np.full((24, 21), valor, dtype=np.uint8))
    oscura = np.full((24, 24), 2, dtype=np.uint8)
    oscura[:, 8:] = 4
    ruta_oscura = crearImagen(raiz, "train", 5, pixeles=oscura)
    Image.fromarray(oscura).save(ruta_oscura, format="JPEG", quality=100)
    copia_train = crearImagen(raiz, "train", 6, "pi", "co")
    copia_test = crearImagen(raiz, "test", 1)
    otra_test = crearImagen(raiz, "test", 2)
    for copia in (copia_train, copia_test, otra_test):
        copia.write_bytes(valida.read_bytes())
    corrupta = crearImagen(raiz, "train", 7)
    corrupta.write_bytes(corrupta.read_bytes()[:120])
    ausente = crearImagen(raiz, "train", 8)
    salida = tmp_path / "manifest"
    generarManifest(raiz, salida)
    ausente.unlink()
    inesperada = crearImagen(raiz, "test", 3)
    (raiz / "train/inesperado").mkdir()
    (raiz / "test" / "README.txt").write_text("archivo adicional")
    manifest = cargarManifest(salida / "manifest.csv")
    auditoria = auditarDataset(raiz, manifest)
    codigos = {(i["codigo"], i["severidad"]) for i in auditoria.incidencias}
    assert {
        ("imagen_negra", "error"), ("imagen_blanca", "error"), ("intensidad_constante", "error"),
        ("imagen_casi_negra", "aviso"), ("contraste_muy_bajo", "aviso"), ("imagen_ilegible", "error"),
        ("imagen_inexistente", "error"), ("imagen_no_registrada", "error"), ("directorio_inesperado", "error"),
        ("archivo_inesperado", "error"), ("metadato_ausente", "error"),
    } <= codigos
    assert len(auditoria.duplicados) == 1
    grupo = auditoria.duplicados[0]
    assert grupo["tipos"] == ["intra_train", "intra_test", "entre_splits", "conflicto_diagnostico", "conflicto_plano"]
    assert {r["relative_path"] for r in grupo["imagenes"]} == {
        p.relative_to(raiz).as_posix() for p in (valida, copia_train, copia_test, otra_test)
    }
    assert auditoria.estadisticas_duplicados["copias_redundantes"] == 3
    assert auditoria.estadisticas_duplicados["imagenes_por_split"] == {"train": 2, "test": 2, "desconocido": 0}
    assert auditoria.estadisticas_duplicados["imagenes_compartidas_por_split"] == {"train": 2, "test": 2}
    assert inesperada.is_file()
    resumen = resumirAuditoria(auditoria, manifest)
    assert resumen["estado_calidad"] == "no_apto"
    assert resumen["incidencias_totales"] > resumen["imagenes_afectadas"]
    assert all(c["relative_path"].startswith("train/") for grupo in resumen["ejemplos_train"].values() for c in grupo)


def test_manifiesto_metadatos_inconsistentes(tmp_path):
    raiz = crearEstructura(tmp_path / "brisc2025")
    crearImagen(raiz, "train", 1)
    crearImagen(raiz, "train", 2, "pi", "co")
    salida = tmp_path / "manifest"
    generarManifest(raiz, salida)
    csv_path = salida / "manifest.csv"
    m = cargarManifest(csv_path)
    filas = m.filas
    filas[0]["width"] = "n/a"
    filas[0]["plane_code"] = "co"
    filas[1]["relative_path"] = "../fuera.jpg"
    filas.append(filas[0].copy())
    with csv_path.open("w", encoding="utf8", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=CAMPOS_MANIFEST)
        escritor.writeheader()
        escritor.writerows(filas)
    m = cargarManifest(csv_path)
    assert [m.estados[0][c] for c in ("width", "plane_code", "relative_path", "index")] == ["invalido"] * 4
    auditoria = auditarDataset(raiz, m)
    assert "ruta_duplicada" in {i["codigo"] for i in auditoria.incidencias}
    assert "firma_incorrecta" in {i["codigo"] for i in auditoria.incidencias}
    with pytest.raises(ValueError, match="Identidad de train inválida"):
        m.train()


def test_estadisticas_denominadores_y_geometria(tmp_path):
    raiz = crearEstructura(tmp_path / "brisc2025")
    crearImagen(raiz, "train", 1, "gl", "ax", tamano=(512, 512))
    crearImagen(raiz, "train", 2, "gl", "co", tamano=(369, 369))
    crearImagen(raiz, "train", 3, "no", "ax", tamano=(216, 369))
    crearImagen(raiz, "test", 1, "gl", "ax", tamano=(512, 512))
    crearImagen(raiz, "test", 2, "gl", "co", tamano=(512, 512))
    salida = tmp_path / "manifest"
    generarManifest(raiz, salida)
    docs, filas = calcularEstadisticas(cargarManifest(salida / "manifest.csv"))
    assert geometria({"width": 216, "height": 369})["proporcion"] == "24:41"
    assert docs["estadisticas_generales"]["grupos"][0]["n_resoluciones"] == 3
    assert docs["estadisticas_proporciones"]["grupos"][0]["proporciones"][0] == {"valor": "1:1", "n": 4, "porcentaje": 80}
    assert docs["estadisticas_resoluciones"]["grupos"][0]["resoluciones"][0]["valor"] == "512×512"
    categor = docs["estratificacion"]["niveles"]["diagnostico"]
    assert categor["denominadores"] == {"train": 3, "test": 2}
    gl = categor["categorias"][0]
    assert gl["diferencia_pp_test_menos_train"] == pytest.approx(100 / 3)
    assert categor["distancia_variacion_total"] == pytest.approx(1 / 3)
    joint = docs["distribuciones_diagnosticos_planos"]["por_split"]["train"]
    assert joint["diagnosticos_dentro_de_plano"]["ax"]["categorias"][0]["porcentaje"] == 50
    assert joint["diagnosticos_dentro_de_plano"]["sa"]["categorias"][0]["porcentaje"] is None
    assert joint["ratio_mayoritaria_minoritaria"] == 2
    assert len(filas) == 5


def test_caracteristicas_y_filtro_train(sintetico, tmp_path, monkeypatch):
    imagen = Image.fromarray(np.tile([0, 255], (20, 10)).astype(np.uint8))
    r = calcularCaracteristicas(imagen)
    assert (r["intensidad_media"], r["intensidad_mediana"], r["entropia"]) == (127.5, 127.5, 1)
    assert r["contraste_p05_p95"] == 255 and r["region_media"] == 255
    assert r["fraccion_negra"] == r["fraccion_oscura"] == r["fraccion_blanca"] == 0.5
    assert r["glcm_energia"] > 0
    oscura = calcularCaracteristicas(Image.new("L", (16, 8), 0))
    assert oscura["region_media"] is oscura["region_desviacion"] is oscura["region_entropia"] is None
    assert oscura["glcm_correlacion"] is None and oscura["densidad_contornos"] == 0
    assert oscura["glcm_contraste"] == 0 and oscura["glcm_homogeneidad"] == 1

    salida = tmp_path / "manifest"
    generarManifest(sintetico, salida)
    manifest = cargarManifest(salida / "manifest.csv")
    leer = Path.read_bytes

    def solo_train(ruta):
        assert "test" not in ruta.relative_to(sintetico).parts
        return leer(ruta)

    with monkeypatch.context() as contexto:
        contexto.setattr(Path, "read_bytes", solo_train)
        filas, incidencias = extraerTrain(sintetico, manifest.train())
        assert len(filas) == 72 and not incidencias
        with pytest.raises(ValueError, match="solo acepta imágenes de train"):
            extraerTrain(sintetico, manifest.filas)


def test_asociaciones_y_no_calculables():
    t = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 4, 6, np.nan], "k": [1, 1, 1, 1]})
    r = correlacionesNumericas(t)
    assert r["pearson"][0][1] == pytest.approx(1)
    assert r["spearman"][0][1] == pytest.approx(1)
    assert r["n_validos"][0][1] == 3 and r["pearson"][2][0] is None
    t = pd.DataFrame({"clase": ["a", "a", "b", "b"], "plano": [1, 1, 2, 2], "valor": [0, 0, 4, 4]})
    medida = asociacionCategorica(t, "clase", "plano")
    assert medida["v_cramer_corregida"] == pytest.approx(1)
    assert medida["p_columna_dada_fila"] == [[1, 0], [0, 1]]
    assert medida["p_fila_dada_columna"] == [[1, 0], [0, 1]]
    assert medida["soporte_columnas"] == [2, 2] and medida["advertencia"]
    assert asociacionCategorica(t.iloc[:2], "clase", "plano")["v_cramer_corregida"] is None
    assert asociarNumericas(t, "clase", ("a", "b"), ("valor",))["valor"]["eta_cuadrado"] == pytest.approx(1)


def test_procedencia_y_cobertura_caracteristicas(tmp_path):
    raiz = crearEstructura(tmp_path / "brisc2025")
    ruta = crearImagen(raiz, "train", 1)
    salida = tmp_path / "manifest"
    generarManifest(raiz, salida)
    manifest = cargarManifest(salida / "manifest.csv")
    fichero = tmp_path / "caracteristicas.csv"
    origen = {"sha256_manifest": manifest.sha256, "sha256_dataset": "dato"}
    correcta = {"relative_path": ruta.relative_to(raiz).as_posix(), **dict.fromkeys(CARACTERISTICAS, 10)}
    pd.DataFrame([correcta]).to_csv(fichero, index=False)

    def artefacto():
        return Artefacto(tipo="csv", ruta=fichero, metadata={
            **origen, "sha256": sha256(fichero.read_bytes()).hexdigest(),
            "version_caracteristicas": VERSION_CARACTERISTICAS, "split": "train",
        })

    publicado = artefacto()
    assert len(unirCaracteristicas(manifest.train(), publicado, origen)) == 1
    with pytest.raises(ValueError, match="sha256_manifest"):
        unirCaracteristicas(manifest.train(), publicado, origen | {"sha256_manifest": "distinto"})
    pd.DataFrame([correcta, correcta]).to_csv(fichero, index=False)
    with pytest.raises(ValueError, match="SHA-256 del CSV"):
        unirCaracteristicas(manifest.train(), publicado, origen)
    with pytest.raises(ValueError, match="rutas ausentes o repetidas"):
        unirCaracteristicas(manifest.train(), artefacto(), origen)
    pd.DataFrame([correcta | {"relative_path": "test/glioma/otra.jpg"}]).to_csv(fichero, index=False)
    with pytest.raises(ValueError, match="Cobertura visual incompatible"):
        unirCaracteristicas(manifest.train(), artefacto(), origen)


def test_validacion_folds_y_reproducibilidad(sintetico, tmp_path):
    salida = tmp_path / "manifest"
    generarManifest(sintetico, salida)
    manifest = cargarManifest(salida / "manifest.csv")
    train = manifest.train()
    hashes = {f["relative_path"]: f["sha256"] for f in manifest.filas}
    folds = generarFolds(train, 5, 19)
    assert folds == generarFolds(train[::-1], 5, 19)
    assert folds != generarFolds(train, 5, 20)
    assert all(validarFoldsBRISC(train, folds, hashes, 5).values())
    assert len(folds) == 72 and all(r.startswith("train/") for r in folds)
    r1 = next(r for r in folds if folds[r] == 0)
    r2 = next(r for r in folds if folds[r] == 1)
    test = next(r for r in hashes if r.startswith("test/"))
    with pytest.raises(ErrorIntegridadParticiones, match="distintos folds"):
        validarFoldsBRISC(train, folds, hashes | {r1: hashes[r2]}, 5)
    with pytest.raises(ErrorIntegridadParticiones, match="idéntico en train y test"):
        validarFoldsBRISC(train, folds, hashes | {test: hashes[r1]}, 5)
    with pytest.raises(ErrorIntegridadParticiones, match="Soporte insuficiente"):
        generarFolds(train, 7, 19)


def test_resumen_agrupa_splits_desconocidos(tmp_path):
    ruta = tmp_path / "manifest.csv"
    con_split = dict.fromkeys(CAMPOS_MANIFEST)
    with ruta.open("w", encoding="utf-8", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=CAMPOS_MANIFEST)
        escritor.writeheader()
        escritor.writerows(con_split | fila for fila in (
            {"split": "train"},
            {"split": "test"},
            {"split": "validacion"},
            {"split": None},
            {"split": "test", "relative_path": "train/glioma/brisc2025_train_00001_gl_ax_t1.jpg"},
        ))
    manifest = cargarManifest(ruta)
    assert manifest.filas[2]["split"] == "validacion"
    resultado = resumirAuditoria(AuditoriaBRISC([], [], [], {}), manifest)
    por_split = resultado["metadatos_por_split"]
    assert por_split["train"]["split"]["valido"]["n"] == por_split["test"]["split"]["valido"]["n"] == 1
    assert por_split["desconocido"]["split"]["invalido"]["n"] == 2
    assert por_split["desconocido"]["split"]["ausente"]["n"] == 1
    assert sum(sum(estado["n"] for estado in grupo["split"].values()) for grupo in por_split.values()) == 5

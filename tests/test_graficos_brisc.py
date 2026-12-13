"""Comprueba figuras aisladas con datos ficticios, sin ejecutar experimentos."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

from src.experimentos.analisis_BD import auditoria_calidad, estadisticas_bd
from src.utils.utils_brisc import CAMPOS_MANIFEST, ManifestBRISC


def test_figuras_eda_aisladas(tmp_path, monkeypatch):
    guardadas = {}
    guardar = estadisticas_bd.guardarFigura

    def registrar(figura, contexto, nombre, formato):
        guardadas[nombre] = figura
        guardar(figura, contexto, nombre, formato)

    monkeypatch.setattr(estadisticas_bd, "guardarFigura", registrar)
    monkeypatch.setattr(auditoria_calidad, "guardarFigura", registrar)
    contexto = SimpleNamespace(directorio=tmp_path, mostrar_imagenes=False)
    filas = [
        {"split": "train", "tumor_label": "glioma", "width": 100, "height": 100},
        {"split": "train", "tumor_label": "glioma", "width": 75, "height": 100},
        {"split": "train", "tumor_label": "glioma", "width": 200, "height": 100},
        {"split": "train", "tumor_label": "glioma", "width": 100, "height": 100},
        {"split": "test", "tumor_label": "glioma", "width": 1000, "height": 100},
    ]
    filas = [dict.fromkeys(CAMPOS_MANIFEST) | fila for fila in filas]
    estados = [dict.fromkeys(CAMPOS_MANIFEST, "valido") for fila in filas]
    manifest = ManifestBRISC(Path("manifest.csv"), "", filas, estados, [])
    documentos, filas = estadisticas_bd.calcularEstadisticas(manifest)
    train = [r for r in filas if r["split"] == "train"]
    estadisticas_bd._graficarTargetTrain(
        documentos["distribuciones_diagnosticos_planos"]["por_split"]["train"], contexto, "png",
    )
    estadisticas_bd._graficarAspectRatio(train, contexto, "png")
    estadisticas_bd._graficarOrientacionTrain(documentos["estadisticas_proporciones"]["grupos"], contexto, "png")
    estadisticas_bd._graficarGeometria(filas, contexto, "png")
    campos = documentos["completitud_metadatos"]["grupos"][0]["campos"]
    estadisticas_bd._graficarCompletitud(campos, contexto, "png")
    auditoria_calidad._graficarMetadatos(campos, contexto, "svg")

    ax_target = guardadas["distribucion_target_train"].axes[0]
    assert [t.get_text() for t in ax_target.texts] == ["4 · 100.00 %", "0 · 0.00 %", "0 · 0.00 %", "0 · 0.00 %"]
    ejes = guardadas["aspect_ratio_train"].axes
    assert [sum(p.get_height() for p in ax.patches) for ax in ejes] == [100, 50]
    assert ejes[0].get_xlim() == ejes[1].get_xlim()
    assert ejes[0].get_xlim()[1] == 2
    ax_orientacion, tabla = guardadas["orientacion_geometrica_por_diagnostico_train"].axes
    assert sum(barras[0].get_width() for barras in ax_orientacion.containers) == 100
    assert [t.get_text() for t in tabla.texts[::4]] == ["50.0 %", "25.0 %", "25.0 %"]
    ax_resolucion = guardadas["resolucion_por_split_y_diagnostico"].axes[0]
    assert {"2\n50.0 %", "1\n25.0 %", "1\n100.0 %"} <= {t.get_text() for t in ax_resolucion.texts}
    assert "13 atributos" in guardadas["metadatos_ausentes_invalidos"].axes[0].texts[0].get_text()
    assert "100 % válidos" in guardadas["completitud_metadatos"].axes[0].get_title()

    campos["width"]["valido"].update(n=3, porcentaje=60)
    campos["width"]["ausente"].update(n=1, porcentaje=20)
    campos["width"]["invalido"].update(n=1, porcentaje=20)
    auditoria_calidad._graficarMetadatos(campos, contexto, "png")
    estadisticas_bd._graficarCompletitud(campos, contexto, "png")
    ax = guardadas["metadatos_ausentes_invalidos"].axes[0]
    assert ax.get_xlim()[0] == 0
    assert {t.get_text() for t in ax.get_legend().get_texts()} == {"Ausentes", "Inválidos"}
    ax = guardadas["completitud_metadatos"].axes[0]
    posicion = list(campos).index("width")
    assert [serie[posicion].get_width() for serie in ax.containers] == [60, 20, 20]
    assert list((tmp_path / "graficos").glob("*.png"))
    assert (tmp_path / "graficos/metadatos_ausentes_invalidos.svg").is_file()



def test_estado_calidad_anota_recuentos_muy_desiguales(tmp_path, monkeypatch):
    guardadas = {}

    def registrar(figura, contexto, nombre, formato):
        guardadas[nombre] = figura
        estadisticas_bd.guardarFigura(figura, contexto, nombre, formato)

    monkeypatch.setattr(auditoria_calidad, "guardarFigura", registrar)
    contexto = SimpleNamespace(directorio=tmp_path, mostrar_imagenes=False)
    resumen = {
        "incidencias_por_codigo": {"archivo_inexistente": 1},
        "imagenes_por_estado": {"valida": 5999, "revision": 0, "invalida": 1},
        "afectadas_por_split": {"train": 1, "test": 0, "desconocido": 0},
        "afectadas_por_diagnostico": dict.fromkeys(("glioma", "meningioma", "no_tumor", "pituitary", "desconocido"), 0),
        "duplicados": {"grupos_por_tipo": {"intra_train": 0}},
        "metadatos": {},
    }
    auditoria_calidad._graficar(resumen, contexto, "png")
    ax = guardadas["incidencias_y_estado"].axes[1]
    assert [t.get_text() for t in ax.texts] == ["5,999 · 99.98 %", "0 · 0.00 %", "1 · 0.02 %"]
    assert ax.get_xlim()[0] == 0

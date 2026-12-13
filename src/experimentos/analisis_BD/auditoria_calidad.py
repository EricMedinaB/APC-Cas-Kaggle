"""Audita estructura, metadatos, contenido básico y duplicados exactos de BRISC."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from models.mod_resultados import ResultadosAuditoriaCalidad
from src.experimentos.analisis_BD.resultados_eda import (
    COLORES_DIAGNOSTICO, COLORES_SPLIT, barras, completitud, guardarFigura,
    manifestContexto, procedencia, publicarArtefactos, salidasPrevistas,
)
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.auditoria_brisc import (
    COLUMNAS_INCIDENCIAS, COLUMNAS_INVENTARIO, POLITICA_CALIDAD, AuditoriaBRISC, auditarDataset,
)
from src.utils.utils_brisc import CAMPOS_MANIFEST, DIAGNOSTICOS, SPLITS, ManifestBRISC

CSV = ("inventario_auditado", "incidencias_calidad")
JSON = ("duplicados_exactos", "resumen_auditoria")


def resumirAuditoria(auditoria: AuditoriaBRISC, manifest: ManifestBRISC) -> dict:
    incidencias = auditoria.incidencias
    por_estado = Counter(imagen["estado_calidad"] for imagen in auditoria.inventario)
    afectadas = [imagen for imagen in auditoria.inventario if imagen["incidencias"]]
    ejemplos = {}
    inventario = {imagen["relative_path"]: imagen for imagen in auditoria.inventario}
    for incidencia in incidencias:
        ruta = incidencia["relative_path"]
        imagen = inventario.get(ruta)
        if imagen is None or imagen["split"] != "train":
            continue
        codigo = incidencia["codigo"]
        candidatos = ejemplos.setdefault(codigo, [])
        if len(candidatos) < 2 and all(ruta != caso["relative_path"] for caso in candidatos):
            candidatos.append({
                **{campo: imagen[campo] for campo in ("relative_path", "tumor_label", "plane_code", "width", "height", "legible")},
                "motivo": incidencia["detalle"],
            })

    estados = manifest.estados
    por_split = {
        split: completitud([estado for fila, estado in zip(manifest.filas, estados, strict=True)
                             if fila["split"] == split], CAMPOS_MANIFEST)
        for split in (*SPLITS, None)
    }
    return {
        "estado_calidad": "no_apto" if any(i["severidad"] == "error" for i in incidencias)
                          else "requiere_revision" if incidencias else "apto",
        "total_inventario": len(inventario), "imagenes_legibles": sum(i["legible"] for i in inventario.values()),
        "incidencias_totales": len(incidencias), "imagenes_afectadas": len(afectadas),
        "incidencias_por_codigo": dict(Counter(i["codigo"] for i in incidencias)),
        "incidencias_por_categoria": dict(Counter(i["categoria"] for i in incidencias)),
        "incidencias_por_severidad": dict(Counter(i["severidad"] for i in incidencias)),
        "imagenes_por_estado": {e: por_estado[e] for e in ("valida", "revision", "invalida")},
        "afectadas_por_split": {s: sum(i["split"] == s for i in afectadas) for s in (*SPLITS, "desconocido")},
        "afectadas_por_diagnostico": {
            d: sum(i["tumor_label"] == d for i in afectadas) for d in DIAGNOSTICOS
        } | {"desconocido": sum(i["tumor_label"] is None for i in afectadas)},
        "metadatos": completitud(estados, CAMPOS_MANIFEST),
        "metadatos_por_split": {s or "desconocido": datos for s, datos in por_split.items()},
        "duplicados": auditoria.estadisticas_duplicados, "politica_contenido": POLITICA_CALIDAD,
        "comprobaciones": ["estructura física", "correspondencia del inventario con el CSV",
                           "adjuntos y firmas disponibles", "decodificación JPEG", "contenido básico", "SHA-256 exacto"],
        "ejemplos_train": ejemplos,
        "limitacion": "SHA-256 detecta archivos idénticos. BRISC carece de identificadores de paciente.",
    }


def _graficar(resumen: dict, contexto: ContextoExperimento, formato: str) -> None:
    figura, (ax, estados) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    cuentas = Counter(resumen["incidencias_por_codigo"])
    top = cuentas.most_common(12)
    if len(cuentas) > len(top):
        top.append(("otros códigos", sum(cuentas.values()) - sum(n for _, n in top)))
    barras(ax, [codigo.replace("_", " ") for codigo, _ in top], [n for _, n in top],
           "Incidencias registradas", "Incidencias")
    datos = resumen["imagenes_por_estado"]
    barras(estados, datos, datos.values(), "Estado por imagen",
           colores=["#2c886a", "#d59739", "#ac4f4f"])
    guardarFigura(figura, contexto, "incidencias_y_estado", formato)

    figura, ejes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    datos = resumen["afectadas_por_split"]
    barras(ejes[0], datos, datos.values(), "Afectadas por split",
           colores=[COLORES_SPLIT.get(s, "#727777") for s in datos])
    datos = {d: resumen["afectadas_por_diagnostico"][d] for d in (*DIAGNOSTICOS, "desconocido")}
    barras(ejes[1], datos, datos.values(), "Afectadas por diagnóstico",
           colores=[COLORES_DIAGNOSTICO.get(d, "#727777") for d in datos])
    datos = resumen["duplicados"]["grupos_por_tipo"]
    barras(ejes[2], [d.replace("_", " ") for d in datos], datos.values(), "Duplicados exactos", "Grupos")
    guardarFigura(figura, contexto, "imagenes_afectadas_y_duplicados", formato)

    figura, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    datos = resumen["metadatos"]
    ausentes = [v["ausente"]["n"] for v in datos.values()]
    invalidos = [v["invalido"]["n"] for v in datos.values()]
    barras(ax, datos, ausentes, "Metadatos ausentes o inválidos", "Valores", "#b27731")
    ax.barh(list(datos), invalidos, left=ausentes, color="#a34548", label="Inválidos")
    ax.containers[0].set_label("Ausentes")
    ax.legend()
    guardarFigura(figura, contexto, "metadatos_ausentes_invalidos", formato)


class ExperimentoAuditoriaCalidad(ExperimentoBase):
    def obtenerSalidasPrevistas(self):
        return salidasPrevistas(csv=CSV, json=JSON)

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosAuditoriaCalidad:
        inicio = perf_counter()
        manifest = manifestContexto(contexto)
        auditoria = auditarDataset(contexto.ruta_dataset, manifest)
        origen = procedencia(contexto, manifest)
        resumen = resumirAuditoria(auditoria, manifest)
        _graficar(resumen, contexto, self.parametros.formato_graficos)
        artefactos = publicarArtefactos(
            Path(contexto.directorio), origen,
            tablas={
                CSV[0]: pd.DataFrame(auditoria.inventario, columns=COLUMNAS_INVENTARIO, dtype=object),
                CSV[1]: pd.DataFrame(auditoria.incidencias, columns=COLUMNAS_INCIDENCIAS),
            },
            documentos={
                JSON[0]: {"grupos": auditoria.duplicados},
                JSON[1]: {**resumen, "procedencia": origen},
            },
        )
        return ResultadosAuditoriaCalidad(duracion=perf_counter() - inicio, artefactos=artefactos)

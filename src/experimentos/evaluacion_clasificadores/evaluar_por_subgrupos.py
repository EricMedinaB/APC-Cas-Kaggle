"""Describe las predicciones de test según los metadatos originales."""

from pathlib import Path
from time import perf_counter

from models.mod_experimentos import PREDICCIONES_TEST_BRISC
from models.mod_resultados import ResultadosEvaluarPorSubgrupos
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.datos_entrenamiento_brisc import publicar, salidas, validarTipos
from src.utils.graficos_subgrupos_brisc import graficarSubgrupos
from src.utils.predicciones_brisc import MODELOS, cargarPrediccionesTest, cargarTest
from src.utils.resultados_evaluacion_brisc import (
    analizarSubgrupos, filaGlobal, publicarTablas, soportesSubgrupo, tablaClases, tablaDeteccion,
)

TIPOS = {
    "resumen_subgrupos": "json", "resultados_detallados": "json", "soportes_subgrupos": "csv",
    "metricas_subgrupos": "csv", "metricas_por_clase_subgrupo": "csv", "metricas_deteccion_subgrupos": "csv",
    "graficos": "directorio",
}


class ExperimentoEvaluarPorSubgrupos(ExperimentoBase):
    def validarTiposEntradas(self, tipos):
        validarTipos(self.parametros.tiposEntradas(), tipos)

    def obtenerSalidasPrevistas(self):
        return salidas(TIPOS)

    def ejecutar(self, contexto):
        inicio = perf_counter()
        base = Path(contexto.directorio)
        datos = cargarTest(contexto)
        predicciones, huella = cargarPrediccionesTest(contexto.entradas[PREDICCIONES_TEST_BRISC], datos)
        origen = {**datos.origen, "split": "test", "sha256_predicciones": huella,
                  "sha256_asignaciones": predicciones[MODELOS[0]].metadata["sha256_asignaciones"]}
        resultados = analizarSubgrupos(datos, predicciones)
        soportes, filas, clases, deteccion = [], [], [], []
        for familia, grupos in resultados.items():
            for grupo, metricas in grupos.items():
                identidad = {"familia": familia, "grupo": grupo}
                soportes.append({**identidad, **soportesSubgrupo(metricas[MODELOS[0]]["soporte"])})
                for modelo, m in metricas.items():
                    id_modelo = {**identidad, "modelo": modelo}
                    filas.append(filaGlobal(m, id_modelo))
                    clases.extend(tablaClases(m, id_modelo))
                    deteccion.extend(tablaDeteccion(m, id_modelo))
        artefactos = publicarTablas(base, origen, tablas={
            "soportes_subgrupos": soportes, "metricas_subgrupos": filas,
            "metricas_por_clase_subgrupo": clases, "metricas_deteccion_subgrupos": deteccion,
        }, documentos={
            "resultados_detallados": {"procedencia": origen, "familias": resultados},
            "resumen_subgrupos": {"procedencia": origen, "n_test": len(datos.rutas), "soportes": soportes,
                                  "avisos_descriptivos": {"0": "sin soporte", "1–9": "soporte muy reducido",
                                                          "10–29": "soporte reducido"},
                                  "limitaciones": ["BMC de cuatro clases indefinida si falta alguna clase real.",
                                                   "Las diferencias entre grupos son descriptivas.",
                                                   "No hay identificadores de pacientes."]},
        })
        graficarSubgrupos(resultados, contexto, "png")
        artefactos["graficos"] = publicar("directorio", base / "graficos", origen)
        return ResultadosEvaluarPorSubgrupos(duracion=perf_counter() - inicio, artefactos=artefactos)

"""Evalúa una vez el modelo definitivo y las dos referencias fijadas."""

from pathlib import Path
from time import perf_counter

from models.mod_experimentos import PREDICCIONES_TEST_BRISC
from models.mod_resultados import ResultadosEvaluarClasificadores
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.datos_entrenamiento_brisc import publicar, salidas, validarTipos
from src.utils.graficos_evaluacion_brisc import graficarEvaluacion
from src.utils.inferencia_brisc import inferirTest
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL, evaluarBRISC, matrizCostes
from src.utils.predicciones_brisc import cargarTest, guardarPrediccionesTest
from src.utils.resultados_evaluacion_brisc import (
    erroresTest, filaGlobal, publicarTablas, sensibilidadTest, tablaClases, tablaDeteccion,
)

TIPOS = {
    PREDICCIONES_TEST_BRISC: "directorio", "graficos": "directorio", "resumen_evaluacion": "json",
    "resultados_detallados": "json", "metricas_globales": "csv", "metricas_por_clase": "csv",
    "metricas_deteccion_tumoral": "csv", "sensibilidad_costes": "csv", "errores_clasificacion": "csv",
    "comparacion_errores": "csv",
}


class ExperimentoEvaluarClasificadores(ExperimentoBase):
    def validarTiposEntradas(self, tipos):
        validarTipos(self.parametros.tiposEntradas(), tipos)

    def obtenerSalidasPrevistas(self):
        return salidas(TIPOS)

    def ejecutar(self, contexto):
        inicio = perf_counter()
        base = Path(contexto.directorio)
        datos = cargarTest(contexto)
        predicciones = inferirTest(contexto, datos, self.parametros)
        seleccion = predicciones["modelo_final"].metadata["configuracion"]
        origen = {**datos.origen, "split": "test",
                  "sha256_asignaciones": predicciones["modelo_final"].metadata["sha256_asignaciones"]}
        raiz = base / PREDICCIONES_TEST_BRISC
        metricas = {}
        for modelo, p in predicciones.items():
            guardarPrediccionesTest(raiz / f"{modelo}.npz", modelo, datos, p)
            metricas[modelo] = evaluarBRISC(datos.reales, p.predichas, p.probabilidades, evaluacion_final=True)
        salida_pred = publicar("directorio", raiz, origen)
        origen["sha256_predicciones"] = salida_pred.metadata["sha256"]

        sensibilidad = sensibilidadTest(metricas)
        tabla, errores, transiciones = erroresTest(datos, predicciones, metricas)
        globales = [filaGlobal(m, {"modelo": clave}) for clave, m in metricas.items()]
        artefactos = publicarTablas(base, origen, tablas={
            "metricas_globales": globales,
            "metricas_por_clase": [r for clave, m in metricas.items() for r in tablaClases(m, {"modelo": clave})],
            "metricas_deteccion_tumoral": [r for clave, m in metricas.items() for r in tablaDeteccion(m, {"modelo": clave})],
            "sensibilidad_costes": sensibilidad, "errores_clasificacion": tabla, "comparacion_errores": transiciones,
        }, documentos={
            "resultados_detallados": {"procedencia": origen, "modelos": metricas, "errores": errores,
                                      "matriz_costes": matrizCostes().tolist()},
            "resumen_evaluacion": {"procedencia": origen, "metrica_principal": BMC, "coste_principal": COSTE_PRINCIPAL,
                                  "id_configuracion": seleccion["id_configuracion"],
                                  "n_test": len(datos.rutas), "modelos": globales,
                                  "protocolo": "Evaluación descriptiva de modelos fijados antes de test."},
        })
        graficarEvaluacion(datos, metricas, sensibilidad, tabla, errores, transiciones, contexto,
                           "png", seleccion)
        return ResultadosEvaluarClasificadores(duracion=perf_counter() - inicio, artefactos={
            **artefactos, PREDICCIONES_TEST_BRISC: salida_pred, "graficos": publicar("directorio", base / "graficos", origen),
        })

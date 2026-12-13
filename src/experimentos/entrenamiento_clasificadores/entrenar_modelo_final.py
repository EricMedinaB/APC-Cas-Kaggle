"""Reajusta sobre todo train la cabeza seleccionada por validación cruzada."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from models.mod_entrenamiento_brisc import ConfiguracionGanadoraBRISC
from models.mod_experimentos import GANADORA_BRISC
from models.mod_resultados import ResultadosEntrenarModeloFinal
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.ajuste_brisc import ajustarCabeza, publicarCheckpointBRISC
from src.utils.archivos import guardarCSV, guardarDatosJSON
from src.utils.datos_entrenamiento_brisc import cargarTrain, leerArtefacto, publicar, salidas, validarTipos
from src.utils.graficos_entrenamiento_brisc import graficarAjusteFinal
from src.utils.preprocesamiento_brisc import cargarPreprocesado, embeddingsPreparados
from src.utils.utils_entrenamiento import FORMATO_CHECKPOINT_BRISC, crearBackbone, seleccionarDispositivo

TIPOS = {
    "modelo_final": "pt", "configuracion_modelo_final": "json", "historial_entrenamiento": "csv",
    "resumen_entrenamiento": "json", "graficos": "directorio",
}


def validarSeleccionPreparada(seleccion, coleccion):
    if (seleccion.sha256_preprocesamiento != coleccion.sha256_contrato
            or seleccion.preprocesamiento != coleccion.contrato):
        raise ValueError("El ajuste final necesita exactamente la colección preprocesada usada en la comparación")


class ExperimentoEntrenarModeloFinal(ExperimentoBase):
    def validarTiposEntradas(self, tipos):
        validarTipos(self.parametros.tiposEntradas(), tipos)

    def obtenerSalidasPrevistas(self):
        return salidas(TIPOS)

    def ejecutar(self, contexto):
        inicio = perf_counter()
        semilla = contexto.semilla_efectiva
        if semilla is None:
            raise ValueError("El pipeline debe proporcionar la semilla efectiva")
        train = cargarTrain(contexto, con_folds=False)
        artefacto = contexto.entradas[GANADORA_BRISC]
        cuerpo, huella_seleccion = leerArtefacto(artefacto, "json", train.origen)
        seleccion = ConfiguracionGanadoraBRISC.model_validate_json(cuerpo)
        if artefacto.metadata.get("sha256_asignaciones") != seleccion.preprocesamiento.procedencia.sha256_asignaciones:
            raise ValueError("La configuración ganadora no corresponde a las asignaciones publicadas")
        coleccion = cargarPreprocesado(contexto.entradas, train)
        validarSeleccionPreparada(seleccion, coleccion)
        origen = {**coleccion.contrato.procedencia.model_dump(), "sha256_configuracion_ganadora": huella_seleccion}
        dispositivo = seleccionarDispositivo(self.parametros.dispositivo_calculo)
        backbone, dimension, _ = crearBackbone(
            coleccion.contrato.backbone, dispositivo, identificador_pesos=coleccion.contrato.pesos,
            referencia_pesos=seleccion.pesos.model_dump(),
        )
        try:
            embeddings = embeddingsPreparados(backbone, dimension, coleccion, dispositivo,
                                              seleccion.batch_size_embeddings, self.parametros.num_workers)
        finally:
            del backbone
        cabeza, historial = ajustarCabeza(embeddings, train.etiquetas, seleccion.clasificador,
                                          seleccion.hiperparametros, semilla, dispositivo)
        base = Path(contexto.directorio)
        rutas = {
            "modelo_final": base / "modelo_final.pt", "configuracion_modelo_final": base / "configuracion_modelo_final.json",
            "historial_entrenamiento": base / "historial_entrenamiento.csv",
            "resumen_entrenamiento": base / "resumen_entrenamiento.json", "graficos": base / "graficos",
        }
        publicarCheckpointBRISC(rutas["modelo_final"], cabeza.state_dict(), seleccion, dimension, semilla, None)
        artefactos = {"modelo_final": publicar("pt", rutas["modelo_final"], origen)}
        guardarDatosJSON({
            "version_checkpoint": FORMATO_CHECKPOINT_BRISC, "seleccion": seleccion.model_dump(mode="json"),
            "sha256_checkpoint": artefactos["modelo_final"].metadata["sha256"],
            "dimension_embedding": dimension, "semilla": semilla, "procedencia": origen,
        }, rutas["configuracion_modelo_final"])
        guardarCSV(pd.DataFrame(historial), rutas["historial_entrenamiento"])
        guardarDatosJSON({
            "id_configuracion": seleccion.id_configuracion, "split_ajuste": "train", "n_imagenes": len(train.rutas),
            "semilla": semilla, "perdida_ultima_epoca": historial[-1]["perdida_train"], "procedencia": origen,
        }, rutas["resumen_entrenamiento"])
        graficarAjusteFinal(historial, contexto, seleccion)
        for nombre in rutas:
            if nombre == "modelo_final":
                continue
            artefactos[nombre] = publicar(TIPOS[nombre], rutas[nombre], origen)
        return ResultadosEntrenarModeloFinal(duracion=perf_counter() - inicio, artefactos=artefactos)

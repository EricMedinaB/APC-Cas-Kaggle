"""
Created on 11/11/2026
@author: Eric Medina
"""

from importlib import import_module

from src.experimentos.experimento_base import ExperimentoBase



REGISTRO_EXPERIMENTOS: dict[str, str] = {
    # ============================
    # IMPORTACIÓN DE ARTEFACTOS
    # ============================
    "importar_artefactos":
        "src.experimentos.importar_artefactos:ExperimentoImportarArtefactos",

    # ============================
    # ANÁLISIS DE LA BASE DE DATOS
    # ============================
    "auditoria_calidad":
        "src.experimentos.analisis_BD.auditoria_calidad:ExperimentoAuditoriaCalidad",
    "generar_particiones":
        "src.experimentos.analisis_BD.generar_particiones:ExperimentoGenerarParticiones",
    "estadisticas_bd":
        "src.experimentos.analisis_BD.estadisticas_bd:ExperimentoEstadisticasBD",
    "correlaciones":
        "src.experimentos.analisis_BD.correlaciones:ExperimentoCorrelaciones",
    "extraer_caracteristicas":
        "src.experimentos.analisis_BD.extraer_caracteristicas:ExperimentoExtraerCaracteristicas",

    # ===============================
    # ENTRENAMIENTO DE CLASIFICADORES
    # ===============================
    "preprocesar_imagenes":
        "src.experimentos.entrenamiento_clasificadores.preprocesar_imagenes:ExperimentoPreprocesarImagenes",
    "baselines":
        "src.experimentos.entrenamiento_clasificadores.baselines:ExperimentoBaselines",
    "comparar_modelos_congelados":
        "src.experimentos.entrenamiento_clasificadores.comparar_modelos_congelados:ExperimentoCompararModelosCongelados",
    "entrenar_modelo_final":
        "src.experimentos.entrenamiento_clasificadores.entrenar_modelo_final:ExperimentoEntrenarModeloFinal",
    "comparar_resoluciones":
        "src.experimentos.entrenamiento_clasificadores.comparar_resoluciones:ExperimentoCompararResoluciones",
    "comparar_aumentaciones":
        "src.experimentos.entrenamiento_clasificadores.comparar_aumentaciones:ExperimentoCompararAumentaciones",
    "comparar_ensembles":
        "src.experimentos.entrenamiento_clasificadores.comparar_ensembles:ExperimentoCompararEnsembles",

    # ======================
    # FINE-TUNING DE MODELOS
    # ======================
    "fine_tuning_parcial":
        "src.experimentos.fine_tuning.fine_tuning_parcial:ExperimentoFineTuningParcial",
    "fine_tuning_vpt":
        "src.experimentos.fine_tuning.fine_tuning_vpt:ExperimentoFineTuningVPT",
    "fine_tuning_lora":
        "src.experimentos.fine_tuning.fine_tuning_lora:ExperimentoFineTuningLoRA",

    # ========================
    # EVALUACIÓN DE EMBEDDINGS
    # ========================
    "umap":
        "src.experimentos.evaluacion_embeddings.umap:ExperimentoUMAP",
    "metricas_embeddings":
        "src.experimentos.evaluacion_embeddings.metricas_embeddings:ExperimentoMetricasEmbeddings",
    "evaluar_knn":
        "src.experimentos.evaluacion_embeddings.evaluar_knn:ExperimentoEvaluarKNN",
    "evaluar_kmeans":
        "src.experimentos.evaluacion_embeddings.evaluar_kmeans:ExperimentoEvaluarKMeans",

    # ============================================
    # EVALUACIÓN DEL RENDIMIENTO DE CLASIFICADORES
    # ============================================
    "evaluar_clasificadores":
        "src.experimentos.evaluacion_clasificadores.evaluar_clasificadores:ExperimentoEvaluarClasificadores",
    "evaluar_por_subgrupos":
        "src.experimentos.evaluacion_clasificadores.evaluar_por_subgrupos:ExperimentoEvaluarPorSubgrupos",
    "comparar_modelos_bootstrap":
        "src.experimentos.evaluacion_clasificadores.comparar_modelos_bootstrap:ExperimentoCompararModelosBootstrap",
    "evaluar_pacientes":
        "src.experimentos.evaluacion_clasificadores.evaluar_pacientes:ExperimentoEvaluarPacientes",
    "analizar_errores":
        "src.experimentos.evaluacion_clasificadores.analizar_errores:ExperimentoAnalizarErrores",

    # =============================
    # CALIBRACIÓN DE CLASIFICADORES
    # =============================
    "calibrar_modelos":
        "src.experimentos.calibracion_clasificadores.calibrar_modelos:ExperimentoCalibrarModelos",
    "seleccionar_calibrador":
        "src.experimentos.calibracion_clasificadores.seleccionar_calibrador:ExperimentoSeleccionarCalibrador",

    # =========================
    # EVALUACIÓN DE CALIBRACIÓN
    # =========================
    "evaluar_calibracion":
        "src.experimentos.evaluacion_calibracion.evaluar_calibracion:ExperimentoEvaluarCalibracion",
    "analizar_predicciones_inseguras":
        "src.experimentos.evaluacion_calibracion.analizar_predicciones_inseguras:ExperimentoAnalizarPrediccionesInseguras",
    "incertidumbre_ensemble":
        "src.experimentos.evaluacion_calibracion.incertidumbre_ensemble:ExperimentoIncertidumbreEnsemble",

    # =======================
    # APLICACIÓN DE XAI LOCAL
    # =======================
    "generar_xai_local":
        "src.experimentos.xai_local.generar_xai_local:ExperimentoGenerarXAILocal",

    # =======================
    # EVALUACIÓN DE XAI LOCAL
    # =======================
    "sanity_checks_xai":
        "src.experimentos.evaluacion_xai_local.sanity_checks_xai:ExperimentoSanityChecksXAI",
    "saco":
        "src.experimentos.evaluacion_xai_local.saco:ExperimentoSaCo",
    "fidelidad_xai":
        "src.experimentos.evaluacion_xai_local.fidelidad_xai:ExperimentoFidelidadXAI",
    "estabilidad_xai":
        "src.experimentos.evaluacion_xai_local.estabilidad_xai:ExperimentoEstabilidadXAI",
    "revision_clinica_xai":
        "src.experimentos.evaluacion_xai_local.revision_clinica_xai:ExperimentoRevisionClinicaXAI",

    # ======================
    # ANÁLISIS DE XAI GLOBAL
    # ======================
    "patrones_xai_global":
        "src.experimentos.xai_global.patrones_xai_global:ExperimentoPatronesXAIGlobal",
    "shortcuts_manual":
        "src.experimentos.xai_global.shortcuts_manual:ExperimentoShortcutsManual",
    "ganterfactual":
        "src.experimentos.xai_global.ganterfactual:ExperimentoGANterfactual",

    # =========================================
    # EVALUACIÓN FINAL: TESTS INTERNO Y EXTERNO
    # =========================================
    "reentrenar_modelo_final":
        "src.experimentos.evaluacion_final.reentrenar_modelo_final:ExperimentoReentrenarModeloFinal",
    "estadisticas_test_descriptivas":
        "src.experimentos.evaluacion_final.estadisticas_test_descriptivas:ExperimentoEstadisticasTestDescriptivas",
    "test_interno":
        "src.experimentos.evaluacion_final.test_interno:ExperimentoTestInterno",
    "test_externo":
        "src.experimentos.evaluacion_final.test_externo:ExperimentoTestExterno",
    "evaluacion_subgrupos":
        "src.experimentos.evaluacion_final.evaluacion_subgrupos:ExperimentoEvaluacionSubgrupos",

    # =================================
    # REPRODUCIBILIDAD Y VERIFICACIONES
    # =================================
    "comprobar_entorno":
        "src.experimentos.reproducibilidad.comprobar_entorno:ExperimentoComprobarEntorno",
    "verificar_consistencia_checkpoint":
        "src.experimentos.reproducibilidad.verificar_consistencia_checkpoint:ExperimentoVerificarConsistenciaCheckpoint",
}


def resolverExperimento(tipo: str) -> type[ExperimentoBase]:
    """
    Resuelve dinámicamente la clase asociada a un experimento.

    Args:
        tipo: Identificador del experimento registrado.

    Returns:
        Clase del experimento, derivada de ExperimentoBase.

    Raises:
        ValueError: Si el experimento no está registrado.
        ImportError: Si el módulo o la clase no están disponibles.
        TypeError: Si la clase no hereda de ExperimentoBase.
    """
    ruta = REGISTRO_EXPERIMENTOS.get(tipo)

    if ruta is None:
        raise ValueError(f"Experimento desconocido: {tipo}")

    modulo_nombre, clase_nombre = ruta.split(":", 1)

    try:
        modulo = import_module(modulo_nombre)
        clase = getattr(modulo, clase_nombre)

    except (ImportError, AttributeError) as exc:
        raise ImportError(
            f"El experimento '{tipo}' está registrado, "
            f"pero todavía no tiene una implementación "
            f"disponible: {ruta}"
        ) from exc

    if not isinstance(clase, type) or not issubclass(
        clase, ExperimentoBase
    ):
        raise TypeError(
            f"{ruta} no implementa ExperimentoBase"
        )

    return clase

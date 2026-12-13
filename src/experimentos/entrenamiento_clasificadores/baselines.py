"""Referencias mayoritaria y KNN de píxeles, con folds y métricas comunes de BRISC."""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from models.mod_resultados import ResultadosBaselines
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarDatosJSON
from src.utils.baselines_brisc import LADO_KNN, VECINOS_KNN, crearBaseline, pipelineKNN, vectorKNN
from src.utils.datos_entrenamiento_brisc import cargarTrain, publicar, salidas, validarTipos
from src.utils.graficos_entrenamiento_brisc import graficarCV
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL, evaluarBRISC
from src.utils.preprocesamiento_brisc import abrirOriginal
from src.utils.resultados_cv_brisc import SALIDAS_CV, guardarOOF, publicarCV, rankingBRISC, resumirCV, sensibilidadCostes
from src.utils.utils_brisc import DIAGNOSTICOS, rutaImagen

TIPOS = {**SALIDAS_CV, "mayoritaria": "json", "knn": "joblib", "resumen_baselines": "json", "graficos": "directorio"}


def _validarClases(modelo):
    if list(modelo.classes_) != list(range(len(DIAGNOSTICOS))):
        raise ValueError("El modelo de referencia no tiene las cuatro clases en orden canónico")


def _validarBaseline(tipo, x, datos, base):
    detalles, bloques = [], {}
    identidad = {"id_configuracion": tipo, "backbone": "sin_backbone", "clasificador": tipo}
    for fold in sorted(set(datos.folds.tolist())):
        inicio = perf_counter()
        train, validacion = datos.indices(fold)
        if tipo == "knn" and len(train) < VECINOS_KNN:
            raise ValueError(f"El fold {fold} no contiene {VECINOS_KNN} vecinos de entrenamiento")
        modelo = crearBaseline(tipo).fit(x[train], datos.etiquetas[train])
        _validarClases(modelo)
        probabilidades = modelo.predict_proba(x[validacion])
        metricas = evaluarBRISC(datos.etiquetas[validacion], probabilidades.argmax(axis=1), probabilidades)
        detalles.append({"fold": fold, "estado": "completo", "n_train": len(train), "n_validacion": len(validacion),
                         "metricas": metricas, "segundos": perf_counter() - inicio})
        bloques[fold] = (validacion, probabilidades, None)
    oof = guardarOOF(datos, bloques, identidad, base / "predicciones_oof")
    return {"folds": detalles, "oof": oof, "resumen": resumirCV(identidad, detalles, oof, len(bloques))}


class ExperimentoBaselines(ExperimentoBase):
    def validarTiposEntradas(self, tipos):
        validarTipos(self.parametros.tiposEntradas(), tipos)

    def obtenerSalidasPrevistas(self):
        return salidas(TIPOS)

    def ejecutar(self, contexto):
        inicio = perf_counter()
        datos = cargarTrain(contexto, con_folds=True)
        base = Path(contexto.directorio)
        imagenes = np.stack([
            vectorKNN(abrirOriginal(rutaImagen(contexto.ruta_dataset, fila["relative_path"]), fila["sha256"]))
            for fila in datos.filas
        ])
        entradas = {"mayoritaria": np.zeros((len(datos.rutas), 1)), "knn": imagenes}
        detalles = {tipo: _validarBaseline(tipo, x, datos, base) for tipo, x in entradas.items()}
        ranking = rankingBRISC([d["resumen"] for d in detalles.values()])
        sensibilidad = sensibilidadCostes(ranking, detalles)
        artefactos = publicarCV(base, datos.origen, detalles, ranking, sensibilidad)

        mayoritaria = crearBaseline("mayoritaria").fit(entradas["mayoritaria"], datos.etiquetas)
        knn = crearBaseline("knn").fit(entradas["knn"], datos.etiquetas)
        _validarClases(mayoritaria)
        _validarClases(knn)
        origen = datos.origen
        ruta_mayor = base / "mayoritaria.json"
        guardarDatosJSON({
            "version": 1, "tipo_modelo": "mayoritaria_brisc", "atributo_objetivo": "tumor_label",
            "vocabulario": list(DIAGNOSTICOS), "clase_predicha": DIAGNOSTICOS[int(mayoritaria.classes_[mayoritaria.class_prior_.argmax()])],
            "soporte_por_clase": dict(zip(DIAGNOSTICOS, np.bincount(datos.etiquetas).tolist(), strict=True)),
            "procedencia": origen,
        }, ruta_mayor)
        ruta_knn = base / "knn.joblib"
        joblib.dump({"version": 1, "pipeline": pipelineKNN(knn), "vocabulario": DIAGNOSTICOS,
                     "atributo_objetivo": "tumor_label", "procedencia": origen}, ruta_knn)
        resumen = base / "resumen_baselines.json"
        guardarDatosJSON({
            "procedencia": origen, "metrica_principal": BMC, "penalizacion_principal": COSTE_PRINCIPAL,
            "metodo": {"mayoritaria": "most_frequent", "knn": {"k": VECINOS_KNN, "lado": LADO_KNN,
                       "metrica": "euclidean", "algoritmo": "brute", "ponderacion": "uniform",
                       "preprocesamiento": "EXIF, gris, resize bilineal proporcional, padding de media individual, /255 y aplanado"}},
            "ranking": ranking, "ajuste_definitivo": {"split": "train", "n_imagenes": len(datos.rutas)},
        }, resumen)
        graficarCV(ranking, detalles, sensibilidad, contexto)
        for nombre, ruta in (("mayoritaria", ruta_mayor), ("knn", ruta_knn), ("resumen_baselines", resumen),
                             ("graficos", base / "graficos")):
            artefactos[nombre] = publicar(TIPOS[nombre], ruta, origen)
        return ResultadosBaselines(duracion=perf_counter() - inicio, artefactos=artefactos)

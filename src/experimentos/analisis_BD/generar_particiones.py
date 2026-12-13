"""Genera asignaciones reproducibles de validación cruzada sobre train."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from models.mod_resultados import ResultadosGenerarParticiones
from src.experimentos.analisis_BD.resultados_eda import (
    barras, manifestContexto, procedencia, publicarArtefactos, salidasPrevistas,
)
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.auditoria_brisc import auditarDataset
from src.utils.graficos_brisc import COLORES_DIAGNOSTICO, COLORES_PLANO, guardarFigura, mapaCalor
from src.utils.utils_brisc import DIAGNOSTICOS, ESTRATOS, PLANOS, estrato
from src.utils.validacion_particiones import ErrorIntegridadParticiones, validarFoldsBRISC

CSV = "asignaciones_particiones"
JSON = "resumen_particiones"


def generarFolds(train: list[dict], n_folds: int, semilla: int) -> dict[str, int]:
    orden = sorted(train, key=lambda fila: fila["relative_path"])
    estratos = [estrato(fila) for fila in orden]
    cuentas = Counter(estratos)
    insuficientes = {nombre: cuentas[nombre] for nombre in ESTRATOS if cuentas[nombre] < n_folds}
    if insuficientes:
        detalle = ", ".join(f"{nombre}={n}" for nombre, n in insuficientes.items())
        raise ErrorIntegridadParticiones(f"Cada estrato necesita al menos {n_folds} imágenes. Soporte insuficiente: {detalle}")
    divisor = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semilla)
    asignaciones = {}
    for fold, (_, validacion) in enumerate(divisor.split(np.zeros(len(orden)), estratos)):
        asignaciones.update((orden[i]["relative_path"], fold) for i in validacion)
    return dict(sorted(asignaciones.items()))


def _distribuciones(train: list[dict], asignaciones: dict[str, int], n_folds: int) -> dict:
    def contar(filas):
        return {
            "diagnosticos": dict(Counter(f["tumor_label"] for f in filas)),
            "planos": dict(Counter(f["plane_code"] for f in filas)),
            "estratos": dict(Counter(map(estrato, filas))),
        }
    globales = contar(train)
    folds = []
    for fold in range(n_folds):
        filas = [fila for fila in train if asignaciones[fila["relative_path"]] == fold]
        cuentas = contar(filas)
        delta = {
            clave: {c: 100 * (n / len(filas) - globales[clave][c] / len(train)) for c, n in categorias.items()}
            for clave, categorias in cuentas.items()
        }
        folds.append({"fold": fold, "n_validacion": len(filas), "n_entrenamiento": len(train) - len(filas),
                      **cuentas, "diferencias_pp_respecto_train": delta})
    return {"train": {"n": len(train), **globales}, "folds": folds}


def _graficar(distribuciones, contexto, formato):
    folds = distribuciones["folds"]
    etiquetas = [f"Fold {f['fold']}" for f in folds]
    figura, axes = plt.subplots(1, 3, figsize=(13, max(4.5, len(folds) * 0.26 + 2.5)), layout="constrained")
    barras(axes[0], etiquetas, [f["n_validacion"] for f in folds], "Tamaño de validación")
    for ax, campo, colores in zip(axes[1:], ("diagnosticos", "planos"), (COLORES_DIAGNOSTICO, COLORES_PLANO), strict=True):
        izquierda = np.zeros(len(folds))
        for categoria, color in colores.items():
            valores = np.array([100 * f[campo][categoria] / f["n_validacion"] for f in folds])
            ax.barh(etiquetas, valores, left=izquierda, color=color, label=PLANOS.get(categoria, categoria))
            izquierda += valores
        ax.invert_yaxis()
        ax.set(title=campo.capitalize(), xlabel="% del fold", xlim=(0, 100))
        ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    guardarFigura(figura, contexto, "tamano_y_distribuciones_folds", formato)

    figura, (ax, delta) = plt.subplots(2, 1, figsize=(11, max(7, len(folds) * 0.48 + 4)), layout="constrained")
    categorias = [c.replace("_ax", " · ax").replace("_co", " · co").replace("_sa", " · sa") for c in ESTRATOS]
    porcentajes = [[100 * f["estratos"][c] / f["n_validacion"] for c in ESTRATOS] for f in folds]
    diferencias = [[f["diferencias_pp_respecto_train"]["estratos"][c] for c in ESTRATOS] for f in folds]
    mapaCalor(figura, ax, porcentajes, etiquetas, categorias, "Distribución conjunta en validación",
              vmax=max(max(v) for v in porcentajes), unidad="% del fold")
    escala = max(0.01, np.max(np.abs(diferencias)))
    mapaCalor(figura, delta, diferencias, etiquetas, categorias, "Diferencia respecto a train",
              vmin=-escala, vmax=escala, cmap="RdBu_r", unidad="Puntos porcentuales")
    guardarFigura(figura, contexto, "estratos_y_diferencias_folds", formato)


class ExperimentoGenerarParticiones(ExperimentoBase):
    def obtenerSalidasPrevistas(self):
        return salidasPrevistas(csv=(CSV,), json=(JSON,))

    def ejecutar(self, contexto) -> ResultadosGenerarParticiones:
        inicio = perf_counter()
        manifest = manifestContexto(contexto)
        train = manifest.train()
        auditoria = auditarDataset(contexto.ruta_dataset, manifest, contenido_test=False)
        errores = [i for i in auditoria.incidencias if i["severidad"] == "error" and i["categoria"] != "duplicados"]
        if errores:
            ejemplos = "; ".join(f"{i['ubicacion']}: {i['codigo']}" for i in errores[:5])
            raise ErrorIntegridadParticiones(f"El dataset tiene {len(errores)} incidencias de integridad o calidad. {ejemplos}")
        hashes = {i["relative_path"]: i["sha256"] for i in auditoria.inventario}
        grupos = auditoria.duplicados
        n_folds, semilla = self.parametros.n_folds, contexto.semilla_efectiva
        if semilla is None:
            raise ValueError("El framework no proporcionó la semilla efectiva.")
        compartido = next((g for g in grupos if "entre_splits" in g["tipos"]), None)
        if compartido:
            ejemplo = ", ".join(i["relative_path"] for i in compartido["imagenes"])
            raise ErrorIntegridadParticiones(
                f"Hay {auditoria.estadisticas_duplicados['grupos_por_tipo']['entre_splits']} grupos exactos "
                f"compartidos entre train y test. Ejemplo: {ejemplo}"
            )
        if any("conflicto_diagnostico" in g["tipos"] and any(i["split"] == "train" for i in g["imagenes"]) for g in grupos):
            raise ErrorIntegridadParticiones("Hay archivos idénticos con diagnósticos distintos en train.")
        asignaciones = generarFolds(train, n_folds, semilla)
        verificaciones = validarFoldsBRISC(train, asignaciones, hashes, n_folds)
        distribuciones = _distribuciones(train, asignaciones, n_folds)
        origen = procedencia(contexto, manifest)
        resumen = {
            "procedencia": origen, "configuracion": {
                "metodo": "StratifiedKFold", "estratificacion": "tumor_label + '_' + plane_code",
                "n_folds": n_folds, "shuffle": True, "semilla": semilla, "split": "train",
            },
            "distribuciones": distribuciones, "comprobaciones": verificaciones,
            "avisos_auditoria_por_codigo": dict(Counter(i["codigo"] for i in auditoria.incidencias
                                                       if i["severidad"] == "aviso")),
            "limitacion": "Se verifica la separación por hashes exactos. BRISC carece de identificadores de paciente.",
        }
        _graficar(distribuciones, contexto, self.parametros.formato_graficos)
        tabla = pd.DataFrame(asignaciones.items(), columns=("relative_path", "fold"))
        artefactos = publicarArtefactos(
            Path(contexto.directorio), origen, tablas={CSV: tabla}, documentos={JSON: resumen},
            metadata_tablas={CSV: {"n_folds": n_folds, "semilla": semilla, "split": "train"}},
        )
        return ResultadosGenerarParticiones(duracion=perf_counter() - inicio, artefactos=artefactos)

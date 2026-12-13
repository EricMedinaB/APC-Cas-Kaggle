"""Agregación por fold, predicciones OOF y ranking sensible al coste."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.archivos import guardarCSV, guardarDatosJSON
from src.utils.datos_entrenamiento_brisc import publicar
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL, ESCALARES, ESCENARIOS_COSTE, calcularBMC, evaluarBRISC, matrizCostes
from src.utils.utils_brisc import DIAGNOSTICOS
from src.utils.utils_dataset import guardarNPZ

SALIDAS_CV = {
    "resultados_folds": "csv", "resultados_detallados": "json", "ranking_configuraciones": "csv",
    "predicciones_oof": "directorio", "sensibilidad_costes": "csv",
}


def claveRankingBRISC(resumen: dict) -> tuple:
    return resumen["bmc_media"], -resumen["f1_macro_media"], resumen["id_configuracion"]


def rankingBRISC(candidatas: list[dict]) -> list[dict]:
    completas = (r for r in candidatas if r["estado"] == "completa")
    return [dict(r, posicion=i) for i, r in enumerate(sorted(completas, key=claveRankingBRISC), 1)]


def guardarOOF(datos, bloques: dict, identidad: dict, destino: Path) -> dict:
    """Valida la cobertura por asignación y guarda probabilidades y decisiones canónicas."""
    if set(bloques) != set(datos.folds.tolist()):
        raise ValueError("La configuración no tiene predicciones para todos los folds")
    probabilidades = np.empty((len(datos.rutas), len(DIAGNOSTICOS)), dtype=np.float64)
    logits = np.empty(probabilidades.shape, dtype=np.float32) if all(b[2] is not None for b in bloques.values()) else None
    for fold, (indices, scores, puntuaciones) in bloques.items():
        _, esperadas = datos.indices(fold)
        if not np.array_equal(indices, esperadas) or scores.shape != (len(esperadas), len(DIAGNOSTICOS)):
            raise ValueError(f"Cobertura OOF incompatible para fold {fold}")
        probabilidades[indices] = scores
        if logits is not None:
            if puntuaciones.shape != scores.shape or not np.isfinite(puntuaciones).all():
                raise ValueError(f"Logits OOF inválidos para fold {fold}")
            logits[indices] = puntuaciones
    predichas = probabilidades.argmax(axis=1)
    metricas = evaluarBRISC(datos.etiquetas, predichas, probabilidades, curvas=True)
    arrays = {
        "relative_path": np.asarray(datos.rutas, dtype=str), "fold": datos.folds,
        "y_true": np.asarray(DIAGNOSTICOS)[datos.etiquetas], "y_pred": np.asarray(DIAGNOSTICOS)[predichas],
        "probabilidades": probabilidades, "vocabulario": np.asarray(DIAGNOSTICOS, dtype=str),
        "metadata": np.asarray(json.dumps({"version": 1, **identidad, **datos.origen})),
    }
    if logits is not None:
        arrays["logits"] = logits
    guardarNPZ(arrays, destino / f"{identidad['id_configuracion']}.npz")
    return metricas


def resumirCV(identidad, folds, oof, n_folds) -> dict:
    completos = [f for f in folds if f["estado"] == "completo"]
    resumen = {
        **identidad, "estado": "completa" if len(completos) == n_folds and oof is not None else "incompleta",
        "folds_completos": len(completos), "folds_previstos": n_folds,
    }
    if resumen["estado"] == "incompleta":
        return resumen
    metricas = [f["metricas"] for f in completos]
    medias = {}
    for clave in ESCALARES:
        valores = [m[clave] for m in metricas]
        apodo = "bmc" if clave == BMC else clave
        medias[f"{apodo}_media"] = float(np.mean(valores)) if all(v is not None for v in valores) else None
        medias[f"{apodo}_desviacion"] = float(np.std(valores)) if all(v is not None for v in valores) else None
    return {
        **resumen, **medias, "bmc_oof": oof[BMC],
        "coste_medio_por_clase": {d: float(np.mean([m["coste_por_clase"][d] for m in metricas])) for d in DIAGNOSTICOS},
        "tumores_no_detectados_oof": oof["tumores_no_detectados"],
        "proporcion_no_detectados_oof": oof["proporcion_no_detectados"],
        "segundos_cv": sum(f["segundos"] for f in completos),
    }


def sensibilidadCostes(ranking: list[dict], detalles: dict) -> list[dict]:
    """Revalora las matrices por fold obtenidas de las decisiones OOF originales."""
    principal = {r["id_configuracion"]: r["posicion"] for r in ranking}
    filas = []
    for penalizacion in ESCENARIOS_COSTE:
        costes = matrizCostes(penalizacion)
        escenario = []
        for r in ranking:
            clave = r["id_configuracion"]
            valores = [calcularBMC(f["metricas"]["matriz_confusion"]["absoluta"], costes)["valor"]
                       for f in detalles[clave]["folds"]]
            escenario.append({
                **{c: r[c] for c in ("id_configuracion", "backbone", "clasificador", "f1_macro_media")},
                "penalizacion": penalizacion, "bmc_media": float(np.mean(valores)),
                "bmc_desviacion": float(np.std(valores)), "posicion_coste_5": principal[clave],
                "escenario_principal": penalizacion == COSTE_PRINCIPAL,
            })
        vistos = set()
        for i, fila in enumerate(sorted(escenario, key=claveRankingBRISC), 1):
            grupo = fila["backbone"]
            filas.append(dict(fila, posicion=i, cambio_posicion=i - fila["posicion_coste_5"],
                              mejor_por_backbone=grupo not in vistos))
            vistos.add(grupo)
    return filas


def publicarCV(base: Path, origen: dict, detalles: dict, ranking: list[dict], sensibilidad: list[dict]) -> dict:
    filas = []
    for clave, detalle in detalles.items():
        for fold in detalle["folds"]:
            escalares = {m: fold["metricas"][m] for m in ESCALARES} if fold["estado"] == "completo" else {}
            filas.append({
                "id_configuracion": clave, "backbone": detalle["resumen"]["backbone"],
                "clasificador": detalle["resumen"]["clasificador"], "fold": fold["fold"],
                "estado": fold["estado"], "segundos": fold.get("segundos"), "error": fold.get("error"),
                **escalares,
                "tumores_no_detectados": fold.get("metricas", {}).get("tumores_no_detectados"),
            })
    publicaciones = {}
    for nombre, datos in (("resultados_folds", filas), ("ranking_configuraciones", ranking),
                          ("sensibilidad_costes", sensibilidad)):
        ruta = base / f"{nombre}.csv"
        tabla = pd.DataFrame(datos)
        if not datos:
            columnas = ["id_configuracion", "backbone", "clasificador", "posicion", "bmc_media", "bmc_desviacion"]
            if nombre == "sensibilidad_costes":
                columnas += ["penalizacion", "f1_macro_media", "posicion_coste_5", "cambio_posicion",
                             "escenario_principal", "mejor_por_backbone"]
            tabla = pd.DataFrame(columns=columnas)
        if nombre == "ranking_configuraciones":
            tabla = tabla.drop(columns=["coste_medio_por_clase"], errors="ignore")
        guardarCSV(tabla, ruta)
        publicaciones[nombre] = publicar("csv", ruta, origen)
    ruta = base / "resultados_detallados.json"
    guardarDatosJSON({"vocabulario": list(DIAGNOSTICOS), "matriz_costes": matrizCostes().tolist(),
                     "configuraciones": detalles, "procedencia": origen}, ruta)
    publicaciones["resultados_detallados"] = publicar("json", ruta, origen)
    publicaciones["predicciones_oof"] = publicar("directorio", base / "predicciones_oof", origen)
    return publicaciones

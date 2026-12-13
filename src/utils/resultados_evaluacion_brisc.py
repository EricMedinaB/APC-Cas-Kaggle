"""Tablas y subconjuntos descriptivos derivados de predicciones BRISC."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.archivos import guardarCSV, guardarDatosJSON
from src.utils.datos_entrenamiento_brisc import publicar
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL, ESCENARIOS_COSTE, calcularBMC, evaluarBRISC, matrizCostes
from src.utils.predicciones_brisc import MODELOS
from src.utils.utils_brisc import DIAGNOSTICOS, PLANOS

GLOBALES = (BMC, "accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "f2_macro",
            "especificidad_macro", "auroc_macro", "average_precision_macro")
BINARIAS = ("sensibilidad_tumoral", "sensibilidad_tumoral_macro", "especificidad_binaria", "precision_binaria",
            "f1_binario", "balanced_accuracy_binaria", "auroc_binario", "average_precision_binaria",
            "proporcion_no_detectados", "proporcion_falsas_alarmas")
TIPOS_ERROR = ("tumor_no_detectado", "falsa_alarma", "confusion_tumoral")
NOMBRES_ERROR = dict(zip(TIPOS_ERROR, ("Tumor no detectado", "Falsa alarma", "Confusión entre tumores"), strict=True))


def publicarTablas(base: Path, origen, *, tablas, documentos):
    artefactos = {}
    for nombre, filas in tablas.items():
        ruta = base / f"{nombre}.csv"
        guardarCSV(filas if isinstance(filas, pd.DataFrame) else pd.DataFrame(filas), ruta)
        artefactos[nombre] = publicar("csv", ruta, origen)
    for nombre, doc in documentos.items():
        ruta = base / f"{nombre}.json"
        guardarDatosJSON(doc, ruta)
        artefactos[nombre] = publicar("json", ruta, origen)
    return artefactos


def avisoSoporte(denominador):
    if denominador < 10:
        return "sin soporte" if not denominador else "soporte muy reducido"
    return "soporte reducido" if denominador < 30 else None


def _soporte(numerador, denominador):
    return {"numerador": numerador, "denominador": denominador, "aviso": avisoSoporte(denominador)}


def soportesSubgrupo(soporte):
    n = sum(soporte.values())
    sanos = soporte["no_tumor"]
    return {"n": n, "tumor": n - sanos, "no_tumor": sanos, "aviso": avisoSoporte(n), **{
        f"n_{clase}": cuenta for clase, cuenta in soporte.items()
    }}


def _recuento_binario(m):
    (tn, fp), (fn, tp) = m["matriz_binaria"]["absoluta"]
    return tp, tn, fp, fn


def tablaDeteccion(m, identidad):
    tp, tn, fp, fn = _recuento_binario(m)
    denominadores = {
        "sensibilidad_tumoral": (tp, tp + fn),
        "sensibilidad_tumoral_macro": (None, min(v["soporte"] for v in m["por_tipo_tumoral"].values())),
        "especificidad_binaria": (tn, tn + fp), "precision_binaria": (tp, tp + fp),
        "f1_binario": (2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy_binaria": (None, min(tp + fn, tn + fp)),
        "auroc_binario": (None, min(tp + fn, tn + fp)), "average_precision_binaria": (None, min(tp + fn, tn + fp)),
        "proporcion_no_detectados": (fn, tp + fn), "proporcion_falsas_alarmas": (fp, fp + tn),
    }
    base = {**identidad, "positivos_reales": tp + fn, "negativos_reales": tn + fp, "positivos_predichos": tp + fp}
    filas = [{**base, "diagnostico": None, "metrica": metrica, "valor": m[metrica], **_soporte(*denominadores[metrica])}
             for metrica in BINARIAS]
    for clase, r in m["por_tipo_tumoral"].items():
        n, no = r["soporte"], r["tumores_no_detectados"]
        filas.extend({**identidad, "diagnostico": clase, "metrica": metrica, "valor": r[metrica],
                      "positivos_reales": n, "negativos_reales": None, "positivos_predichos": None,
                      **_soporte(numerador, n)}
                     for metrica, numerador in (("sensibilidad_deteccion", n - no), ("proporcion_no_detectados", no)))
    return filas


def tablaClases(m, identidad):
    matriz = np.asarray(m["matriz_confusion"]["absoluta"])
    contribuciones = m["contribuciones_coste"]
    costes = matrizCostes()
    filas = []
    for i, clase in enumerate(DIAGNOSTICOS):
        reales, predichas, tp = int(matriz[i].sum()), int(matriz[:, i].sum()), int(matriz[i, i])
        fp, fn = predichas - tp, reales - tp
        negativas = m["n"] - reales
        tn = negativas - fp
        denominadores = {"precision": (tp, predichas), "recall": (tp, reales),
                         "f1": (2 * tp, reales + predichas), "f2": (5 * tp, 4 * reales + predichas),
                         "especificidad": (tn, negativas), "auroc": (None, min(reales, negativas)),
                         "average_precision": (None, min(reales, negativas)),
                         "coste_medio": (float(matriz[i] @ costes[i]), reales)}
        metricas = {k: v[clase] for k, v in m["por_clase"].items()}
        metricas.update(coste_medio=m["coste_por_clase"][clase],
                        contribucion_bmc=None if contribuciones is None else sum(contribuciones[i]))
        filas.append({**identidad, "diagnostico": clase, "positivos_reales": reales, "positivos_predichos": predichas,
                      "negativos_reales": negativas, "tp": tp, "tn": tn, "fp": fp, "fn": fn, **metricas,
                      **{f"{metrica}_{campo}": v for metrica, nd in denominadores.items()
                         for campo, v in _soporte(*nd).items()}})
    return filas


def filaGlobal(m, identidad):
    reales = np.array(list(m["soporte"].values()))
    predichas = np.asarray(m["matriz_confusion"]["absoluta"]).sum(axis=0)
    negativos = m["n"] - reales
    min_reales, min_ovr = int(reales.min()), int(np.minimum(reales, negativos).min())
    denominadores = {
        BMC: min_reales, "accuracy": m["n"], "balanced_accuracy": min_reales, "recall_macro": min_reales,
        "precision_macro": int(predichas.min()), "especificidad_macro": int(negativos.min()),
        "f1_macro": int((reales + predichas).min()), "f2_macro": int((4 * reales + predichas).min()),
        "auroc_macro": min_ovr, "average_precision_macro": min_ovr,
    }
    return {**identidad, **soportesSubgrupo(m["soporte"]), "aciertos": m["aciertos"], "errores": m["errores"],
            **{k: m[k] for k in GLOBALES}, **{
                f"{metrica}_{campo}": dato for metrica, n in denominadores.items()
                for campo, dato in _soporte(m["aciertos"] if metrica == "accuracy" else None, n).items()
            }}


def sensibilidadTest(metricas):
    return [{"modelo": modelo, "penalizacion": coste, "principal": coste == COSTE_PRINCIPAL,
             BMC: m[BMC] if coste == COSTE_PRINCIPAL else
             calcularBMC(m["matriz_confusion"]["absoluta"], matrizCostes(coste))["valor"]}
            for modelo, m in metricas.items() for coste in ESCENARIOS_COSTE]


def erroresTest(datos, predicciones, metricas):
    clases = np.asarray(DIAGNOSTICOS)
    reales = datos.reales
    tablas, detalle, aciertos = [], {}, {}
    info = pd.DataFrame(datos.filas)[["relative_path", "plane_label", "width", "height", "resolucion", "orientacion"]]
    ejes = ("diagnostico_real", "plane_label", "resolucion", "orientacion")
    costes = matrizCostes()
    for modelo, p in predicciones.items():
        aciertos[modelo] = reales == p.predichas
        indices = np.flatnonzero(~aciertos[modelo])
        errores = info.iloc[indices].copy()
        errores["modelo"] = modelo
        y, pred = reales[indices], p.predichas[indices]
        errores["diagnostico_real"] = clases[y]
        errores["diagnostico_predicho"] = clases[pred]
        errores["probabilidad_predicha"] = p.probabilidades[indices, pred]
        errores["probabilidad_real"] = p.probabilidades[indices, y]
        for j, clase in enumerate(DIAGNOSTICOS):
            errores[f"p_{clase}"] = p.probabilidades[indices, j]
        errores["tipo_error"] = np.select([clases[pred] == "no_tumor", clases[y] == "no_tumor"], TIPOS_ERROR[:2],
                                          default=TIPOS_ERROR[2])
        errores["coste_individual"] = costes[y, pred]
        soportes = np.array([metricas[modelo]["soporte"][d] for d in DIAGNOSTICOS])
        errores["contribucion_bmc"] = costes[y, pred] / (len(DIAGNOSTICOS) * soportes[y])
        tablas.append(errores)
        poblacion = info.assign(diagnostico_real=clases[reales])
        detalle[modelo] = {}
        for tipo in TIPOS_ERROR:
            sub = errores[errores["tipo_error"] == tipo]
            detalle[modelo][tipo] = {
                "n": len(sub), "proporcion_test": len(sub) / len(reales),
                "proporcion_errores": len(sub) / len(errores) if len(errores) else None,
                "contribucion_bmc": float(sub["contribucion_bmc"].sum()),
                "distribuciones": {
                    eje: [{"valor": valor, "errores": n, "soporte": int(poblacion[eje].eq(valor).sum())}
                          for valor, n in sorted(sub[eje].value_counts().items())]
                    for eje in ejes
                },
            }
    a, b, c = (aciertos[m] for m in MODELOS)
    comunes = [{"situacion": clave, "n": int(mascara.sum()), "soporte": len(reales)} for clave, mascara in (
        ("Acierto de los tres", a & b & c), ("Error de los tres", ~a & ~b & ~c),
        ("Final acierta · KNN falla", a & ~c), ("KNN acierta · Final falla", c & ~a),
        ("Final acierta · Mayoritaria falla", a & ~b), ("Mayoritaria acierta · Final falla", b & ~a),
    )]
    return pd.concat(tablas, ignore_index=True), detalle, comunes


def seleccionarErrores(tabla, modelo, tipo):
    return (tabla[(tabla["modelo"] == modelo) & (tabla["tipo_error"] == tipo)]
            .sort_values(["probabilidad_predicha", "relative_path"], ascending=[False, True])
            .head(8).to_dict("records"))


def analizarSubgrupos(datos, predicciones):
    """Selecciona por manifest y reutiliza las probabilidades, sin modelos ni imágenes."""
    filas = pd.DataFrame(datos.filas)
    combinaciones = {(d, p): (filas.tumor_label == d) & (filas.plane_code == p)
                     for d in DIAGNOSTICOS for p in PLANOS}
    mascaras = {
        "planos": {p: filas.plane_code == p for p in PLANOS},
        "resoluciones": {"512 × 512": (filas.width == 512) & (filas.height == 512),
                         "Otras": (filas.width != 512) | (filas.height != 512)},
        "geometria": {g: filas.orientacion == g for g in ("cuadrada", "vertical", "horizontal")},
        "diagnostico_plano": {f"{d} / {p}": m for (d, p), m in combinaciones.items()},
    }
    resultados = {}
    for familia, grupos in mascaras.items():
        resultados[familia] = {}
        for grupo, mascara in grupos.items():
            idx = np.flatnonzero(mascara)
            resultados[familia][grupo] = {
                modelo: evaluarBRISC(datos.reales[idx], p.predichas[idx], p.probabilidades[idx], permitir_incompleto=True)
                for modelo, p in predicciones.items()
            }
    return resultados

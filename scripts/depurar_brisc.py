"""Crea una copia depurada de BRISC a partir de una auditoría de duplicados exactos.

Sin --aplicar solo verifica el origen y muestra el plan. No modifica la BD original.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generar_manifest import NOMBRES, generarManifest
from src.utils.auditoria_brisc import agruparDuplicados
from src.utils.reproducibilidad import sha256Dataset
from src.utils.utils_brisc import (DIAGNOSTICOS, SPLITS, ESTRATOS, cargarManifest,
                                    comprobarAcompanantes, estrato, recorrerDataset, rutaImagen)

RAIZ = Path(__file__).resolve().parents[1]
AUDITORIA = Path("Resultados_Experimentos/auditoria_brisc_definitiva")
CAMPOS_EXCLUSION = ("relative_path", "sha256", "tumor_label", "plane_code", "motivo", "rutas_conservadas")


def exigir(condicion, mensaje):
    if not condicion:
        raise ValueError(mensaje)


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8-sig"))


def leer_csv(ruta):
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


def sha(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def huella_dataset(filas):
    fisico = {"version": "1", "files": [
        {"path": f["relative_path"], "sha256": f["sha256"]}
        for f in sorted(filas, key=lambda f: f["relative_path"])]}
    return sha256Dataset(".", manifest=fisico)


def cargar_firmado(carpeta, esperado=None):
    for nombre in NOMBRES:
        exigir((carpeta / nombre).is_file(), f"Falta {carpeta / nombre}")
    manifest = cargarManifest(carpeta / "manifest.csv", esperado)
    exigir(not manifest.problemas and all(all(v == "valido" for v in e.values()) for e in manifest.estados),
           "El manifest contiene campos inválidos o ausentes.")
    exigir(not comprobarAcompanantes(manifest), "Las firmas o el JSON del manifest no son válidos.")
    exigir(bool(manifest.filas), "Manifest vacío.")
    return manifest


def comprobar_auditoria(raiz, auditoria):
    """Rechaza auditorías de otra versión o con problemas ajenos a esta política."""
    carpeta = auditoria / "Resultados/auditoria_calidad_1"
    repro = leer_json(auditoria / "reproducibilidad.json")
    resumen = leer_json(carpeta / "resumen_auditoria.json")
    resultados = leer_json(carpeta / "resultados.json")
    exigir(resultados["estado"] == "exitoso" and not resultados["resultados"]["artefactos_fallidos"],
           "La auditoría no terminó correctamente.")
    manifest = cargar_firmado(raiz / "brisc_manifest", repro["hash_manifest"])
    filas = manifest.filas
    exigir(huella_dataset(filas) == repro["hash_dataset"], "La huella física registrada no coincide con el manifest.")
    exigir(resumen["procedencia"] == {"sha256_manifest": manifest.sha256, "sha256_dataset": repro["hash_dataset"]},
           "Procedencia incorrecta del resumen.")
    lista_repro = repro["manifest_dataset"]["files"]
    exigir(len(lista_repro) == len(filas) and {(f["path"], f["sha256"]) for f in lista_repro} ==
           {(f["relative_path"], f["sha256"]) for f in filas}, "Inventario de reproducibilidad distinto.")
    for nombre in ("inventario_auditado", "incidencias_calidad", "duplicados_exactos", "resumen_auditoria"):
        metadata = resultados["resultados"]["artefactos"][nombre]["metadata"]
        exigir(all(metadata[k] == v for k, v in resumen["procedencia"].items()), f"Procedencia incorrecta: {nombre}")
        if "sha256" in metadata:
            exigir(sha(carpeta / f"{nombre}.csv") == metadata["sha256"], f"Firma de artefacto incorrecta: {nombre}")
    inventario = leer_csv(carpeta / "inventario_auditado.csv")
    por_ruta = {f["relative_path"]: f for f in filas}
    exigir(len(inventario) == len(filas) and {f["relative_path"] for f in inventario} == por_ruta.keys(),
           "La cobertura del inventario no coincide con el manifest.")
    campos = ("split", "tumor_label", "plane_code", "width", "height", "file_size_bytes", "sha256")
    for i in inventario:
        f = por_ruta[i["relative_path"]]
        exigir(all(i[c] == str(f[c]) for c in campos) and
               all(i[c].lower() == "true" for c in ("en_manifest", "existe", "legible")),
               f"Inventario incoherente o imagen ilegible: {i['relative_path']}")
    grupos, estadisticas = agruparDuplicados(filas)
    exigir(grupos == leer_json(carpeta / "duplicados_exactos.json")["grupos"], "Los grupos de duplicados no coinciden.")
    exigir(estadisticas == resumen["duplicados"], "El resumen de duplicados no coincide.")
    incidencias = leer_csv(carpeta / "incidencias_calidad.csv")
    esperadas = Counter()
    for g in grupos:
        for tipo in g["tipos"]:
            for i in g["imagenes"]:
                if tipo.startswith("intra_") and i["split"] != tipo[6:]:
                    continue
                esperadas[(i["relative_path"], tipo, g["sha256"])] += 1
    exigir(all(i["categoria"] == "duplicados" for i in incidencias) and
           Counter((i["relative_path"], i["codigo"], i["detalle"]) for i in incidencias) == esperadas,
           "Hay incidencias distintas de los duplicados previstos; se requiere revisión manual.")
    exigir(resumen["total_inventario"] == resumen["imagenes_legibles"] == len(filas) and
           resumen["incidencias_totales"] == len(incidencias), "Recuentos incoherentes en el resumen.")
    return manifest, grupos


def planificar(filas, grupos):
    """Aplica reglas disjuntas; test tiene prioridad y nunca se excluye."""
    excluidas = []
    for g in grupos:
        train = sorted((i for i in g["imagenes"] if i["split"] == "train"), key=lambda i: i["relative_path"])
        test = sorted(i["relative_path"] for i in g["imagenes"] if i["split"] == "test")
        if not train:
            continue
        if test:
            quitar, motivo, conservar = train, "duplicado_train_test", test
        elif "conflicto_diagnostico" in g["tipos"] or "conflicto_plano" in g["tipos"]:
            motivo = "conflicto_diagnostico" if "conflicto_diagnostico" in g["tipos"] else "conflicto_plano"
            quitar, conservar = train, []
        else:
            quitar, motivo, conservar = train[1:], "duplicado_intra_train", [train[0]["relative_path"]]
        for i in quitar:
            excluidas.append({"relative_path": i["relative_path"], "sha256": g["sha256"],
                              "tumor_label": i["tumor_label"], "plane_code": i["plane_code"],
                              "motivo": motivo, "rutas_conservadas": ";".join(conservar)})
    excluidas.sort(key=lambda i: i["relative_path"])
    rutas = {i["relative_path"] for i in excluidas}
    exigir(len(rutas) == len(excluidas), "Exclusiones repetidas.")
    conservadas = [f for f in filas if f["relative_path"] not in rutas]
    exigir([f for f in conservadas if f["split"] == "test"] == [f for f in filas if f["split"] == "test"],
           "El plan modifica test.")
    exigir(len(conservadas) + len(excluidas) == len(filas), "Cobertura incorrecta del plan.")
    _, restantes = agruparDuplicados(conservadas)
    exigir(not restantes["grupos_por_tipo"]["entre_splits"] and not restantes["grupos_por_tipo"]["intra_train"],
           "El plan no elimina todos los duplicados de train.")
    cuentas = Counter(estrato(f) for f in conservadas if f["split"] == "train")
    exigir(all(cuentas[e] >= 5 for e in ESTRATOS), "Algún estrato no permite cinco folds.")
    return conservadas, excluidas, restantes


def verificar_fisicos(raiz, filas):
    archivos, problemas = recorrerDataset(raiz)
    exigir(not problemas, f"Problemas en la estructura física: {problemas[:5]}")
    exigir({p.relative_to(raiz).as_posix() for p in archivos} == {f["relative_path"] for f in filas},
           "El conjunto físico de archivos difiere del manifest.")
    for f in filas:
        ruta = rutaImagen(raiz, f["relative_path"])
        exigir(ruta.stat().st_size == f["file_size_bytes"] and sha(ruta) == f["sha256"],
               f"El archivo físico cambió: {f['relative_path']}")


def escribir_exclusiones(ruta, filas):
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=CAMPOS_EXCLUSION, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def ejecutar(raiz, auditoria, aplicar=False):
    raiz, auditoria = raiz.resolve(), auditoria.resolve()
    manifest, grupos = comprobar_auditoria(raiz, auditoria)
    origen = raiz / "brisc2025"
    verificar_fisicos(origen, manifest.filas)
    conservadas, excluidas, restantes = planificar(manifest.filas, grupos)
    motivos = dict(sorted(Counter(i["motivo"] for i in excluidas).items()))
    antes = dict(Counter(f["split"] for f in manifest.filas))
    despues = dict(Counter(f["split"] for f in conservadas))
    print(f"Origen verificado: {antes}. Destino previsto: {despues}.")
    print(f"Exclusiones: {len(excluidas)}. Motivos: {motivos}.")
    print(f"Duplicados restantes: {restantes['grupos_por_tipo']}.")
    if not aplicar:
        print("SIMULACIÓN: no se ha creado ni modificado ningún archivo.")
        return
    datos = raiz / "datos"
    destinos = [datos / n for n in ("brisc2025_depurado", "brisc_manifest_depurado", "depuracion_brisc")]
    exigir(not datos.is_symlink() and not (hasattr(datos, "is_junction") and datos.is_junction()),
           "El directorio datos no debe ser un enlace.")
    exigir(all(not p.exists() and not p.is_symlink() for p in destinos),
           "Ya existe algún destino. No se sobrescribirá nada; revisa o archiva la ejecución anterior.")
    datos.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".depurar-", dir=datos) as temporal:
        staging = Path(temporal)
        copia, man, registro = [staging / p.name for p in destinos]
        for split in SPLITS:
            for diagnostico in DIAGNOSTICOS:
                (copia / split / diagnostico).mkdir(parents=True)
        for f in conservadas:
            shutil.copyfile(rutaImagen(origen, f["relative_path"]), copia / f["relative_path"])
        avisos = generarManifest(copia, man)
        exigir(not avisos, f"Avisos al regenerar el manifest: {avisos[:5]}")
        nuevo = cargar_firmado(man)
        exigir(nuevo.filas == sorted(conservadas, key=lambda f: f["relative_path"]),
               "Las imágenes copiadas o sus metadatos difieren del plan.")
        verificar_fisicos(copia, nuevo.filas)
        registro.mkdir()
        escribir_exclusiones(registro / "exclusiones.csv", excluidas)
        informe = {"politica": "DEC-003", "auditoria_origen": str(auditoria),
                   "sha256_manifest_origen": manifest.sha256,
                   "sha256_dataset_origen": huella_dataset(manifest.filas),
                   "sha256_manifest_depurado": nuevo.sha256,
                   "sha256_dataset_depurado": huella_dataset(nuevo.filas),
                   "sha256_exclusiones": sha(registro / "exclusiones.csv"),
                   "antes": antes, "despues": despues, "exclusiones": len(excluidas),
                   "motivos": motivos, "test_identico_por_ruta_y_sha256": True,
                   "estratos_train": dict(sorted(Counter(estrato(f) for f in nuevo.filas if f["split"] == "train").items())),
                   "duplicados_restantes": restantes,
                   "limitacion": "SHA-256 no garantiza independencia por paciente ni detecta duplicados perceptuales."}
        (registro / "resumen_depuracion.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        # Publicar solo después de comprobar todos los archivos. No sustituir destinos existentes.
        publicados = []
        try:
            for destino in destinos:
                exigir(not destino.exists() and not destino.is_symlink(), f"El destino apareció durante la copia: {destino}")
                (staging / destino.name).rename(destino)
                publicados.append(destino)
        except (OSError, ValueError):
            for destino in reversed(publicados):
                destino.rename(staging / destino.name)
            raise
    print("Dataset depurado, manifest firmado y registro de exclusiones publicados en datos/.")
    print("Ejecuta la auditoría del dataset depurado antes del EDA definitivo.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auditoria", type=Path, default=RAIZ / AUDITORIA)
    parser.add_argument("--aplicar", action="store_true", help="Crear la copia tras verificar el plan.")
    args = parser.parse_args()
    try:
        ejecutar(RAIZ, args.auditoria, args.aplicar)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Depuración detenida: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

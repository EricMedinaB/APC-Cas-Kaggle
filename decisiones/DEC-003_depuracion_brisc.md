# DEC-003 — Depuración de duplicados exactos de BRISC

- **ID:** DEC-003
- **Fecha:** 2026-12-13
- **Fase:** Preparación de datos
- **Estado:** Propuesta para aprobación antes de ejecutar la depuración.
- **Ejecución de origen:** `Resultados_Experimentos/auditoria_brisc_definitiva/` (pipeline 100, experimentos 1 y 2).

## 1. Contexto y evidencia

BRISC 2025 proporciona 5.000 imágenes de train y 1.000 de test. La auditoría definitiva terminó correctamente, pero clasificó el conjunto como `no_apto` debido a duplicados exactos entre particiones. Todas las imágenes eran legibles. No se detectaron otras incidencias de integridad, metadatos ni contenido básico. El SHA-256 del dataset auditado es `bae8dfa201b63adfa55acfa3c321882449c0a1e13352f9cb353b33db67e3425f`; el del manifest canónico es `23e8a199a1c6424a70cb4514c3ffecf75b596f0ec3125099db16fad94de7acda`.

La auditoría identificó 46 grupos, 96 imágenes implicadas y 50 copias redundantes globales. Siete grupos comparten train y test (9 imágenes de train y 7 de test). Trece grupos presentan conflictos de plano (11 en train y 2 en test), y ninguno presenta conflicto de diagnóstico. Las categorías de grupos se solapan.

Fuentes: `inventario_auditado.csv`, `incidencias_calidad.csv`, `duplicados_exactos.json`, `resumen_auditoria.json`, estadísticas descriptivas y `reproducibilidad.json` de la ejecución indicada.

## 2. Criterios y decisión

Se propone aplicar, en este orden, las siguientes reglas disjuntas por grupo de SHA-256:

1. Si existe al menos una copia en test, excluir todas las copias de train y conservar todas las de test.
2. Si el grupo es exclusivo de train y hay desacuerdo en diagnóstico o plano, excluir el grupo completo. No se puede acreditar cuál de las etiquetas discrepantes es correcta. En el conjunto auditado solo existen conflictos de plano.
3. Si el grupo es exclusivo de train y todas las etiquetas son coherentes, conservar la primera ruta relativa en orden lexicográfico y excluir las demás. No se utilizan resultados de modelos para elegir el representante.
4. Conservar íntegramente los grupos exclusivos de test, documentando las copias redundantes y las etiquetas de plano ambiguas.
5. Conservar las imágenes sin incidencias, incluso si su resolución o proporción es infrecuente. La resolución está asociada con el diagnóstico y excluir imágenes por formato podría modificar la población de manera desigual.

Se descartó eliminar automáticamente todas las imágenes marcadas como `invalida` o `revision`, porque afectaría a test y eliminaría representantes válidos. También se descartó elegir arbitrariamente el plano de las parejas contradictorias. La detección perceptual queda fuera de esta intervención.

## 3. Efecto previsto (calculado a partir del inventario)

| Motivo | Imágenes excluidas de train |
|---|---:|
| Duplicados compartidos con test | 9 |
| Duplicados internos sin conflictos | 25 |
| Grupos con conflicto de plano | 22 |
| Total | 56 |

| Diagnóstico | Train original | Train depurado previsto | Test intacto |
|---|---:|---:|---:|
| Glioma | 1147 | 1147 | 254 |
| Meningioma | 1329 | 1299 | 306 |
| No tumor | 1067 | 1058 | 140 |
| Pituitary | 1457 | 1440 | 300 |
| Total | 5000 | 4944 | 1000 |

Se conserva el 98,88 % de train. El estrato de diagnóstico y plano más pequeño mantiene 310 imágenes, suficiente para los cinco folds previstos.

## 4. Aplicación y verificación

`python scripts/depurar_brisc.py` verifica el manifest firmado, los artefactos de auditoría, la estructura y los SHA-256 físicos, y muestra el plan sin modificar archivos. Tras aprobarlo, `python scripts/depurar_brisc.py --aplicar` copia las imágenes admitidas a `datos/brisc2025_depurado/`, reutiliza `generarManifest` para generar `datos/brisc_manifest_depurado/` y registra las exclusiones y la procedencia en `datos/depuracion_brisc/`. No modifica el dataset original, no renombra las imágenes ni cambia las etiquetas. Rechaza destinos existentes y fuentes que no coincidan con la auditoría.

La verificación independiente se realizará con `configuraciones/auditoria_brisc_depurado.json`. Se esperan 5.944 imágenes, 0 errores, 14 avisos (10 incidencias por duplicados internos de test y 4 por conflicto de plano en test), 5 grupos duplicados exclusivos de test, 0 duplicados internos de train y 0 solapamientos entre train y test. El estado esperado es `requiere_revision` debido a los avisos conservados de test. Solo después de comprobar estos resultados se ejecutará `eda_brisc.json`.

## 5. Protección de la evaluación y limitaciones

No se han utilizado predicciones ni métricas de test para decidir la depuración. Solo se ha comprobado su integridad y coincidencia binaria con train. El test oficial se conserva íntegro por ruta y SHA-256; sus duplicados internos y conflictos de plano deben documentarse en la evaluación final. Los análisis por plano podrán señalar los casos ambiguos, sin alterar el resultado global ni seleccionar modelos con test.

SHA-256 detecta archivos binariamente idénticos, no todos los duplicados visuales ni cortes relacionados. BRISC no proporciona identificadores de pacientes. La evaluación seguirá siendo a nivel de imagen y no acredita independencia por paciente ni validez clínica. La depuración elimina los solapamientos exactos conocidos, no garantiza la ausencia de toda fuga de información.

## 6. Aprobación y seguimiento

Pendiente de aprobación por el responsable del proyecto y de ejecución sobre los archivos físicos. Registrar la huella y los recuentos reales de la versión depurada mediante `datos/depuracion_brisc/resumen_depuracion.json` y la posterior auditoría. Los recuentos de este documento son previsiones obtenidas del inventario de la auditoría definitiva.

# Cas Kaggle — Clasificación de tumores cerebrales con BRISC 2025

## Introducción

Este proyecto se desarrolla en el marco de la asignatura de **Aprenentatge Computacional (APC)** de la Universitat Autònoma de Barcelona (UAB). Su objetivo es aplicar una metodología experimental reproducible a un problema de clasificación de imágenes médicas, desde el análisis de los datos hasta la selección y evaluación de un clasificador.

El proyecto utiliza una adaptación del framework experimental de **alopecIA**, un proyecto del Centre de Visió per Computador (CVC). El framework original fue programado íntegramente por mí durante mis prácticas en el CVC y se ha adaptado a las necesidades de este caso de aprendizaje computacional. Permite organizar los experimentos en pipelines configurables, reutilizar sus resultados y registrar la información necesaria para reproducir las ejecuciones.

El README resume el trabajo realizado y explica cómo reproducirlo. La memoria final en PDF, que se incorporará al repositorio, desarrollará con mayor detalle la metodología, las decisiones, las figuras y la interpretación de los resultados.

**Resultado principal:** ConvNeXt-Base con una cabeza MLP (`c034`), seleccionado mediante validación cruzada, obtiene una BMC de 0,05022, una accuracy del 95,70 % y una sensibilidad de detección tumoral del 99,65 % en las 1.000 imágenes del test oficial. La fase experimental está completada.

## 1. Pregunta de investigación

**¿Qué arquitectura de extracción de características visuales preentrenada, combinada con una cabeza clasificadora entrenable, ofrece el mejor rendimiento para distinguir los cuatro diagnósticos de BRISC 2025 en imágenes de resonancia magnética cerebral?**

Se comparan cuatro backbones congelados —ResNet-50, ViT-B/16, ConvNeXt-Base y DINOv2 ViT-B/14— con clasificadores lineales y perceptrones multicapa (MLP). Además de la capacidad de distinguir los diagnósticos, interesa reducir especialmente los errores en los que una imagen tumoral se clasifica como una imagen sin tumor.

También se estudia la estabilidad entre folds y el comportamiento según el plano anatómico, la resolución y la geometría originales, para identificar posibles limitaciones relacionadas con las características técnicas de las imágenes.

La unidad de análisis es una imagen 2D, no un paciente. El objetivo es comparar métodos de clasificación, no desarrollar un sistema clínico validado.

## 2. Base de datos

Se utiliza [BRISC 2025 — Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/briscdataset/brisc2025), una colección de cortes de resonancia magnética cerebral ponderados en T1. Véase también el [artículo de los autores](https://arxiv.org/abs/2506.14318).

El dataset incluye tareas de clasificación y segmentación. En este proyecto **solo se utiliza la parte de clasificación**, sin utilizar máscaras ni imágenes de la tarea de segmentación.

La variable objetivo es `tumor_label`, con cuatro categorías:

| Diagnóstico | Train original | Train depurado | Test oficial |
| --- | ---: | ---: | ---: |
| Glioma (`glioma`) | 1.147 | 1.147 | 254 |
| Meningioma (`meningioma`) | 1.329 | 1.299 | 306 |
| Sin tumor (`no_tumor`) | 1.067 | 1.058 | 140 |
| Tumor hipofisario (`pituitary`) | 1.457 | 1.440 | 300 |
| **Total** | **5.000** | **4.944** | **1.000** |

Las imágenes corresponden a los planos axial, coronal y sagital. Los nombres de archivo contienen información sobre el split, el índice de imagen, el diagnóstico, el plano y la secuencia.

### Manifiesto y depuración

Se conserva el manifiesto proporcionado por los autores en `brisc_manifest_original/`. Para disponer de un inventario coherente con los archivos de clasificación locales, se utiliza `scripts/generar_manifest.py`, que reconstruye un manifiesto canónico en CSV y JSON con rutas, etiquetas, dimensiones, tamaños y SHA-256 de las imágenes, además de las firmas de ambos archivos.

Tras auditar el dataset original, se crea una copia depurada mediante `scripts/depurar_brisc.py`. Se excluyen 56 imágenes de train: nueve compartidas con test, 25 copias redundantes internas y 22 imágenes pertenecientes a grupos con etiquetas de plano contradictorias. El dataset original y las 1.000 imágenes oficiales de test se conservan intactos.

La nueva versión contiene 5.944 imágenes y dispone de un manifiesto propio en `datos/brisc_manifest_depurado/` y de un registro de exclusiones en `datos/depuracion_brisc/`. La auditoría posterior confirma que las 4.944 imágenes de train son válidas según el protocolo aplicado: no hay errores críticos y los 14 avisos restantes corresponden exclusivamente a test (duplicados internos y conflictos de plano).

## 3. Metodología experimental

- **EDA:** auditoría de calidad, estadísticas descriptivas, extracción de 24 características visuales y análisis de correlaciones y asociaciones.
- **Validación cruzada:** cinco folds comunes, estratificados conjuntamente por diagnóstico y plano anatómico, con semilla global 42.
- **Baselines:** clasificador mayoritario y KNN de cinco vecinos sobre imágenes en escala de grises de 64 × 64.
- **Preprocesamiento neuronal:** corrección EXIF, conversión RGB, resize proporcional a 224 × 224 con padding centrado de media RGB individual y normalización de los pesos preentrenados.
- **Comparación:** cuatro backbones congelados, cabezas Linear y MLP, 48 configuraciones y 240 ajustes mediante validación cruzada. Se utiliza AdamW y CrossEntropyLoss para las cabezas.
- **Selección:** minimización de la BMC media de los cinco folds, con F1 macro como primer desempate.
- **Ajuste definitivo:** inicialización de una nueva cabeza MLP con la configuración seleccionada y entrenamiento sobre las 4.944 imágenes de train, manteniendo el backbone congelado.
- **Evaluación final:** evaluación del modelo seleccionado y de las dos baselines previamente ajustadas, como referencias descriptivas, sobre las mismas 1.000 imágenes oficiales de test.
- **Análisis de resultados:** métricas multiclase y de detección tumoral, matrices de confusión, curvas ROC y precision-recall, sensibilidad de costes, análisis de errores y evaluación por plano, resolución, geometría y diagnóstico × plano a partir de las predicciones almacenadas.

Balanced Misclassification Cost (BMC) promedia los costes de clasificación normalizados por el soporte de cada clase real. Los aciertos tienen coste 0, los tumores predichos como `no_tumor` tienen coste 5 y los demás errores coste 1. Esta matriz se fijó antes de comparar los modelos; su ponderación es experimental, no una valoración clínicamente validada.

Las operaciones que aprenden de los datos se ajustan únicamente con las imágenes de entrenamiento correspondientes. Los backbones permanecen congelados y el preprocesamiento individual no estima estadísticas del conjunto. Antes de la evaluación final, el test se utiliza únicamente para controles de integridad, duplicados y descripción de la partición oficial. Las características exploratorias y la selección se calculan con train. El test no interviene en la selección de modelos, hiperparámetros, métricas ni umbrales. Una vez fijado el modelo definitivo, se realiza una única fase de evaluación con las tres técnicas, sin ajustes posteriores a partir de los resultados de test.

## 4. Resultados principales

### Auditoría y EDA

La auditoría inicial identificó 46 grupos de duplicados exactos, incluidos siete grupos compartidos entre train y test. Después de la depuración no quedan duplicados exactos en train ni solapamientos binarios entre train y test. Permanecen cinco grupos de duplicados internos de test, que se conservan para respetar la partición oficial.

El análisis exploratorio muestra una asociación importante entre el diagnóstico y características técnicas como la resolución original (V de Cramér corregida de 0,440), la orientación geométrica (0,329) y la proporción de las imágenes (0,295). Las asociaciones visuales persisten al restringir el análisis a imágenes de 512 × 512. Estos resultados sugieren posibles atajos técnicos que deben tenerse en cuenta al interpretar el rendimiento.

### Comparación mediante validación cruzada

La siguiente tabla muestra ambas baselines y la mejor configuración de cada backbone según BMC. Todos los valores son medias de los mismos cinco folds de train; **no son resultados de test**.

| Método | Configuración | BMC ↓ | Accuracy | F1 macro | Sensibilidad tumoral |
| --- | --- | ---: | ---: | ---: | ---: |
| Mayoritaria | — | 0,75000 | 29,13 % | 11,28 % | 100,00 % |
| KNN | k = 5 | 0,19995 | 84,26 % | 83,86 % | 98,71 % |
| ResNet-50 + MLP | c010 | 0,06468 | 94,80 % | 94,86 % | 99,56 % |
| ViT-B/16 + MLP | c017 | 0,05444 | 95,93 % | 95,95 % | 99,56 % |
| **ConvNeXt-Base + MLP** | **c034** | **0,04701** | **96,10 %** | **96,18 %** | 99,72 % |
| DINOv2 + MLP | c046 | 0,04743 | 95,85 % | 95,90 % | 99,79 % |

Las mejores cabezas MLP superan a las mejores cabezas lineales en los cuatro backbones. ConvNeXt obtiene el menor coste medio, aunque DINOv2 es una alternativa muy próxima y presenta ventajas en detección binaria, estabilidad y resoluciones minoritarias.

### Modelo seleccionado

Se selecciona **ConvNeXt-Base (`c034`)** conforme al criterio establecido previamente:

| Parámetro | Valor |
| --- | --- |
| Pesos | `IMAGENET1K_V1` |
| Backbone | Congelado |
| Embedding | 1.024 componentes |
| Clasificador | MLP de 128 unidades, ReLU, dropout 0,2 |
| Learning rate | 0,001 |
| Weight decay | 0,0001 |
| Épocas | 20 |
| Batch size | 64 |
| Optimizador / pérdida | AdamW / CrossEntropyLoss |

La configuración obtiene una BMC media de 0,04701 (desviación entre folds: 0,01026) y AUROC macro de 0,9970. La pequeña diferencia respecto a DINOv2 no demuestra superioridad estadística concluyente. ConvNeXt mantiene la elección preestablecida y consigue mejores resultados multiclase.

### Entrenamiento definitivo

Se entrenó una nueva cabeza MLP de 131.716 parámetros sobre las 4.944 imágenes de train, con ConvNeXt-Base congelado y los hiperparámetros de `c034`. Se completaron las 20 épocas previstas sin utilizar test durante el ajuste. La CrossEntropyLoss de entrenamiento disminuyó de 0,490454 a 0,024041. Se guardaron el checkpoint definitivo, la configuración, el historial por época y la gráfica de pérdida. La disminución de la pérdida indica un ajuste correcto, pero no mide por sí sola la generalización.

### Evaluación final sobre test

La siguiente tabla recoge los resultados de las tres técnicas en las **1.000 imágenes oficiales de test** (860 tumorales y 140 sin tumor). Las baselines se ajustaron previamente con train y se utilizan únicamente como referencias; no se realizó una nueva selección de modelos.

| Métrica | ConvNeXt c034 | KNN | Mayoritaria |
| --- | ---: | ---: | ---: |
| **BMC ↓** | **0,05022** | 0,21511 | 0,75000 |
| Accuracy | **95,70 %** | 85,00 % | 30,00 % |
| Balanced accuracy | **96,03 %** | 86,66 % | 25,00 % |
| F1 macro | **96,04 %** | 85,01 % | 11,54 % |
| AUROC macro OvR | **0,99587** | 0,97519 | 0,50000 |
| Average Precision macro | **0,98915** | 0,93264 | 0,25000 |
| Sensibilidad tumoral | 99,65 % | 97,09 % | 100,00 % |
| Especificidad binaria | 100,00 % | 95,00 % | 0,00 % |
| Tumores no detectados | 3 | 25 | 0 |
| Falsas alarmas tumorales | 0 | 7 | 140 |

ConvNeXt clasifica correctamente 957 imágenes. Reduce la BMC un 76,65 % respecto a KNN y mejora su accuracy en 10,70 puntos porcentuales. Su BMC de test (0,05022) es próxima a la obtenida durante CV (0,04701), al igual que su accuracy (95,70 % frente a 96,10 %). La mayoritaria alcanza una sensibilidad del 100 % porque predice siempre una clase tumoral, pero su especificidad es nula; este comportamiento ilustra la necesidad de considerar conjuntamente ambos tipos de error.

### Análisis de errores y subgrupos

De los 43 errores de ConvNeXt, 40 son confusiones entre tipos tumorales y tres son imágenes tumorales predichas como `no_tumor`. No se observan falsas alarmas entre las 140 imágenes sin tumor. Los principales hallazgos son:

- **Diagnóstico:** 31 de los 43 errores son confusiones entre glioma y meningioma. El recall de glioma es del 89,37 %, frente al 96,73 % de meningioma, el 100 % de `no_tumor` y el 98,00 % de pituitary.
- **Plano anatómico:** la BMC es de 0,04709 en axial (398 imágenes), 0,06924 en coronal (305) y 0,03142 en sagital (297). Destaca la dificultad de glioma coronal: 67 de 81 imágenes correctamente clasificadas (82,72 %).
- **Resolución original:** la sensibilidad tumoral es del 99,86 % en imágenes de 512 × 512 (737/738) y del 98,36 % en otras resoluciones (120/122). La diferencia observada durante CV se reproduce de forma atenuada, sin que ello demuestre que la resolución sea la causa.
- **Geometría:** la accuracy es del 95,39 % en imágenes cuadradas (824), 98,69 % en verticales (153) y 86,96 % en horizontales (23). Este último grupo solo contiene meningiomas y tiene un soporte reducido, lo que limita la interpretación.

Las métricas por subgrupo se acompañan de sus soportes y denominadores. La BMC de cuatro clases no se calcula cuando falta alguna de las clases reales. El análisis se realiza sobre las predicciones ya publicadas, sin repetir inferencias.

### Conclusión

ConvNeXt mejora claramente las referencias sencillas y mantiene un rendimiento global de test cercano al de validación cruzada. La detección tumoral es más precisa que la identificación del tipo exacto de tumor. El análisis por subgrupos revela dificultades específicas que las métricas globales no muestran y que motivan futuras investigaciones sobre robustez, sesgos técnicos y validación externa. Los resultados corresponden a imágenes individuales de BRISC, no a un sistema diagnóstico clínicamente validado. La memoria final en PDF desarrollará la comparación completa, las figuras, el análisis de errores, las decisiones y las posibles mejoras.

## 5. Framework experimental

El framework organiza el proyecto en **experimentos independientes conectados mediante un pipeline declarativo**. Cada configuración JSON define el dataset, el manifiesto, la semilla global, los experimentos y sus dependencias.

Cada experimento tiene un identificador y un tipo que determinan sus parámetros, entradas y salidas. Las configuraciones se validan mediante Pydantic. El framework construye el grafo de dependencias, ejecuta los experimentos en un orden compatible con ese grafo y registra sus resultados.

Los experimentos publican artefactos —CSV, JSON, NPZ, checkpoints, directorios de imágenes y figuras— que pueden ser consumidos por experimentos posteriores sin acceder directamente a su implementación. `importar_artefactos` permite recuperar salidas de ejecuciones anteriores, verificando los tipos, las huellas y la procedencia según sus contratos. Así se pueden separar las fases científicas sin repetir cálculos ya realizados.

La configuración establece `politica_resultados` para gestionar los resultados y fallos; una ejecución parcial no debe confundirse con una comparación científica completa. `mostrar_imagenes` controla la visualización interactiva de las figuras, no su guardado.

Consulta la [guía de experimentos](src/experimentos/README.md) para conocer los parámetros y contratos específicos.

## 6. Instalación y ejecución

### Requisitos

Se ha verificado el entorno con Python 3.13, PyTorch 2.10 y TorchVision 0.25. Las dependencias se especifican en `requirements.txt`. Se recomienda una GPU compatible con CUDA para la comparación neuronal; los experimentos también pueden utilizar CPU cuando corresponda.

Desde la raíz del repositorio:

```bash
python -m venv .venv
```

Activar el entorno en PowerShell:

```powershell
.venv/Scripts/Activate.ps1
```

O en Bash:

```bash
source .venv/bin/activate
```

Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

Los pesos oficiales de los backbones y la revisión de DINOv2 requerida por el repositorio deben estar disponibles en la caché correspondiente o descargarse cuando sea necesario.

### Preparar los datos

Descarga BRISC 2025 desde el enlace de Kaggle y coloca únicamente las imágenes de clasificación en `brisc2025/`, conservando los splits y nombres originales:

```text
brisc2025/
├── train/
│   ├── glioma/
│   ├── meningioma/
│   ├── no_tumor/
│   └── pituitary/
└── test/
    ├── glioma/
    ├── meningioma/
    ├── no_tumor/
    └── pituitary/
```

Las imágenes y los resultados voluminosos no se distribuyen mediante Git.

### Ejecutar un pipeline

El punto de entrada es `main.py`:

```bash
python main.py --config configuraciones/<configuracion>.json --check
python main.py --config configuraciones/<configuracion>.json --salida Resultados_Experimentos/<ejecucion>
```

Sustituye los nombres entre ángulos por los valores correspondientes. `--check` valida la configuración sin ejecutar experimentos ni crear archivos. `--salida` permite identificar la ejecución y debe apuntar a un directorio nuevo o vacío. Sin esta opción se genera una carpeta de ejecución automáticamente. Las rutas relativas contenidas en los JSON se resuelven desde el directorio de la configuración. Existe también `--orden` para solicitar un orden alternativo compatible con las dependencias.

### Orden de reproducción del proyecto

Los comandos siguientes se ejecutan desde la raíz del repositorio. Antes de cada pipeline, se recomienda validar su configuración con `--check` y comprobar los resultados de la fase anterior.

**1. Reconstruir el manifiesto y auditar la BD original.**

```bash
python scripts/generar_manifest.py brisc2025 brisc_manifest
python main.py --config configuraciones/auditoria_brisc_original.json --check
python main.py --config configuraciones/auditoria_brisc_original.json --salida Resultados_Experimentos/auditoria_brisc_definitiva
```

**2. Depurar la base de datos.** El primer comando simula la operación y verifica el origen. El segundo crea la copia depurada, sus manifiestos y los registros de exclusiones, sin modificar la BD original.

```bash
python scripts/depurar_brisc.py
python scripts/depurar_brisc.py --aplicar
```

**3. Verificar la BD depurada.** Se espera obtener 4.944 imágenes de train, 1.000 de test y cero errores críticos. El estado de calidad `requiere_revision` corresponde a avisos residuales del test oficial.

```bash
python main.py --config configuraciones/auditoria_brisc_depurado.json --check
python main.py --config configuraciones/auditoria_brisc_depurado.json --salida Resultados_Experimentos/auditoria_brisc_depurado
```

**4. Ejecutar el EDA pendiente y la comparación de modelos.** Esta configuración conjunta ejecuta la extracción de características, las correlaciones, los folds, las baselines, los cuatro preprocesamientos y la comparación de configuraciones. No repite las auditorías anteriores.

```bash
python main.py --config configuraciones/eda_entrenamiento_brisc.json --check
python main.py --config configuraciones/eda_entrenamiento_brisc.json --salida Resultados_Experimentos/eda_entrenamiento_brisc_definitivo
```

Comprueba que se han completado las 48 configuraciones y los 240 ajustes. Conserva los artefactos, en particular las asignaciones, los modelos de referencia, el preprocesamiento de ConvNeXt y `configuracion_ganadora.json`.

**5. Entrenar el modelo definitivo.** La configuración `entrenamiento_final_brisc.json` importa la configuración ganadora del experimento 11 y el preprocesamiento de ConvNeXt del experimento 9 de la ejecución anterior. El experimento 3 ajusta una nueva cabeza sobre todo train. Comprueba que las rutas e identificadores corresponden a la ejecución de comparación que deseas reproducir.

```bash
python main.py --config configuraciones/entrenamiento_final_brisc.json --check
python main.py --config configuraciones/entrenamiento_final_brisc.json --salida Resultados_Experimentos/entrenamiento_final_brisc_definitivo
```

**6. Evaluación final.** La configuración `evaluacion_final_brisc.json` importa el checkpoint definitivo y su configuración del experimento 3 del ajuste final, junto con las baselines del experimento 6 de la comparación. `evaluar_clasificadores` (ID 3) realiza la inferencia una vez por técnica, calcula las métricas y publica las predicciones. `evaluar_por_subgrupos` (ID 4) consume esas predicciones sin volver a cargar los clasificadores. La política de resultados es `estricto_total`.

```bash
python main.py --config configuraciones/evaluacion_final_brisc.json --check
python main.py --config configuraciones/evaluacion_final_brisc.json --salida Resultados_Experimentos/evaluacion_final_brisc_definitiva
```

Ambos pipelines finales se han ejecutado correctamente en la ejecución de referencia. El ajuste definitivo duró aproximadamente 89 segundos y la evaluación completa, 78 segundos; los tiempos dependen del equipo. Las configuraciones apuntan a los nombres de ejecución utilizados en los comandos anteriores. Si se emplean otros directorios, deben actualizarse las rutas de importación correspondientes. Si ya existen resultados, consérvalos y utiliza un directorio nuevo para reproducir el pipeline; no sobrescribas las ejecuciones históricas.

Antes de la evaluación, comprueba que el experimento de ajuste identifica `c034`, utiliza las 4.944 imágenes de train, registra 20 épocas y publica un checkpoint recuperable. La evaluación debe completar sus cuatro experimentos y publicar las 3.000 predicciones (1.000 por técnica). No se deben modificar el modelo ni las decisiones de selección a partir de los resultados de test. Para regenerar análisis o figuras, reutiliza los artefactos de predicciones en lugar de repetir la inferencia.

### Localización de los resultados finales

Las rutas siguientes son relativas a `Resultados_Experimentos/` y se generan localmente al ejecutar los pipelines. No se distribuyen en Git los artefactos voluminosos.

| Ejecución / experimento | Artefactos principales |
| --- | --- |
| `eda_entrenamiento_brisc_definitivo/Resultados/comparar_modelos_congelados_11/` | `ranking_configuraciones.csv`, `configuracion_ganadora.json`, predicciones OOF y gráficos de CV. |
| `entrenamiento_final_brisc_definitivo/Resultados/entrenar_modelo_final_3/` | `modelo_final.pt`, `configuracion_modelo_final.json`, `historial_entrenamiento.csv`, `resumen_entrenamiento.json` y gráfica de pérdida. |
| `evaluacion_final_brisc_definitiva/Resultados/evaluar_clasificadores_3/` | `metricas_globales.csv`, `metricas_por_clase.csv`, `metricas_deteccion_tumoral.csv`, `sensibilidad_costes.csv`, `errores_clasificacion.csv`, `predicciones/`, resultados detallados y gráficos. |
| `evaluacion_final_brisc_definitiva/Resultados/evaluar_por_subgrupos_4/` | `soportes_subgrupos.csv`, `metricas_subgrupos.csv`, `metricas_por_clase_subgrupo.csv`, `metricas_deteccion_subgrupos.csv` y gráficos. |

#### Exportaciones ZIP

Los ZIP de `Resultados_Experimentos/` sirven para consultar los resultados y su trazabilidad. Para reutilizar artefactos en otros pipelines, usa las ejecuciones locales completas.

| Ejecución | ZIP |
| --- | --- |
| Auditoría de la BD original | [auditoria_brisc_definitiva.zip](Resultados_Experimentos/auditoria_brisc_definitiva.zip) |
| Auditoría de la BD depurada | [auditoria_brisc_depurado.zip](Resultados_Experimentos/auditoria_brisc_depurado.zip) |
| EDA y comparación de modelos | [eda_entrenamiento_brisc_definitivo - comprimido.zip](Resultados_Experimentos/eda_entrenamiento_brisc_definitivo%20-%20comprimido.zip) |
| Entrenamiento definitivo | [entrenamiento_final_brisc_definitivo - comprimido.zip](Resultados_Experimentos/entrenamiento_final_brisc_definitivo%20-%20comprimido.zip) |
| Evaluación final y subgrupos | [evaluacion_final_brisc_definitiva.zip](Resultados_Experimentos/evaluacion_final_brisc_definitiva.zip) |

El ZIP del EDA omite los resultados de `preprocesar_imagenes` y los embeddings de `comparar_modelos_congelados`. Conserva el ranking, las predicciones OOF y los registros de reproducibilidad.

Por el límite de tamaño de GitHub, el ZIP del entrenamiento definitivo omite los resultados de dos pasos de `importar_artefactos`:

- **ID 1.** `configuracion_ganadora` (JSON del experimento 11 de la ejecución de EDA y comparación).
- **ID 2.** `dataset_preprocesado` (CSV), `configuracion_preprocesamiento` (JSON) e `imagenes_preprocesadas` (directorio del experimento 9 de esa misma ejecución, correspondiente a ConvNeXt).

Estos artefactos se pueden recuperar de la ejecución anterior siguiendo el [orden de reproducción del proyecto](#orden-de-reproducción-del-proyecto). La exclusión solo afecta al ZIP publicado en GitHub. La ejecución original y los resultados científicos del entrenamiento definitivo se conservan íntegros.

### Pruebas

```bash
python -m pytest -q --basetemp .pytest_cache/brisc-tests
```

La última verificación de la fase final completó 45 pruebas. Las pruebas sintéticas verifican los contratos, el cálculo de métricas, el preprocesamiento, los gráficos y los flujos de integración sin utilizar el test oficial, incluida la recuperación del checkpoint y el análisis por subgrupos a partir de predicciones sin acceso al modelo. Para verificar por separado los pesos oficiales de los backbones:

```bash
python scripts/verificar_backbones.py --dispositivo cuda
```

Puede utilizarse `--dispositivo cpu` si no se dispone de CUDA.

## 7. Reproducibilidad y trazabilidad

Cada ejecución genera un directorio de resultados con una estructura similar a:

```text
Resultados_Experimentos/<ejecucion>/
├── parametros_pipeline.json
├── reproducibilidad.json
├── resultados_pipeline.json
├── informe_ejecucion.md
└── Resultados/
    └── <tipo_experimento>_<id>/
        ├── resultados.json
        ├── graficos/
        └── ...
```

| Archivo | Información |
| --- | --- |
| `parametros_pipeline.json` | Configuración efectiva de la ejecución, parámetros, semillas y dependencias. |
| `reproducibilidad.json` | Fecha UTC, versión y ejecutable de Python, versiones de librerías, hardware (CPU, GPU, CUDA, VRAM), commit Git y estado de modificaciones locales, huellas del dataset y manifiesto, inventario de archivos y configuración de determinismo. |
| `resultados_pipeline.json` | Resultados de los experimentos, estados, duración y referencias a artefactos publicados. |
| `informe_ejecucion.md` | Resumen legible de la ejecución. |
| `Resultados/<tipo>_<id>/resultados.json` | Registro individual y descriptores de los artefactos del experimento. |

La semilla global es 42. Las semillas específicas y las derivadas por fold permiten controlar la aleatoriedad. El CSV de asignaciones conserva el fold de validación de cada imagen de train, de modo que todas las configuraciones comparten exactamente las mismas particiones. Los contratos de preprocesamiento y los checkpoints registran la procedencia y las huellas de los pesos cuando corresponde.

Las huellas SHA-256 permiten identificar los datos y comprobar la integridad de los artefactos. La identidad de la BD depurada y de su manifiesto CSV queda registrada en las ejecuciones. La reproducibilidad exacta también depende de las versiones de las librerías, el hardware y las operaciones numéricas utilizadas; una semilla fija no garantiza por sí sola resultados idénticos entre plataformas.

## 8. Organización del repositorio

```text
.
├── main.py                 # Punto de entrada del framework
├── requirements.txt        # Dependencias
├── configuraciones/        # Pipelines JSON
├── models/                 # Modelos de configuración y contratos
├── src/                    # Framework, experimentos y utilidades
├── scripts/                # Manifest, depuración y verificaciones
├── decisiones/             # Decisiones metodológicas
├── tests/                  # Pruebas automatizadas
├── brisc_manifest/         # Manifiesto canónico original
├── brisc_manifest_original/# Manifiesto de referencia
└── datos/                  # BD depurada, manifiestos y exclusiones
```

Las decisiones metodológicas se documentan en `decisiones/`:

- [DEC-001 — Protocolo experimental](decisiones/DEC-001_protocolo_brisc.md).
- [DEC-002 — Selección de la métrica BMC](decisiones/DEC-002_seleccion_bmc_brisc.md).
- [DEC-003 — Depuración de BRISC](decisiones/DEC-003_depuracion_brisc.md).
- [DEC-004 — Selección del modelo definitivo](decisiones/DEC-004_seleccion_modelo_final_brisc.md).

La memoria final en PDF y los notebooks de la entrega complementarán esta guía de ejecución. La memoria recogerá el desarrollo completo del análisis científico.

## 9. Limitaciones

BRISC no proporciona identificadores de pacientes que permitan garantizar su independencia entre particiones. La detección mediante SHA-256 identifica duplicados binarios, no duplicados perceptuales ni cortes diferentes de un mismo paciente. El dataset conserva cinco grupos de duplicados internos de test, dos de ellos con conflictos de plano, y posibles sesgos relacionados con las características técnicas de las imágenes. Los subgrupos pequeños y las diferencias de composición diagnóstica limitan las comparaciones. Las probabilidades del modelo no están clínicamente calibradas y se observan errores incluso con puntuaciones elevadas. Los resultados son descriptivos a nivel de imagen y no constituyen una validación clínica ni externa. Como trabajo futuro se plantea investigar la separación entre glioma y meningioma, los formatos minoritarios, la independencia por paciente, la calibración y la generalización a otros centros o datasets.

## 10. Declaración de uso de inteligencia artificial

Durante el desarrollo de este proyecto se han utilizado herramientas de inteligencia artificial generativa, concretamente ChatGPT y ChatGPT Work, como apoyo en diferentes fases del trabajo.

**ChatGPT Work** se ha utilizado principalmente como herramienta de asistencia a la programación. El diseño de los experimentos, la definición de sus funcionalidades, las decisiones sobre su funcionamiento interno y la metodología experimental han sido dirigidos por mí, utilizando esta herramienta como apoyo para implementar el código, detectar errores y realizar comprobaciones de funcionamiento. Durante este proceso, he establecido los requisitos técnicos y las pautas de desarrollo que debía seguir la implementación.

**ChatGPT** se ha utilizado como herramienta de consulta y apoyo al razonamiento, permitiendo explorar diferentes alternativas metodológicas, contrastar planteamientos, interpretar los resultados experimentales y valorar las ventajas y limitaciones de las distintas soluciones. Las propuestas obtenidas se han considerado de forma crítica, manteniendo mi propio criterio en la toma de decisiones y en la selección de la metodología definitiva.

Asimismo, se ha utilizado ChatGPT como apoyo para estructurar, revisar y mejorar la redacción de la memoria y de los archivos README, con el objetivo de facilitar la comprensión del proyecto y de los resultados obtenidos.

El uso de estas herramientas ha servido para agilizar el desarrollo y facilitar el análisis, manteniendo bajo mi responsabilidad la dirección del proyecto, las decisiones metodológicas y técnicas, la selección del modelo definitivo y las conclusiones presentadas.
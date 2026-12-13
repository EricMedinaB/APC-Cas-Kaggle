# Experimentos de Cas Kaggle

Cas Kaggle integra el EDA y el entrenamiento de BRISC mediante el importador y el grafo del framework. La sección final de ensembles describe un contrato histórico de alopecIA.

## Contratos del EDA

Cada clave es el nombre del archivo con su extensión o el nombre del directorio. Todos los experimentos publican `graficos` de tipo `directorio`.

| Tipo | Claves CSV | Claves JSON |
| --- | --- | --- |
| `auditoria_calidad` | `inventario_auditado`, `incidencias_calidad` | `duplicados_exactos`, `resumen_auditoria` |
| `estadisticas_bd` | — | `estadisticas_generales`, `distribuciones_diagnosticos_planos`, `estratificacion`, `estadisticas_resoluciones`, `estadisticas_proporciones`, `estadisticas_tamanos_archivos`, `completitud_metadatos`, `resumen_estadisticas` |
| `extraer_caracteristicas` | `caracteristicas_imagenes` | `estadisticas_caracteristicas`, `resumen_caracteristicas` |
| `correlaciones` | — | `correlaciones_numericas`, `asociaciones_categoricas`, `asociaciones_numericas_categoricas`, `correlaciones_por_plano`, `correlaciones_resolucion_comun`, `resumen_correlaciones` |
| `generar_particiones` | `asignaciones_particiones` | `resumen_particiones` |

- El inventario de calidad cruza las rutas observadas y declaradas e incluye metadatos físicos, legibilidad y estado. Una incidencia es un hecho con su propia severidad. Una imagen puede acumular varias. Los grupos de duplicados se identifican con el hash físico de los bytes.
- Los descriptivos técnicos se agrupan por split, diagnóstico, plano y sus combinaciones. Las tablas conservan el conjunto completo de resoluciones y proporciones. Las figuras usan una selección común de categorías frecuentes.
- El CSV visual tiene una fila por imagen de train. Contiene `relative_path` y los descriptores visuales. Los huecos se representan como campos CSV vacíos. Los JSON incluyen cobertura y ejemplos deterministas del conjunto de entrenamiento.
- Las asociaciones numéricas incluyen el soporte de cada pareja. Las categóricas incluyen ambas distribuciones condicionadas. Los tamaños de efecto se acompañan de estadísticas de grupo.
- El CSV de folds contiene `relative_path` y `fold`, numerado desde cero. Para una iteración, ese número identifica las imágenes de validación y los demás números identifican su complemento de entrenamiento.

Las figuras de estadísticas distinguen el target y la geometría de train de la comparación descriptiva de los splits oficiales. Los mapas de resolución y proporción muestran los recuentos y porcentajes en celdas que representan al menos el 5 % de la fila. El denominador es el total de imágenes de ese diagnóstico y split. Las barras de orientación usan las imágenes del diagnóstico con dimensiones válidas e indican ese número junto a cada clase.

Las rutas y parámetros comunes están documentados en el [README principal](../../README.md). El [protocolo DEC-001](../../decisiones/DEC-001_protocolo_brisc.md) fija las definiciones y el tratamiento de los valores ausentes.

## ExperimentoImportarArtefactos

**Tipo** `importar_artefactos`.

### Qué hace

Copia archivos o directorios publicados por un experimento de una ejecución anterior. Úsalo para reutilizar un CSV de características de BRISC, un contrato JSON u otra salida registrada y asignarle una clave en el pipeline actual.

### Entradas

Lee la carpeta indicada en `ruta_run_origen`. Debe contener `parametros_pipeline.json` y el registro `Resultados/<tipo>_<id>/resultados.json` del productor, con estado `exitoso` o `con_fallos`. Cada recurso debe figurar entre sus artefactos correctos, tener el tipo solicitado y resolverse dentro de la carpeta de origen. La importación obtiene sus recursos de ese registro y funciona sin alias de entrada.

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `ruta_run_origen` | Ruta | Sí | — | Directorio de la ejecución anterior. Si es relativa, se interpreta desde el JSON de configuración. Se rechazan cadenas vacías. |
| `id_experimento_origen` | Entero | Sí | — | ID no negativo del productor en la ejecución anterior. |
| `artefactos_a_importar` | Lista de objetos | Sí | — | Al menos una solicitud. Las claves de origen deben ser únicas entre sí, igual que las claves de salida. |
| `artefactos_a_importar[].clave_origen` | Cadena | Sí | — | Clave publicada en el registro anterior. Debe tener al menos un carácter. |
| `artefactos_a_importar[].clave_salida` | Cadena | Sí | — | Clave para el pipeline actual. Empieza por una letra ASCII o un dígito y admite además guiones y guiones bajos. |
| `artefactos_a_importar[].tipo` | Cadena | Sí | — | Tipo exacto del descriptor original, por ejemplo `npz` o `csv`. Debe tener al menos un carácter. |

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| Cada `clave_salida` | El formato original, con el `tipo` solicitado | Una salida prevista por solicitud. Se publica si la copia se verifica. | Copia en `artefactos_importados/<clave_salida><extensión>` para archivos, o en `artefactos_importados/<clave_salida>/` para directorios. Los metadatos incluyen SHA-256 y procedencia. |

### Reutilizar características BRISC

En la configuración definitiva, sustituye el paso 3 por un importador y conserva su conexión con el paso 4. La ruta es relativa al JSON que contiene este fragmento. El SHA-256 del CSV importado se comprueba junto con las huellas del dataset y del manifest de la ejecución actual.

```json
{
  "id": 3,
  "type": "importar_artefactos",
  "ruta_run_origen": "../Resultados_Experimentos/eda_previa",
  "id_experimento_origen": 3,
  "artefactos_a_importar": [
    {"clave_origen": "caracteristicas_imagenes", "clave_salida": "caracteristicas_imagenes", "tipo": "csv"}
  ]
}
```

### Consideraciones importantes

- Cada importador lee un único productor de una ejecución del framework. Para varios productores o ejecuciones, declara varios importadores. Un archivo suelto requiere haber sido previamente registrado como artefacto de esa ejecución.
- Se calcula SHA-256 de origen y copia. Si el descriptor registraba un hash, se comprueba también ese valor. Cuando el hash original falta, la comprobación confirma la integridad de la copia respecto al recurso disponible en ese momento. Los enlaces simbólicos dentro de un directorio importado se rechazan.
- Se puede trasladar una ejecución con ruta original absoluta si se conserva su estructura. La operación copia los recursos solicitados. Las rutas a imágenes externas contenidas dentro de un NPZ o un contrato conservan su valor original y deben seguir siendo válidas para el consumidor.
- Las solicitudes se procesan individualmente. Un tipo incorrecto, una clave ausente o un hash distinto se registra en `artefactos_fallidos`. Si el registro del productor es inaccesible o incompatible, falla el paso entero.

## Entrenamiento BRISC

Cada colección usa `relative_path` como identidad y procede del manifest indicado en la configuración común. El pipeline de comparación importa las asignaciones del EDA. Las baselines y los cuatro preprocesadores dependen de esas asignaciones. La comparación consume las asignaciones y las tres salidas principales de cada perfil. El ajuste final importa la configuración ganadora y las tres salidas del perfil seleccionado. Los artefactos se resuelven desde sus descriptores.

### Baselines

`baselines` admite el alias `asignaciones_particiones` de tipo CSV. Los parámetros son los comunes del framework. En cada fold se ajusta un DummyClassifier por frecuencia y un KNN de cinco vecinos uniformes con distancia euclídea y búsqueda brute force en CPU. El KNN usa píxeles en gris a 64 × 64, corrección EXIF, resize proporcional, padding centrado de media individual y escalado a [0, 1]. Cada vector tiene 4.096 componentes. Tras el CV se ajustan las referencias de nuevo sobre todo train.

| Artefacto | Formato | Contrato |
| --- | --- | --- |
| `mayoritaria` | JSON | Clase fija, vocabulario, soporte de train y procedencia |
| `knn` | Joblib | Diccionario de versión 1 con el `pipeline` ajustado, vocabulario y procedencia. `pipeline.predict_proba(rutas)` conserva la geometría y escalado del ajuste. |
| `resumen_baselines` | JSON | Configuraciones fijas, ranking y cobertura de ajuste |
| Salidas comunes de CV | Varios | Resultados por fold, OOF, sensibilidad y figuras |

Joblib solo debe cargar modelos de procedencia fiable. Ejemplo de dependencia en [entrenamiento_brisc.json](../../configuraciones/entrenamiento_brisc.json).

### Preprocesar imágenes

`preprocesar_imagenes` recibe `asignaciones_particiones`. Conserva `backbone`, `pesos`, `resolucion` (224 por defecto), `num_workers`, `generar_muestras_visuales` y `numero_muestras_visuales`. Verifica el SHA-256 de cada JPEG de train. El contrato fija corrección EXIF, RGB, resize proporcional, padding medio por imagen y normalización de los pesos. Las medias y los tamaños redondean los empates al par. El padding sobrante se deposita a derecha y abajo. ViT-B/16 requiere 224 × 224 y DINOv2 múltiplos de 14. ConvNeXt requiere al menos 32 píxeles por eje.

| Artefacto | Formato | Contrato |
| --- | --- | --- |
| `dataset_preprocesado` | CSV | `relative_path,processed_path,sha256_procesado`. Las rutas de PNG son relativas al directorio de imágenes. |
| `configuracion_preprocesamiento` | JSON | Versión 4, perfil, pesos, normalización, procedencia y huellas del índice y del directorio |
| `imagenes_preprocesadas` | Directorio | PNG RGB de 8 bits con identidad verificable |
| `geometria_imagenes` | JSON | Dimensiones originales, corregidas y redimensionadas, color y padding por borde |
| `graficos` | Directorio opcional | Pares original-preparada seleccionados de train |

La plantilla activa ocho pares original–preparada por perfil. La selección determinista prioriza cuadrados de 512 × 512, otros cuadrados, verticales y horizontales. Después amplía la cobertura de diagnósticos y planos entre los candidatos. Cada par muestra las dimensiones. La extracción posterior escala y normaliza una vez. Los tres primeros artefactos pueden importarse bajo alias distintos. El lector comprueba huellas, tipos, esquema, relación uno a uno y cobertura exacta. Los hashes y la versión impiden mezclar contratos NPZ heredados con colecciones nuevas. Véanse los pasos 3–6 de [entrenamiento_brisc.json](../../configuraciones/entrenamiento_brisc.json).

### Comparar modelos congelados

`comparar_modelos_congelados` recibe las asignaciones y una entrada por perfil con `id`, `backbone`, `pesos` opcional y los alias de índice, contrato e imágenes. Puede ajustar el tamaño de lote de extracción, dispositivo y workers. Se conservan `clasificadores`, `grid_entrenamiento`, `guardado_modelos`, `guardar_embeddings` y `graficos`. El grid de referencia expande 48 configuraciones y usa 240 ajustes con cinco folds. Las cuatro arquitecturas comparan extractores visuales de transfer learning. Linear mide la separabilidad de los embeddings congelados y MLP añade una transformación no lineal.

El backbone se congela y permanece en `eval()`. Por fold, se inicializan cabeza y AdamW nuevos con la semilla efectiva más el índice del fold, y se ajustan durante épocas fijas. El ranking minimiza la media BMC entre folds completos. F1 macro y luego ID determinista resuelven los empates exactos. El parámetro de guardado selecciona directamente de ese ranking. Se publica el coste OOF agrupado como estimación diferente. Las configuraciones con folds pendientes o fallidos quedan fuera del ranking. El resumen distingue ajustes completos, incompletos y fallidos sin folds completados. Indica el motivo de los fallos y la cobertura por backbone. Si hay una ganadora en una comparación parcial, se publica con un indicador de cobertura en los metadatos del artefacto. El paso 7 de [entrenamiento_brisc.json](../../configuraciones/entrenamiento_brisc.json) contiene el ejemplo completo.

| Salidas de CV | Formato y contenido |
| --- | --- |
| `resultados_folds`, `ranking_configuraciones` | CSV de métricas por fold y configuraciones completas ordenadas |
| `resultados_detallados` | JSON con métricas por clase, matrices, contribuciones, resultados OOF, tiempos e historial de ajuste cuando procede |
| `predicciones_oof` | Directorio de NPZ versión 1. Cada archivo incluye rutas, fold, etiquetas reales y predichas, vocabulario y probabilidades. Las cabezas incluyen logits. |
| `sensibilidad_costes` | CSV con costes y posiciones para penalizaciones 1, 2, 5 y 10 |
| `graficos` | Ranking y dispersión BMC, métricas y detección, matrices y ROC OOF. Se muestran los ganadores de cada escenario de costes. La comparación neuronal añade las mejores Linear y MLP por backbone, curvas de pérdida, brecha train–validación y tiempos de extracción y CV. |

El comparador añade `resumen_comparacion` y `configuracion_ganadora` en JSON. La configuración ganadora fija arquitectura, hiperparámetros, perfil, huella del contrato, revisión y SHA-256 de los pesos, vocabulario y resultado de CV. La plantilla activa `embeddings`. Publica un NPZ por perfil único con rutas originales, matriz float32, pesos, preprocesamiento y procedencia. Varias entradas que comparten perfil reutilizan el mismo archivo. `checkpoints` contiene las cabezas de los folds retenidos. La estructura de directorio permite conocer los folds durante la ejecución sin relajar las salidas previstas. El [protocolo DEC-002](../../decisiones/DEC-002_seleccion_bmc_brisc.md) define BMC y sus límites.

### Entrenar modelo final

`entrenar_modelo_final` consume `configuracion_ganadora` y los artefactos `dataset_preprocesado`, `configuracion_preprocesamiento` e `imagenes_preprocesadas` de la misma colección. Admite dispositivo y número de workers. Comprueba identidad y cobertura de train, correspondencia de las huellas, contrato, geometría, vocabulario, hiperparámetros y pesos. Recupera los pesos verificados de la caché local, calcula los embeddings de todo train y ajusta una cabeza nueva con la misma rutina usada en CV.

Publica `modelo_final.pt` (checkpoint versión 4), `configuracion_modelo_final.json`, `historial_entrenamiento.csv`, `resumen_entrenamiento.json` y `graficos/`. El checkpoint guarda el estado de la cabeza y una referencia verificable a los pesos congelados. `cargarCheckpoint` reconstruye ambos módulos con los archivos locales, incluido el código DINOv2 de la revisión fijada cuando corresponda. La curva de pérdida describe el ajuste de todo train. Véase [entrenamiento_final_brisc.json](../../configuraciones/entrenamiento_final_brisc.json).

## Evaluación final BRISC

### Evaluar clasificadores

El paso 3 de [evaluacion_final_brisc.json](../../configuraciones/evaluacion_final_brisc.json) consume `modelo_final` (PT v4, reajustado y con fold nulo), `configuracion_modelo_final` (JSON), `mayoritaria` (JSON) y `knn` (Joblib local de confianza). Comprueba las huellas de cada fuente, su procedencia común (dataset, manifest y asignaciones de train) y la identidad de la configuración dentro del checkpoint. Sus opciones operativas son `batch_size`, `dispositivo_calculo` y `num_workers` (solo lectura por lotes de la red).

Se ordenan las filas oficiales de test por ruta relativa. Los JPEG para la red se verifican y preparan en memoria con la misma corrección EXIF, geometría, padding y normalización que los PNG de train. El backbone congelado y la cabeza se cargan una vez y se ejecutan sin gradientes. KNN usa el pipeline serializado con una búsqueda de vecinos por imagen y conserva el desempate de su vocabulario. La mayoritaria lee la clase fija y genera probabilidades one-hot. Se conserva cada ruta oficial, incluidos los duplicados internos. Ningún modelo se ajusta durante la evaluación.

| Artefacto | Contenido |
| --- | --- |
| `predicciones` | Directorio de tres NPZ v1 con `relative_path`, `y_true`, `y_pred`, `probabilidades`, `vocabulario`, `metadata` y logits de la red. Huellas, configuración y procedencia por modelo. |
| `resumen_evaluacion`, `resultados_detallados` | JSON de cobertura, métrica y matriz de costes, matrices absolutas y por clase real, métricas, costes, distribuciones de errores y puntos ROC/PR. |
| `metricas_globales`, `metricas_por_clase`, `metricas_deteccion_tumoral` | CSV con BMC, accuracy, balanced accuracy, precisión, recall, F1, F2, especificidad, AUROC, AP, soportes y denominadores, así como sensibilidad tumoral y por tipo, omisiones, falsas alarmas y discriminación binaria. |
| `sensibilidad_costes` | CSV de BMC para costes 1, 2, 5 y 10 sobre las mismas decisiones. El coste 5 se mantiene como principal. |
| `errores_clasificacion`, `comparacion_errores` | CSV de errores por ruta, probabilidad, contexto, coste individual y contribución a BMC. Recuentos de aciertos y errores compartidos. |
| `graficos` | Directorios por modelo y comparaciones. Se publican matrices absolutas y normalizadas, contribuciones BMC, métricas globales, por clase y binarias, ROC/PR, sensibilidad de costes, tipos de error, y galerías. Las galerías muestran hasta ocho ejemplos por tipo, ordenados por probabilidad del error descendente y ruta ascendente. |

BMC normaliza por la clase real y da el mismo peso a cada una de las cuatro clases. La decisión binaria agrupa la etiqueta predicha en tumor/no tumor. La puntuación `1 − P(no_tumor)` solo se usa para ROC y PR binarias. Average Precision integra por escalones de recall. Las curvas conservan puntos, prevalencia y soportes mediante el JSON detallado. Los resultados son descriptivos y no intervienen en umbrales, calibración o selección.

### Evaluar por subgrupos

El paso 4 depende exclusivamente de las predicciones publicadas por el paso 3 y del manifest del contexto. Valida la huella del directorio, procedencia, cobertura exacta, vocabulario y etiquetas por `relative_path`. Reutiliza probabilidades y predicciones, incluso si se han retirado los checkpoints. Este experimento no lee ni decodifica imágenes. El framework calcula las huellas del dataset al iniciar cada pipeline.

- **Planos** axial, coronal y sagital, con 398, 305 y 297 imágenes oficiales.
- **Resolución original** 512 × 512 (761 imágenes) y otras (239). El segundo subconjunto carece de gliomas.
- **Orientación geométrica** cuadrada (824), vertical (153) y horizontal (23). La última solo contiene meningiomas.
- **Diagnóstico × plano** 12 combinaciones, con soporte, recall, sensibilidad de detección y omisiones, o falsas alarmas en no_tumor.

| Artefacto | Contenido |
| --- | --- |
| `resumen_subgrupos`, `resultados_detallados` | JSON de procedencia, composición, métricas, matrices y curvas definidas. |
| `soportes_subgrupos`, `metricas_subgrupos` | CSV con composición, avisos de soporte reducido y resultados globales por combinación. |
| `metricas_por_clase_subgrupo`, `metricas_deteccion_subgrupos` | CSV con recuentos, tasas, denominadores y avisos. |
| `graficos` | Comparación de soportes, métricas, recall, errores, matrices y curvas por plano y resolución, y mapas diagnóstico × plano. |

Una fila de matriz con soporte cero conserva sus recuentos a cero y su normalización indefinida. BMC es indefinida si falta una clase real. Los promedios macro usan el vocabulario completo o quedan indefinidos. ROC y AP de discriminación requieren positivos y negativos, para evitar asignar AP trivial a un grupo de una sola clase. F1 y F2 se definen cuando existan positivos reales o predichos. El JSON utiliza `null`, el CSV conserva un campo vacío y las figuras indican N/D. Los soportes de 1–9 y 10–29 se señalan como muy reducidos o reducidos. Para ROC/PR se usa el menor soporte de positivos y negativos. El significado de `denominador` para una media macro es el soporte mínimo relevante.

## Contratos heredados de alopecIA

En las secciones siguientes se documentan dos consumidores aún ajenos a BRISC. Los contratos de NPZ por paciente, OOF v1 heredado y checkpoints antiguos siguen siendo específicos de esos consumidores. Las salidas BRISC no se conectan directamente a ellos.

## ExperimentoCompararEnsembles

`type: "comparar_ensembles"`

### Qué hace

Compara ensembles de diagnóstico por imagen en la fase de desarrollo sobre T del protocolo B2. En cada fold usa las probabilidades OOF de los miembros entrenados sin ese fold. Admite cambios de backbone, arquitectura del clasificador, semilla, hiperparámetros y preprocesamiento, y cualquier productor futuro que publique el mismo contrato. La comparación funciona sin imágenes, embeddings, NPZ de los folds, checkpoints PT, inferencia, entrenamiento ni calibración.

El ranking orienta la selección para las fases posteriores. El rendimiento observado corresponde a la comparación de desarrollo. La construcción de un predictor definitivo sobre todo T, la selección en V, la calibración en C y las evaluaciones independientes en I y E corresponden a sus etapas respectivas.

### Entradas y alineación

Declara un alias de dependencia de tipo `npz` por predictor. El NPZ usa el [formato de predicciones v1](#formato-de-predicciones-v1), con un solo predictor, eje de modelos de longitud uno, `fold_validacion`, rutas originales, pacientes, etiquetas clínicas y experimentales e índices respecto al vocabulario. Los metadatos identifican diagnóstico, mapping, unidad `imagen`, vocabulario y `oof_completa: true`. La arquitectura, el optimizador, los hiperparámetros y las semillas se muestran si el productor los publica. Los OOF históricos pueden aportar menos información descriptiva.

| Comprobación | Criterio |
| --- | --- |
| Cohorte | Mismo diagnóstico, mapping efectivo del diagnóstico, clases, folds y número de imágenes por fold. El paciente, las dos etiquetas y el fold deben coincidir para cada imagen. |
| Identidad | Rutas originales únicas, normalizadas a partir de la raíz publicada cuando existe. Los SHA-256 publicados del NPZ original de cada fold deben ser coherentes. Dos raíces de origen distintas requieren un SHA-256 del NPZ original en común. |
| OOF históricos | Para un fold con rutas originales vacías se requieren rutas procesadas inequívocas y evidencia del mismo NPZ procesado, mediante su SHA-256 y una raíz común o la identidad del artefacto cuando falta la raíz. |
| Orden | Las filas se reordenan respecto al candidato con más rutas originales disponibles, con desempate por ID. Las columnas se alinean respecto a su vocabulario. |
| Duplicados | La identidad de la salida se verifica por ruta o procedencia de importación. Dos ejecuciones independientes pueden producir las mismas probabilidades. |

El lector valida las dimensiones, los índices y la distribución de probabilidades. Descarta los OOF incompletos o inválidos y bloquea sus ensembles. Si los candidatos completos restantes discrepan y la cohorte común es indeterminada, el informe registra las incompatibilidades y el ranking queda sin posiciones. La política `blando` permite conservar las salidas parciales válidas y el motor aplica las demás políticas habituales.

### Parámetros

| Parámetro | Requisito o valor por defecto |
| --- | --- |
| `predictores` | Lista obligatoria de al menos dos objetos con `id` y `predicciones_oof`. El valor de `predicciones_oof` es un alias de `dependencias`. |
| `ensembles_explicitos` | Lista de objetos con `id` y al menos dos `miembros` distintos. Por defecto, lista vacía. |
| `combinaciones_automaticas` | Bloque opcional con `numero_predictores`, por ejemplo `[2, 3]`. Cada tamaño debe estar entre dos y el número de candidatos. Los tamaños repetidos se consolidan. |
| `evaluacion` | `metrica_seleccion: "auroc"`. Las doce métricas de clasificación compartidas, `calcular_brier_score` y `calcular_nll` están activadas por defecto en este experimento. Cada opción `calcular_*` puede desactivarse. |
| `graficos` | `habilitado: true` y `max_configuraciones: 20`. El límite se aplica a cada figura. |

Puedes usar ambas modalidades juntas. Los conjuntos de miembros son equivalentes bajo cualquier permutación. Se conserva la primera definición explícita de cada conjunto antes de enumerar las combinaciones automáticas con IDs `e001`, `e002`, etc. Los IDs deben ser únicos entre predictores y ensembles y ajustarse a `^[a-z0-9][a-z0-9_-]*$` con hasta 48 caracteres. `folds` se reserva como ID de ensemble por la clave `resultados_folds`. El número de combinaciones crece con los tamaños solicitados. El experimento anuncia el total y emite un aviso a partir de 100 ensembles, sin limitar la evaluación.

### Votación, métricas y diversidad

- La votación `soft_voting` promedia por clase los vectores completos de `probabilidades_originales` con el mismo peso. El ensemble y sus referencias individuales predicen por `argmax` en el vocabulario común.
- La evaluación de ensembles usa utilidades de métricas compartidas. Los agregados de CV guardan los valores por fold, media, desviación estándar muestral, mínimo, máximo y número de folds válidos. Los JSON conservan los resultados por clase y las matrices de confusión por fold y sumadas. Las métricas OOF conjuntas se calculan sobre todas las filas y se identifican por separado. La desviación estándar entre folds es descriptiva.
- El Brier Score multiclase promedia la suma de errores cuadrados por clase frente al vector one-hot, con escala de 0 a 2. En binario, esta convención equivale al doble de la formulación con la clase positiva. El NLL promedia `-log(max(p_real, 1e-15))`. El piso solo se aplica dentro del logaritmo. Ambos se minimizan y miden la calidad probabilística.
- El ranking usa la media por fold de la métrica principal y su dirección de optimización. Requiere que esté definida en todos los folds. Registra empates exactos y los resuelve por ID. Incluye posiciones globales y entre ensembles, mejores candidatos y la mejora respecto al mejor miembro individual comparable. Una mejora positiva siempre favorece al ensemble.
- La diversidad usa el total de imágenes OOF como denominador del desacuerdo de clases y de la coincidencia de errores simultáneos (`double-fault`). Pearson compara probabilidades de la misma clase y conserva el valor por clase y la media de los valores definidos. Las correlaciones de probabilidades constantes se guardan como `null`. Cada ensemble resume los pares distintos de sus miembros. La diversidad es descriptiva y el ranking utiliza la métrica principal.

Brier Score y NLL son opciones del contrato histórico de ensembles.

### Salidas

| Directorio | Archivos |
| --- | --- |
| `01_resultados_folds` | `resultados_folds.csv`, una fila por candidato y fold disponible, con métricas, recuentos, estado y referencias. |
| `02_resultados_ensembles` | `resultados_{id}.json` con composición, métricas, diversidad, ranking e incidencias. `predicciones_oof_{id}.npz` para cada ensemble evaluado con OOF válidos. |
| `03_comparacion_global` | `ranking_ensembles.csv` y `resumen_comparacion.json`, con resultados individuales, rankings, cohorte, matrices de diversidad y referencias a los artefactos. |
| `04_figuras` | `ranking_ensembles.png`, `comparacion_individuales_ensembles.png`, `rendimiento_folds.png` y `desacuerdo_predictores.png` si las figuras están activadas. |

Las salidas previstas suman `2 × ensembles distintos + 3`. Las figuras son auxiliares y se excluyen del registro de artefactos. Para un ensemble bloqueado se publica su JSON de diagnóstico y se registra su NPZ como fallido. Un ensemble evaluado con métrica principal indefinida conserva su NPZ.

El OOF del ensemble conserva las filas de referencia, el vocabulario común y las probabilidades agregadas en `probabilidades_originales` y `probabilidades_finales`. Representa los logits ausentes con `logits_disponibles = [False]` y valores NaN. `rutas_imagenes` y `rutas_imagenes_modelos` contienen las rutas de la referencia, identificada en `rutas_imagenes_referencia`. Los metadatos conservan los distintos preprocesamientos, configuraciones, referencias OOF y SHA-256 de los miembros. Los NPZ individuales se consultan en sus ubicaciones originales o importadas.

### Ejemplo de configuración

La comparación heredada requiere predicciones OOF de alopecIA con su contrato original.

El ejemplo evalúa cuatro predictores y anuncia 25 artefactos para once ensembles. Declara dos composiciones explícitas y genera diez automáticas, con un conjunto repetido. Puedes comprobar su configuración y el DAG con `python main.py --config configuraciones/ejemplo_comparar_ensembles.json --check`.

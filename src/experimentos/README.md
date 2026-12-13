# Experimentos de Cas Kaggle

Cas Kaggle integra el EDA y el entrenamiento de BRISC mediante el importador y el grafo del framework. Las secciones finales de ensembles y evaluación describen contratos históricos de alopecIA.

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

### Evaluación final pendiente

El futuro evaluador debe consumir el manifest y las referencias fijadas previamente. Deberá admitir el JSON de mayoritaria, el paquete Joblib y el checkpoint v4, aplicar la misma geometría por imagen para el modelo neural y reutilizar el contrato de etiquetas y métricas BRISC. Deberá generar análisis de errores y resultados por diagnóstico, plano y geometría. Para los subgrupos sin una clase real se informará de la falta de soporte de la BMC completa. La comparación de referencias se dispone ya en CV. La decisión sobre presentar referencias adicionales en test debe quedar resuelta antes de abrir la evaluación final según el enunciado.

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
- La evaluación comparte las reducciones de `evaluar_clasificadores`. Los agregados de CV guardan los valores por fold, media, desviación estándar muestral, mínimo, máximo y número de folds válidos. Los JSON conservan los resultados por clase y las matrices de confusión por fold y sumadas. Las métricas OOF conjuntas se calculan sobre todas las filas y se identifican por separado. La desviación estándar entre folds es descriptiva.
- El Brier Score multiclase promedia la suma de errores cuadrados por clase frente al vector one-hot, con escala de 0 a 2. En binario, esta convención equivale al doble de la formulación con la clase positiva. El NLL promedia `-log(max(p_real, 1e-15))`. El piso solo se aplica dentro del logaritmo. Ambos se minimizan y miden la calidad probabilística.
- El ranking usa la media por fold de la métrica principal y su dirección de optimización. Requiere que esté definida en todos los folds. Registra empates exactos y los resuelve por ID. Incluye posiciones globales y entre ensembles, mejores candidatos y la mejora respecto al mejor miembro individual comparable. Una mejora positiva siempre favorece al ensemble.
- La diversidad usa el total de imágenes OOF como denominador del desacuerdo de clases y de la coincidencia de errores simultáneos (`double-fault`). Pearson compara probabilidades de la misma clase y conserva el valor por clase y la media de los valores definidos. Las correlaciones de probabilidades constantes se guardan como `null`. Cada ensemble resume los pares distintos de sus miembros. La diversidad es descriptiva y el ranking utiliza la métrica principal.

Brier Score y NLL se pueden activar también en `comparar_modelos_congelados`, `evaluar_clasificadores` y la evaluación de características por clasificación. En esos experimentos están desactivados por defecto. El contrato común `EvaluacionComparativa` valida la métrica principal de los experimentos de comparación.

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

## ExperimentoEvaluarClasificadores

**Tipo** `evaluar_clasificadores`. [Implementación](evaluacion_clasificadores/evaluar_clasificadores.py).

### Qué hace

Evalúa un predictor diagnóstico existente y, opcionalmente, lo compara con otros predictores sobre las mismas unidades. El modelo principal aporta el diagnóstico, el mapping clínico y el orden del vocabulario. Actualmente la unidad es la imagen. Se evalúan clasificadores binarios y multiclase con igual peso por imagen.

### Entradas

| Alias | Tipo | Contenido |
| --- | --- | --- |
| `modelo` | `json` o `pt` | Predictor principal obligatorio. |
| `evaluacion_npz` | `npz` | Conjunto de evaluación obligatorio, en el [contrato canónico](#npz-canónico). |
| `evaluacion_preprocesamiento` | `json` | Contrato del NPZ común. Se exige en ejecución para cada predictor de imágenes que utilice ese NPZ. |
| `baseline_<nombre>` | `json` o `pt` | Predictor de referencia opcional. Se admite cualquier número de alias distintos. |
| `evaluacion_baseline_<nombre>_npz` | `npz` | Conjunto específico para un baseline declarado. Por defecto utiliza `evaluacion_npz`. |
| `evaluacion_baseline_<nombre>_preprocesamiento` | `json` | Contrato del NPZ específico. Solo se admite si también se declara ese NPZ. Se exige si el baseline utiliza imágenes. |
| `calibrador`, `calibrador_baseline_<nombre>` | `json` | Calibrador externo vinculado al modelo indicado. |
| `umbral`, `umbral_baseline_<nombre>` | `json` | Regla binaria externa vinculada al modelo indicado. |

Las clases se interpretan con el mismo lector que usa el entrenamiento. Para D2, un mapping como `{"FAGA": "AGA", "MAGA": "AGA"}` agrupa esas etiquetas sin alterar el NPZ. El mapping de evaluación, si se publica para el diagnóstico seleccionado, debe ser semánticamente equivalente al del modelo. Los modelos históricos sin mapping usan las etiquetas clínicas interpretadas directamente. Las etiquetas ausentes, inválidas o fuera del vocabulario producen un error con el número de filas afectadas. Las clases del vocabulario se mantienen aunque falten en evaluación. Cada baseline debe compartir el diagnóstico, la unidad, las agrupaciones y el conjunto de clases. Su orden puede diferir.

Cada fila debe tener un `id_paciente` válido según la interpretación de metadatos del NPZ canónico. Un identificador ausente o inválido detiene la evaluación antes de generar predicciones. Varias imágenes pueden compartir el identificador de un mismo paciente.

Los NPZ con rutas distintas deben preservar las filas y su orden. Se comprueban todos los metadatos canónicos fila a fila. Cuando hay información de origen en el descriptor, se utiliza `procedencia.rutas_origen_por_procesada`. También se contrastan las rutas y los nombres deterministas que publica el preprocesador. Si la información disponible solo permite comprobar el orden de los metadatos, el resumen registra la limitación. En ese caso, dos imágenes del mismo paciente con metadatos idénticos podrían intercambiarse sin ser detectadas. Las rutas relativas comunes en raíces diferentes tampoco certifican los bytes de las imágenes.

La compatibilidad requiere resolución, formato de píxel, operaciones geométricas, interpolación, padding y normalización compatibles. La política de recorte del marco y los valores de sus perfiles compartidos deben coincidir. Los perfiles adicionales de un conjunto son admisibles. Las rutas, los hashes propios de cada conjunto, las versiones de bibliotecas y la identidad de los pesos pueden diferir si el tratamiento coincide. Para contratos históricos se usan la geometría y las operaciones que declaran y las convenciones del lector, como el escalado uint8 y el recorte central con lado corto. Una operación ausente que no pueda deducirse de esas convenciones impide acreditar la compatibilidad.

### Predictores, calibradores y regla de decisión

El JSON de clase mayoritaria de formato 1 asigna probabilidad 1 a su categoría guardada. Los checkpoints de cabeza lineal diagnóstica admiten el formato 1 con estado completo y el formato 2 con referencia a pesos oficiales. El formato 3 admite cabezas Linear y MLP mediante `metadata.clasificador` y conserva `metadata`, `estado_cabeza` y la configuración del backbone, exige `metadata.unidad_prediccion` y permite un `estado_backbone` completo o una referencia a los pesos. Un estado completo puede contener los pesos finales de un backbone ajustado. Los estados de optimizador, scheduler e historial se omiten en la inferencia.

`metadata.tipo_modelo` y `metadata.backbone` identifican la arquitectura. Los componentes adicionales de inferencia se declaran por nombre en el mapa opcional `metadata.componentes_inferencia`. Cualquier componente adicional activo, como LoRA, VPT o un agregador neuronal, se rechaza antes de restaurar el modelo. Una entrada con valor `null`, `false` o un objeto con `"activo": false` se considera desactivada. Los campos activos sin una función reconocida también se rechazan, tanto en el checkpoint como en `metadata`. Los datos auxiliares libres pueden guardarse en `entrenamiento` o `metadata_entrenamiento`. Estos bloques y los campos reconocidos de optimización, historial e hiperparámetros se omiten durante la inferencia.

`cargarPredictor()` de `utils_modelos.py` restaura los módulos conocidos y verifica las referencias de pesos según el formato heredado de cada checkpoint. El dispositivo se selecciona según los parámetros de ejecución. La mayoritaria funciona en CPU y sus predicciones solo requieren las filas del NPZ. El predictor neuronal decodifica las imágenes por lotes, convierte a RGB si hace falta, escala a `[0, 1]` y normaliza con el contrato incluido en el checkpoint. El predictor mayoritario se puede evaluar con un NPZ canónico y sin un JSON de preprocesamiento. Para los predictores neuronales, el evaluador verifica el SHA-256 del NPZ contra su contrato, resuelve la raíz de ese par y contrasta el tratamiento con el checkpoint antes de inferir. Cada baseline aplica esa comprobación a su propio par de entradas o al par común cuando comparte el NPZ. El resumen registra las fuentes utilizadas y el SHA-256 del JSON.

`PredictorBase.predecir()` entrega los identificadores de las unidades, el vocabulario interno, las probabilidades originales y los logits disponibles. `CalibradorBase` define `ajustar()` para otros experimentos y `calibrar()` para inferencia. El contrato de calibración v1 contiene `tipo_calibrador`, `tipo_entrada`, `predictor`, `parametros` y `procedencia_ajuste`. El bloque `predictor` indica `sha256_predictor`, `diagnostico`, `vocabulario` en orden interno y `unidad_prediccion`. La huella incluye el comportamiento de la mayoritaria o la arquitectura, los estados y la referencia de pesos efectivos. Mantiene su valor al añadir el calibrador o la regla al checkpoint. Los métodos concretos se incorporan al registro de constructores de `utils_calibracion.py`. En esta versión el registro de métodos concretos está vacío.

Los dos contratos opcionales se pueden incluir como `calibrador` y `regla_decision` en el checkpoint o su `metadata`, o en sendos JSON externos. Un componente interno y externo del mismo tipo produce un error. La calibración se aplica una sola vez en el orden del predictor. Un método que requiera logits necesita un predictor que los produzca.

La regla implícita es argmax, con empate a favor de la primera clase del vocabulario interno. Una regla explícita v1 declara `metodo: "threshold_binario"`, `predictor`, `clase_positiva`, `umbral` en `[0, 1]`, `operador` (`>=` o `>`) y `espacio` (`probabilidades_originales` o `probabilidades_calibradas`). El bloque `predictor` se puede obtener con `cargarPredictor(artefacto, "cpu").identidad.model_dump(mode="json")`. El espacio calibrado exige el `sha256_calibrador` del calibrador efectivo, calculado sobre su contrato JSON canónico. La clase positiva se busca por nombre. Los umbrales se aplican después de calibrar. Un cambio de espacio, clase, predictor o calibrador exige una regla compatible. Después de decidir, las columnas de salidas y los índices se alinean al vocabulario del modelo principal.

### Parámetros

| Parámetro | Valor por defecto | Uso |
| --- | --- | --- |
| `batch_size` | `32` | Tamaño positivo de lote para la inferencia neuronal. |
| `dispositivo_calculo` | `"auto"` | CUDA cuando está disponible y CPU en otro caso. También acepta `"cpu"` y `"cuda"`. |
| `num_workers` | `0` | Procesos de lectura de imágenes. Cero carga en el proceso principal. |
| `modalidades_evaluacion` | `["imagen"]` | Una o más modalidades distintas de la tabla siguiente. |
| `bootstrap` | `null` | Opciones de intervalos y comparaciones apareadas. |
| `calcular_<métrica>` | `true` | Un interruptor para cada clave de métrica de la tabla de salidas. |
| `seed_especifica` | `null` | Hereda la semilla global del pipeline. |
| `dependencias` | Obligatorio | Declara al menos los dos alias requeridos. |

### Salidas y gráficos

Se prevén 14 artefactos con las doce métricas predeterminadas. `predicciones` y `resumen_evaluacion` se prevén siempre. Cada métrica habilitada añade un JSON v1 con los resultados de los modelos disponibles, el vocabulario, diagnóstico y estado de la comparación. `paciente_agregado` declara además `predicciones_paciente`. Las figuras PNG se guardan en `graficos/`. El parámetro `mostrar_imagenes` controla su visualización durante la ejecución. Las dependencias del DAG consumen los JSON o NPZ.

| Clave del JSON | Resultados | Figuras |
| --- | --- | --- |
| `accuracy`, `balanced_accuracy`, `mcc` | Un valor global por modelo. | Barras comparativas. |
| `precision`, `recall`, `especificidad`, `f1`, `average_precision` | Por clase y macro. | Barras agrupadas por clase y modelo, con el macro. |
| `auroc`, `auprc` | Áreas por clase y macro, coordenadas, umbrales y punto operativo si es definible. | Curvas superpuestas por clase y barras de áreas, con el macro. |
| `vpn` | Valor predictivo negativo por clase. | Barras agrupadas por clase y modelo. |
| `matriz_confusion` | Recuentos absolutos y proporciones por clase real. | Mapas de calor de ambas matrices para cada modelo. |
| `resumen_evaluacion` | Configuración, fuentes y SHA-256, modelos, muestras, métricas, figuras, tiempos, dispositivo, incidencias y publicaciones. | `comparativa_general.png` reúne los resultados globales y macro ya calculados, si existen. |

Las métricas por clase utilizan One-vs-Rest. Accuracy mide la proporción de aciertos y balanced accuracy promedia las sensibilidades de todo el vocabulario. Con verdaderos positivos `VP`, falsos positivos `FP`, falsos negativos `FN` y verdaderos negativos `VN`, la precisión es `VP/(VP+FP)`, la sensibilidad `VP/(VP+FN)`, la especificidad `VN/(VN+FP)`, el F1 `2·VP/(2·VP+FP+FN)` y el VPN `VN/(VN+FN)`.

AUROC y las métricas PR usan las probabilidades finales. ROC integra tasa de verdaderos positivos frente a tasa de falsos positivos y toma como referencia la diagonal. AUPRC trapezoidal integra precisión frente a sensibilidad por trapecios, con el extremo de precisión 1 y sensibilidad 0. Average Precision pondera la precisión de cada escalón por el incremento de sensibilidad. Con puntuaciones constantes y prevalencia positiva `p`, AUPRC trapezoidal puede dar `(1+p)/2` mientras Average Precision da `p`. Para estudiar la discriminación frente a referencias constantes, utiliza Average Precision y la prevalencia de la población evaluada, ponderada cuando corresponde. La curva PR identifica los dos valores, la prevalencia y las puntuaciones constantes.

La leyenda de cada curva identifica el punto operativo calculado a partir de las decisiones finales y distingue entre argmax y umbral binario. En multiclase, el punto de argmax puede quedar fuera de la curva One-vs-Rest. La curva se obtiene al variar un umbral sobre la puntuación de una sola clase, mientras que argmax compara a la vez las puntuaciones de todas las clases.

Los denominadores cero y las filas normalizadas sin muestras generan `null` en el JSON y N/D en los gráficos. ROC requiere positivos y negativos, mientras que AUPRC y Average Precision requieren positivos. Un macro se marca como indefinido si alguna clase necesaria es indefinida. El JSON registra los motivos. El MCC multiclase usa la convención de scikit-learn y devuelve 0 si el denominador se anula. En ROC, el primer umbral `null` representa el extremo superior infinito. En PR, el punto sintético de precisión 1 y sensibilidad 0 carece de umbral.

### Modalidades y soporte por paciente

| Modalidad | Población y contribución |
| --- | --- |
| `imagen` | Una predicción y peso unitario por imagen elegible. |
| `imagen_ponderada_paciente` | Una predicción por imagen con peso `1 / n`, donde `n` es el número de imágenes elegibles de su paciente. Cada paciente aporta un peso total de uno. |
| `paciente_agregado` | Una predicción por paciente con peso unitario. Se promedian las probabilidades finales de sus imágenes y se aplica la regla efectiva del predictor. |

El modelo y los baselines se ejecutan una sola vez. La modalidad agregada conserva un paciente si todas sus etiquetas elegibles coinciden después de aplicar el vocabulario experimental. Por ejemplo, FAGA y MAGA pueden compartir la etiqueta AGA. Los pacientes con etiquetas incompatibles se registran en la cobertura de esa modalidad. Si ningún paciente tiene una etiqueta única, consta `no_aplicable`. La agregación usa la media de predicciones para una regresión con objetivo único. En edad, un paciente con edades reales diferentes entre las imágenes elegibles queda fuera de esta modalidad. El centro y el dispositivo también pueden cambiar entre imágenes.

La agregación utiliza las probabilidades calibradas por imagen cuando el predictor dispone de ellas. Si existe un umbral de imagen, se aplica a la media y queda registrado. La calibración específica por paciente requiere una evaluación propia. La media de probabilidades es una referencia de agregación para comparar con futuros modelos MIL.

El resumen guarda el número de imágenes, pacientes, unidades y pesos acumulados por modalidad. Para cada clase da los recuentos reales positivos y negativos, los predichos por modelo, la prevalencia observada y, cuando se usan pesos, la prevalencia ponderada. Un paciente puede aparecer en ambos grupos si la característica varía entre imágenes. Las matrices indican si acumulan imágenes, peso equivalente a pacientes o pacientes agregados. Las tasas, los errores y las áreas usan los mismos pesos que su población.

Las advertencias señalan menos de cinco pacientes positivos o negativos como soporte reducido. Este umbral es orientativo. Una especificidad de 1 sin positivos predichos y un VPN de 1 sin positivos reales conservan su valor y reciben una marca de resultado trivial. Los macros indican sus clases contribuyentes, estimables, indefinidas, triviales y con soporte reducido. Las figuras muestran valores cero numéricamente, etiquetan N/D y omiten curvas sin series estimables. La comparativa utiliza escalas separadas para MCC, Brier y NLL. Al solicitar varias modalidades, las figuras se guardan en subdirectorios de `graficos/` y la comparación entre modalidades indica que describen poblaciones o ponderaciones diferentes.

### Bootstrap agrupado y comparaciones

El objeto `bootstrap` acepta `activar` (por defecto `true` si se declara el objeto), `numero_remuestreos` (por defecto `2000`, entre 2 y 100 000), `nivel_confianza` (por defecto `0.95`, estrictamente entre 0 y 1) y `comparar_baselines` (por defecto `true`). Se usa la semilla efectiva del experimento.

Para una modalidad con N pacientes se sortean N pacientes con reemplazo. Cada aparición incorpora todas sus imágenes o su predicción agregada y conserva los pesos de partida. En la modalidad ponderada un paciente seleccionado tres veces aporta peso total tres. Los límites son percentiles de las réplicas válidas. Se registra el número de réplicas realizadas, válidas e indefinidas y se exigen al menos 20 válidas y el 90 % de las solicitadas. Los intervalos por clase y para reducciones que requieren todas las clases exigen al menos dos pacientes positivos y dos negativos por cada clase pertinente. Un MCC con denominador nulo conserva el cero convencional como resultado puntual y cuenta como indefinido para el intervalo.

Las diferencias se calculan como **modelo principal menos baseline** en los mismos sorteos. Un valor negativo de la diferencia de MAE favorece al modelo principal. Solo se calculan diferencias si la procedencia acredita la correspondencia de las imágenes y coinciden las etiquetas, clases y modalidad. Los intervalos describen la incertidumbre de la evaluación condicionada a estos predictores entrenados. La variabilidad del entrenamiento, de la selección de modelos y entre centros requiere diseños adicionales.

Cada JSON de métrica incluye `evaluaciones` con sus resultados, intervalos y comparaciones disponibles por modalidad. `resultados` conserva la estructura principal y corresponde a `imagen` cuando se solicita o a la primera modalidad configurada. El soporte común se consulta en `resumen_evaluacion.json`. El NPZ por imagen conserva sus arrays y añade `pesos_imagen_ponderada_paciente` si se solicita. `predicciones_paciente.npz` guarda ID, número de imágenes, etiqueta, predicción, probabilidades finales cuando corresponden, método y reglas de decisión. Si la modalidad agregada carece de pacientes elegibles, el NPZ declara `no_aplicable` y sus arrays de unidades quedan vacíos.

#### Formato de predicciones v1

El NPZ se abre con `allow_pickle=False`. `N` es el número de filas, `C` el número de clases y `M` el número de predictores que completaron la inferencia.

| Campos | Forma | Interpretación |
| --- | --- | --- |
| `id_unidad`, `id_paciente`, `rutas_imagenes` | `N` | Índice de fila de base cero y valores del NPZ común. |
| `rutas_imagenes_modelos` | `M × N` | Rutas relativas por predictor, con la raíz y el NPZ asociado en los metadatos. |
| `etiquetas_originales`, `etiquetas_reales`, `indices_etiquetas_reales` | `N` | Etiqueta clínica original, clase experimental e índice de la clase. |
| `vocabulario`, `nombres_modelos` | `C`, `M` | Órdenes que usan el resto de arrays. El modelo principal va primero y los baselines se ordenan por alias. |
| `probabilidades_originales`, `probabilidades_finales`, `logits` | `M × N × C` | Columnas alineadas. Las probabilidades finales recogen la calibración cuando existe. |
| `logits_disponibles`, `predicciones` | `M`, `M × N` | Máscara de logits e índices de las decisiones finales. Si la máscara es falsa, el bloque de logits se rellena con NaN y debe omitirse al consumirlo. |

El descriptor del NPZ conserva los SHA-256 de los archivos fuente, sus rutas y las identidades efectivas de los predictores. El vocabulario interno figura en cada identidad. Los futuros formatos con un único logit binario necesitarán una representación que declare la forma y el significado de ese logit.

### Ejemplo y resultados parciales

El [JSON de ejemplo](../../configuraciones/ejemplo_evaluar_clasificadores.json) divide el conjunto por paciente, prepara train y evaluación por separado y compara una sonda ResNet-50 con la mayoritaria. Requiere un dataset con la estructura canónica y los recursos de la sonda. Ajusta `ruta_dataset` a tu copia si es necesario.

```bash
python main.py --config configuraciones/ejemplo_evaluar_clasificadores.json --check
python main.py --config configuraciones/ejemplo_evaluar_clasificadores.json
```

Para evaluar solo el principal, retira la referencia con alias `baseline_mayoritaria`. Para un baseline neuronal `baseline_resnet50` con su propio conjunto, enlaza `dataset_preprocesado` a `evaluacion_baseline_resnet50_npz` y el `configuracion_preprocesamiento` correspondiente a `evaluacion_baseline_resnet50_preprocesamiento`. Se puede importar un predictor de una ejecución anterior mediante `importar_artefactos`. Al evaluar, el conjunto debe estar preparado de antemano y separado de los datos utilizados para entrenar o seleccionar componentes.

Si un baseline recibido falla al validarse, cargarse o predecir, el resumen lo identifica en `incidencias` y marca `comparacion_completa: false`. El DAG registra `con_fallos` y conserva las salidas de los predictores válidos de acuerdo con su política. Si un productor upstream falla antes de entregar una entrada solicitada, rigen las políticas habituales de dependencias del DAG. Si falla el principal, el resumen queda para diagnóstico y las salidas predictivas previstas se marcan como fallidas.

Las predicciones neuronales pueden variar numéricamente entre CPU y CUDA debido a los algoritmos y la precisión del dispositivo, incluido TF32. La unidad admitida es la imagen. La agregación por paciente, los modelos MIL o ensemble, el ajuste de calibradores, la selección de umbrales y las comparaciones con intervalos de confianza corresponden a ampliaciones posteriores.

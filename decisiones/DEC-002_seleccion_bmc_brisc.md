# DEC-002 · Selección por coste de clasificación balanceado

**Fase** Clasificación BRISC 2025 y validación cruzada  
**Configuraciones** `entrenamiento_brisc.json` y `entrenamiento_final_brisc.json`

## Criterio

BRISC tiene un desbalanceo moderado. Seleccionar por accuracy da más peso a las clases frecuentes. Balanced accuracy, F1 macro y F2 macro equilibran o combinan cocientes de clase, pero no asignan un coste distinto a confundir dos tumores y a predecir `no_tumor` ante un tumor. AUROC macro uno contra el resto evalúa la ordenación de puntuaciones. La sensibilidad tumoral por sí sola puede favorecer falsas alarmas. También se consideraron métricas compuestas y restricciones de sensibilidad. Para esta comparación se fija una sola regla explícita que combina costes distintos con la misma ponderación para cada clase real.

| Real / predicha | glioma | meningioma | no_tumor | pituitary |
| --- | ---: | ---: | ---: | ---: |
| glioma | 0 | 1 | 5 | 1 |
| meningioma | 1 | 0 | 5 | 1 |
| no_tumor | 1 | 1 | 0 | 1 |
| pituitary | 1 | 1 | 5 | 0 |

Para cada clase real *i*, se divide la suma ponderada de su fila de confusión por su soporte *Nᵢ*. La BMC es la media de esos cuatro costes. Se minimiza la **media aritmética de las BMC de los folds** entre configuraciones completas. Un empate exacto se resuelve por F1 macro media descendente y después por identificador de configuración ascendente. Se publica aparte el coste sobre la matriz OOF agregada. Si falta alguna clase real, la BMC de cuatro clases queda indefinida y la función informa del problema. La suma de las contribuciones de celda es la BMC.

Ejemplo ficticio con 100 imágenes por clase. A comete 8 errores de coste 5 y 8 de coste 1, con BMC 0,12. B comete 24 errores de coste 1, con BMC 0,06. El criterio elige B pese a su menor accuracy. Con costes unitarios para todos los errores, BMC equivale a (1 - mathrm{balanced accuracy}).

## Sensibilidad y métricas complementarias

Las penalizaciones 1, 2, 5 y 10 se aplican a las mismas matrices de confusión por fold que generan las decisiones OOF. El artefacto conserva medias, desviaciones, posiciones, cambios respecto a 5 y líderes por backbone. El coste 5 sigue fijando la selección. Las dos referencias tienen su propio análisis porque su comparación con los modelos congelados usa el mismo CSV de asignaciones y puede hacerse a partir de las salidas.

Se publican accuracy, balanced accuracy, F1 y F2 macro, precision, recall, especificidad y AUROC OvR. Si precision carece de predicciones positivas para una clase, se registra como indefinida. Las medias macro se calculan sobre el vocabulario canónico. La detección binaria considera acierto cualquier etiqueta tumoral ante un tumor. Se registran su sensibilidad global y macro, sensibilidad por tipo, falsos negativos y falsas alarmas, con matrices de recuentos y normalizadas por clase real.

Las cabezas ajustan **CrossEntropyLoss con AdamW**. El balanceo de clases, cuando se selecciona en el grid, usa las frecuencias del conjunto de ajuste correspondiente. La decisión de clasificación se obtiene por argmax. La BMC se calcula después sobre esas etiquetas.

## Protocolo de datos

La geometría de cada imagen depende de sus píxeles y de un perfil fijo. Después de corregir EXIF y convertir a RGB o gris, se calcula la media por canal. Las medias y dimensiones se redondean al entero par en los empates. El resize encaja toda la imagen con una dimensión mínima de un píxel. Si el padding es impar, el píxel adicional queda a la derecha o abajo. La interpolación sigue el perfil de cada backbone. KNN usa interpolación bilineal. La normalización de los pesos preentrenados se aplica una sola vez sobre el PNG RGB al convertirlo a tensor.

El backbone permanece congelado y en evaluación. Los embeddings se extraen una vez por perfil y se identifican por ruta. Cada fold inicializa una cabeza y un optimizador nuevos. Las épocas son fijas. El ajuste final inicia otra cabeza y utiliza todo train con la configuración seleccionada. La evaluación final tiene su propio experimento pendiente y el test oficial queda reservado.

## Alcance e interpretación

El coste 5 expresa una prioridad experimental ante un error hipotéticamente importante. Carecemos de información para jerarquizar la gravedad de los tres diagnósticos tumorales. La matriz carece de validación clínica y el 5 carece de una interpretación cuantitativa de daño. Una penalización más alta puede favorecer falsas alarmas y cambiar el ranking. BMC tampoco mide calibración y su promedio puede ocultar diferencias entre diagnósticos.

Las medidas son por imagen. SHA-256 detecta duplicados exactos y deja abiertos los riesgos de imágenes perceptualmente similares y cortes de una misma persona. El uso de los mismos folds para seleccionar el grid y resumir la ganadora puede dar una comparación OOF optimista. La conclusión sobre generalización corresponde a la evaluación final independiente.

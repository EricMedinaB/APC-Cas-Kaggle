# DEC-004 · Selección del modelo final BRISC

## Evidencia y criterio

Se fija **ConvNeXt-Base con cabeza MLP, configuración `c034`**. La decisión usa exclusivamente los resultados de validación cruzada de train, con los cinco folds estratificados por diagnóstico y plano de DEC-001. La penalización de 5 por tumor no detectado y el criterio de BMC media mínima se fijaron en DEC-002 antes de comparar. En empates exactos se aplica F1 macro media y después ID. El experimento 11 de `Resultados_Experimentos/eda_entrenamiento_brisc_definitivo` completó 48 configuraciones y 240 ajustes. Las dos referencias se ajustaron en el experimento 6.

| Familia o referencia | Configuración | BMC media ± DE | Accuracy media | F1 macro media | AUROC macro medio |
| --- | --- | ---: | ---: | ---: | ---: |
| ConvNeXt-Base | c034 MLP | 0,047005 ± 0,010261 | 96,10 % | 96,18 % | 0,9970 |
| DINOv2 ViT-B/14 | c046 MLP | 0,047425 ± 0,009339 | 95,85 % | 95,90 % | 0,9962 |
| ViT-B/16 | c017 MLP | 0,054436 ± 0,014439 | 95,93 % | 95,95 % | 0,9961 |
| ResNet-50 | c010 MLP | 0,064681 ± 0,009482 | 94,80 % | 94,86 % | 0,9949 |
| KNN | 5 vecinos | 0,199953 ± 0,018289 | 84,26 % | 83,86 % | 0,9616 |
| Mayoritaria | Pituitary | 0,750000 ± 0 | 29,13 % | 11,28 % | 0,5000 |

Fuentes de la tabla. `ranking_configuraciones.csv` de los experimentos 6 y 11. Los ID para los backbones son sus ganadores por BMC. Las cifras se redondean para presentación.

Las mejores cabezas Linear de ResNet-50, ViT-B/16, ConvNeXt-Base y DINOv2 alcanzaron respectivamente BMC 0,098976, 0,070405, 0,071669 y 0,061247. Para ConvNeXt, `c034` mejora a la mejor Linear `c025` en la misma partición y con el mismo extractor. La búsqueda justifica la selección del conjunto de hiperparámetros completo. El resultado del grid carece de un contraste que aísle el efecto de cada valor.

## Estabilidad, detección y resolución

La brecha media entre las dos candidatas principales es de aproximadamente 0,000420 BMC y es pequeña frente a las desviaciones observadas. ConvNeXt obtiene mejor accuracy, F1 macro y AUROC macro. DINOv2 presenta menor desviación, menor BMC en tres folds y mejor detección binaria. Esta comparación es descriptiva y carece de evidencia concluyente de superioridad estadística. Los resultados OOF del modelo seleccionado pueden ser optimistas, porque los folds participaron tanto en la elección como en su descripción.

| Modelo | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Sensibilidad tumoral media | Especificidad binaria media | Omisiones OOF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c034 | 0,048429 | 0,065163 | 0,039244 | 0,046779 | 0,035412 | 99,72 % | 98,96 % | 11 |
| c046 | 0,047623 | 0,050449 | 0,029551 | 0,054581 | 0,054923 | 99,79 % | 99,15 % | 8 |

En imágenes tumorales OOF de 512 × 512, ConvNeXt omitió 0 de 3.726 y DINOv2 3 de 3.726. En otras resoluciones ConvNeXt omitió 11 de 160 y DINOv2 5 de 160. El tamaño original y la distribución de diagnósticos están relacionados, y los tamaños de grupo son muy distintos. Estas cifras orientan el informe por subgrupos sin atribuir causalidad a la resolución ni modificar la selección. Los recuentos se obtuvieron uniendo las predicciones OOF de `c034` y `c046` con las dimensiones del manifest depurado por ruta.

| Coste de tumor omitido | BMC c034 (posición) | BMC c046 (posición) | Ganadora global |
| ---: | ---: | ---: | --- |
| 1 | 0,038685 (1) | 0,041162 (7) | c034 |
| 2 | 0,040765 (1) | 0,042728 (4) | c034 |
| 5 | 0,047005 (1) | 0,047425 (2) | c034 |
| 10 | 0,057407 (3) | 0,055255 (1) | c046 |

Fuentes. `resultados_folds.csv`, `sensibilidad_costes.csv` y `predicciones_oof/` del experimento 11. La variación en el ranking ilustra el compromiso entre tipos de error. Se mantiene la decisión preespecificada del coste 5. El coste es una decisión experimental sin validación clínica.

## Configuración fijada y evaluación

- Backbone ConvNeXt-Base congelado con `IMAGENET1K_V1`, entrada de 224 × 224 y embedding de dimensión 1.024. Preprocesamiento y pesos exactos referenciados por SHA-256 en el contrato de `c034`.
- MLP con una capa oculta de 128, ReLU, dropout de 0,2, bias activo y sin normalización interna. AdamW con learning rate de 0,001, weight decay de 0,0001, 20 épocas y batch de 64. CrossEntropyLoss y sin balanceo de clases. Se inicializará una cabeza nueva con la semilla efectiva del pipeline (semilla global 42) y se entrenará con las 4.944 imágenes de train.
- La evaluación final recogerá una sola predicción por imagen para `c034` y para las dos referencias ya ajustadas. Las referencias ofrecen una comparación descriptiva sobre exactamente las mismas 1.000 imágenes. El test no interviene en la selección, los hiperparámetros, los costes, los umbrales o la calibración. Los análisis por diagnóstico, plano, resolución y orientación geométrica reutilizarán las predicciones archivadas.
- Se conserva el test oficial completo, incluidos cinco grupos de duplicados exactos internos, dos con conflictos de plano. Carecemos de identificadores de pacientes y de una validación clínica externa. La limpieza de duplicados exactos entre splits no descarta cortes relacionados o duplicados perceptuales. Los subgrupos con clases ausentes o soporte pequeño requieren interpretación descriptiva.

Fuentes de configuración y procedencia. `configuracion_ganadora.json` del experimento 11, perfil de preprocesamiento del experimento 9 y [DEC-003](DEC-003_depuracion_brisc.md). El enunciado reserva test para una evaluación final después de seleccionar el modelo. Las referencias se fijaron con anterioridad y no abren una nueva comparación de candidatos.

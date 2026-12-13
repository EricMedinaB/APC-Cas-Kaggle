# DEC-002 · Selección por coste de clasificación balanceado

**Fase** Clasificación BRISC 2025 y validación cruzada  
**Configuraciones** `entrenamiento_brisc.json` y `entrenamiento_final_brisc.json`

## Problema y distribución de las clases

El objetivo es clasificar cada corte de resonancia magnética cerebral en uno de cuatro diagnósticos. La unidad de evaluación es la imagen. La tabla describe la división original de BRISC y documenta el punto de partida anterior a cualquier depuración. [Fateh et al., tabla 1][brisc].

| Clase | Train | % de train | Test oficial |
| --- | ---: | ---: | ---: |
| `glioma` | 1.147 | 22,94 % | 254 |
| `meningioma` | 1.329 | 26,58 % | 306 |
| `no_tumor` | 1.067 | 21,34 % | 140 |
| `pituitary` | 1.457 | 29,14 % | 300 |
| **Total** | **5.000** | **100 %** | **1.000** |

El desbalanceo es moderado. Con un promedio por imagen, una clase pesa en proporción a su frecuencia. Promediar primero dentro de cada clase real concede el mismo peso a las cuatro durante la selección. La elección es adecuada para comparar el comportamiento entre diagnósticos. El coste promedio por imagen respondería a una pregunta distinta, dependiente de la prevalencia de la población. La *balanced accuracy* aplica el mismo principio de promediar sensibilidades por clase. [Brodersen et al.][balanced].

## Costes asimétricos y contexto médico

En un escenario hipotético de apoyo a la detección, confundir dos tipos de tumor conserva la señal de que hay una lesión en el corte, aunque falle el diagnóstico multiclase. Clasificar una imagen tumoral como `no_tumor` pierde esa señal. Una detección omitida puede contribuir a retrasar el diagnóstico en un proceso asistencial. Una falsa alarma también puede causar daño, por ejemplo por ansiedad o pruebas adicionales. Estas son consecuencias generales de errores diagnósticos y de detección. El experimento carece de datos sobre las consecuencias de sus predicciones en pacientes. [National Academies][diagnostico] · [NCI, cribado][cribado].

El pronóstico y el manejo dependen de características que las etiquetas de BRISC no recogen. En los gliomas difusos adultos se usan criterios histológicos y moleculares. Los meningiomas varían por grado y localización. El manejo de las lesiones hipofisarias depende, entre otros aspectos, de la actividad hormonal, la extensión y los efectos sobre estructuras vecinas. Estas categorías no permiten ordenar de forma universal la gravedad de cada caso. [Weller et al.][glioma] · [NCI, meningioma][meningioma] · [NCI, tumores hipofisarios][pituitaria].

Usamos una matriz para expresar una prioridad experimental y darle el mismo tratamiento a los tres diagnósticos tumorales. **El coste 5 no está validado clínicamente.** Es un peso de diseño, sin una equivalencia cuantitativa con el daño de un error real. La clasificación sensible al coste permite expresar consecuencias asimétricas mediante matrices de costes. Aquí se usa para evaluar y seleccionar modelos sobre predicciones ya emitidas. [Elkan][elkan].

## Alternativas consideradas

| Métrica o criterio | Qué aportaría y motivo de la elección |
| --- | --- |
| Accuracy | Resume los aciertos por imagen. El resultado depende del soporte de las clases y todos los errores pesan igual. |
| Balanced accuracy | Equilibra las clases reales. Concede el mismo coste a cualquier error dentro de ellas. |
| F1 macro | Combina precision y recall por clase. Resume el rendimiento multiclase y sirve como desempate. |
| F2 macro | Da más peso al recall del diagnóstico. Sigue tratando confusiones distintas de la misma clase sin una matriz explícita. |
| AUROC macro uno contra el resto | Compara el orden de las puntuaciones. Se conserva para interpretar la discriminación sin depender de un único punto operativo. |
| Sensibilidad tumoral | Mide cuántas imágenes tumorales se detectan como cualquier tumor. Aumentarla por sí sola puede favorecer falsas alarmas y perder la distinción multiclase. |
| Métricas compuestas | Combinan objetivos con escalas distintas. Requerirían pesos y reglas de interpretación adicionales. |
| Restricción mínima de sensibilidad | Permitiría optimizar otro criterio dentro de los modelos que superen un umbral. El umbral necesitaría una justificación y podría excluir todas las configuraciones. |
| BMC | Combina la ponderación uniforme por clase real con costes distintos por celda. Permite mostrar qué errores explican el resultado. |

## Matriz y definición

| Real / predicha | glioma | meningioma | no_tumor | pituitary |
| --- | ---: | ---: | ---: | ---: |
| glioma | 0 | 1 | 5 | 1 |
| meningioma | 1 | 0 | 5 | 1 |
| no_tumor | 1 | 1 | 0 | 1 |
| pituitary | 1 | 1 | 5 | 0 |

Sea $M_{ij}$ el recuento de imágenes de clase real $i$ predichas como $j$, $C_{ij}$ su coste y $K=4$ el número de clases. El soporte real y la frecuencia condicional de la celda son

$$
N_i=\sum_{j=1}^{K}M_{ij}, \qquad P_{ij}=\frac{M_{ij}}{N_i}.
$$

El coste por clase y el coste balanceado son

$$
L_i=\sum_{j=1}^{K}C_{ij}P_{ij}, \qquad
\mathrm{BMC}=\frac{1}{K}\sum_{i=1}^{K}L_i.
$$

La contribución que se representa en el mapa de costes es

$$
A_{ij}=\frac{C_{ij}M_{ij}}{KN_i}, \qquad
\sum_{i=1}^{K}\sum_{j=1}^{K}A_{ij}=\mathrm{BMC}.
$$

Si falta alguna clase real, la BMC de cuatro clases queda indefinida. No se sustituye por un promedio parcial ni por cero. Con costes unitarios para todos los errores, la BMC es el complemento de la media del recall por clase

$$
\mathrm{BMC}=1-\frac{1}{K}\sum_{i=1}^{K}P_{ii}
            =1-\mathrm{BA}, \qquad \mathrm{BA}=\text{balanced accuracy}.
$$

Un coste menor es mejor. Con la matriz principal, la clasificación perfecta tiene coste 0 y el máximo teórico es 4 si están representadas las cuatro clases. Una predicción constante de cualquier clase tumoral da 0,75 y una predicción constante de `no_tumor` da 3,75. La BMC es un coste y puede superar 1.

### Ejemplo ficticio

Con 400 imágenes y 100 por clase, el modelo A acierta 384 y comete 8 errores de coste 5 y 8 de coste 1. El modelo B acierta 376, con 24 errores de coste 1. En este ejemplo equilibrado, el denominador común es 400.

$$
\mathrm{BMC}_A=\frac{8\cdot 5+8}{400}=0.12,\qquad
\mathrm{BMC}_B=\frac{24}{400}=0.06.
$$

Se elige B pese a su menor accuracy. En un conjunto desbalanceado, dividir el coste total por el tamaño global daría otra métrica.

## Validación cruzada y selección

La comparación científica prevista usa cinco folds de train estratificados conjuntamente por diagnóstico y plano anatómico. Cada algoritmo reutiliza las mismas asignaciones. Si una configuración completa $F$ folds, se calcula

$$
\mathrm{BMC}_{\mathrm{CV}}=\frac{1}{F}\sum_{f=1}^{F}\mathrm{BMC}_f.
$$

La selección minimiza esa media entre configuraciones que completaron todos los folds. Los empates exactos se resuelven por F1 macro media descendente y después por ID ascendente. Se publican los costes por fold, su desviación y las contribuciones. Se calcula también la BMC sobre la matriz agregada de predicciones fuera de fold (OOF). Esa agregación pondera dentro de cada clase según el soporte de cada fold y puede diferir de la media por fold. La desviación se usa como descripción de la variabilidad observada.

El coste es una métrica de selección. Las cabezas se ajustan con **CrossEntropyLoss y AdamW**. Cuando el grid activa el balanceo de clases, los pesos proceden de las etiquetas del subconjunto de ajuste correspondiente. La predicción se obtiene por argmax. La matriz BMC no interviene en la función de pérdida ni en la generación de etiquetas.

## Diagnóstico multiclase y detección tumoral

Se publican accuracy, balanced accuracy, precision, recall, F1 y F2 macro, especificidad y AUROC OvR. Los resultados por clase acompañan a los agregados. Si una clase carece de predicciones positivas, se registra el motivo por el que su precision queda indefinida. AUROC utiliza las probabilidades en el orden del vocabulario canónico.

La detección binaria agrupa glioma, meningioma y pituitary en tumor. Se publica la sensibilidad tumoral global, la sensibilidad de detección para cada tipo y la media aritmética de esas tres sensibilidades. También se registran número y tasa de tumores no detectados, falsas alarmas y especificidad binaria. En la matriz binaria, una confusión entre dos tumores cuenta como detección. En la matriz multiclase cuenta como error. Ambas matrices mantienen recuentos y una versión normalizada por clase real.

## Sensibilidad ante la elección del coste

Los escenarios 1, 2, 5 y 10 cambian solo los costes de tumores predichos como `no_tumor`. Se aplican a las mismas predicciones OOF, con las mismas probabilidades y etiquetas. Se recalculan media, desviación y ranking por escenario y se identifican el ganador global y las mejores configuraciones por backbone. Las baselines publican su propio análisis. Los cambios de posición ayudan a entender la estabilidad de la selección. El escenario 5 queda fijado para el ranking principal con independencia del resultado de la sensibilidad.

## Prevención de fugas y alcance

La corrección EXIF, la geometría y el padding de media individual dependen solo de la imagen. Las normalizaciones de los pesos preentrenados son fijas y se aplican al obtener embeddings con el backbone congelado. Las transformaciones aprendidas, si se incorporaran, se ajustarían dentro del fold de entrenamiento. Cada fold inicializa una cabeza y un optimizador nuevos. Tras la selección, el ajuste final entrena otra cabeza sobre todo train. El test oficial se reserva para la evaluación final y queda fuera de este flujo de selección.

La métrica da igual peso a cada clase y distingue entre errores con costes distintos. La elección de costes influye en el ranking y puede favorecer falsas alarmas. BMC carece de una interpretación probabilística, no informa directamente de calibración y su promedio puede ocultar diferencias entre diagnósticos o subgrupos. La evaluación es por imagen, sin independencia demostrada por paciente. SHA-256 detecta duplicados exactos y deja abiertos los riesgos de imágenes parecidas o de cortes relacionados. El uso de los mismos folds para seleccionar y resumir la ganadora puede dar una comparación OOF optimista. El resultado corresponde a una práctica académica y carece de validación clínica.

## Referencias

- Fateh et al. *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*. Scientific Data. [DOI 10.1038/s41597-026-06753-y][brisc].
- Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning*. IJCAI, 973–977. [Actas][elkan].
- Brodersen, K. H., Ong, C. S., Stephan, K. E. y Buhmann, J. M. (2010). *The Balanced Accuracy and Its Posterior Distribution*. ICPR. [DOI 10.1109/ICPR.2010.764][balanced].
- National Academies of Sciences, Engineering, and Medicine (2015). *Improving Diagnosis in Health Care*. [DOI 10.17226/21794][diagnostico].
- National Cancer Institute. *Cancer Screening Overview (PDQ)*. [Resumen profesional][cribado].
- Weller et al. (2021). *EANO guidelines on the diagnosis and treatment of diffuse gliomas of adulthood*. Nature Reviews Clinical Oncology. [DOI 10.1038/s41571-020-00447-z][glioma].
- National Cancer Institute. *Meningioma: Diagnosis and Treatment*. [NCI-CONNECT][meningioma].
- National Cancer Institute. *Pituitary Tumors Treatment (PDQ)*. [Resumen profesional][pituitaria].

[brisc]: https://doi.org/10.1038/s41597-026-06753-y
[elkan]: https://ijcai.org/proceedings/2001/133
[balanced]: https://doi.org/10.1109/ICPR.2010.764
[diagnostico]: https://doi.org/10.17226/21794
[cribado]: https://www.cancer.gov/about-cancer/screening/hp-screening-overview-pdq
[glioma]: https://doi.org/10.1038/s41571-020-00447-z
[meningioma]: https://www.cancer.gov/rare-brain-spine-tumor/tumors/meningioma
[pituitaria]: https://www.cancer.gov/types/pituitary/hp/pituitary-treatment-pdq

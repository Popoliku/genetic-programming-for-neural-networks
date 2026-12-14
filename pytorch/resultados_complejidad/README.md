# Penalización por complejidad en GGGP

## Objetivo

Analizar la incorporación de una penalización por
complejidad estructural en la función de fitness
para generar redes neuronales más compactas,
manteniendo su capacidad predictiva.

## Función de fitness

F = (1 - accuracy_val) + lambda * (C_A / C_ref)

- C_A: número de conexiones de la arquitectura.
- C_ref: complejidad estructural de referencia.
- lambda: intensidad de la penalización.

La complejidad de referencia se calcula como:

C_ref = 3 * (n_entrada + n_salida)

## Configuración experimental

- Datasets: Breast Cancer, Digits e ISOLET.
- Partición: 60% train, 20% validación y 20% test.
- Población: 30 individuos.
- Generaciones: 12.
- Tamaño del torneo: 3.
- Elitismo: 2 individuos.
- Probabilidad de cruce: 1.0.
- Probabilidad de mutación: 0.05.
- Multiplicador de neuronas: 1.
- Semillas: 42, 123, 456, 789 y 2026.

| Dataset | Max depth | Épocas | LR | Loss | C_ref |
|---|---:|---:|---:|---|---:|
| Breast Cancer | 10 | 140 | 0.025 | MSE | 96 |
| Digits | 30 | 140 | 0.025 | MSE | 222 |
| ISOLET | 30 | 120 | 0.008 | CE | 1929 |

## Coeficientes estudiados

0, 0.001, 0.005, 0.01, 0.025, 0.05,
0.1, 0.2, 0.5 y 1.

Se realizaron 150 experimentos evolutivos.

## Selección de lambda

Se seleccionó el coeficiente que maximiza
la reducción media de conexiones permitiendo
una pérdida máxima de un punto porcentual
de accuracy media en validación.

## Evaluación sobre test

Se evaluaron cinco arquitecturas por método
y dataset, con cinco inicializaciones de
pesos por arquitectura.

Total: 150 evaluaciones sobre test.

## Resultados principales

| Dataset | Lambda | Test original | Test penalizado | Reducción conexiones |
|---|---:|---:|---:|---:|
| Breast Cancer | 0.05 | 90.95% | 90.67% | 15.77% |
| Digits | 0.005 | 96.86% | 95.07% | 50.00% |
| ISOLET | 0.005 | 93.33% | 92.76% | 23.64% |

## Organización de archivos

- 01_Resultados_evolutivos: resultados individuales.
- 02_Analisis_estadistico: medias, desviaciones
  estándar y selección de lambda.
- 03_Evaluacion_test: resultados finales sobre test.
- 04_Graficas_PNG: figuras de alta resolución.
- 05_Graficas_PDF: figuras vectoriales.

## Limitaciones

- Una única partición de datos por dataset.
- Cinco semillas evolutivas por configuración.
- Normalización basada en una arquitectura de
  referencia con tres neuronas ocultas.
- Criterio de selección establecido tras analizar
  los resultados de validación.
- Sensibilidad a la inicialización de pesos en
  determinadas arquitecturas de Breast Cancer.
- La pérdida máxima permitida en validación
  no constituye una garantía sobre test.

## Conclusión

La penalización por complejidad permite obtener
arquitecturas más compactas con pérdidas moderadas
de rendimiento predictivo. El coeficiente adecuado
depende del conjunto de datos.

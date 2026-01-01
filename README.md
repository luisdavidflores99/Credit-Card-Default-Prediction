# Predicción de Riesgo Crediticio (Credit Default Prediction)

Este proyecto implementa un flujo de trabajo (pipeline) de Machine Learning para predecir la probabilidad de impago en clientes de tarjetas de crédito.

El objetivo principal fue desarrollar un modelo que no solo tenga buena precisión global, sino que sea capaz de minimizar los falsos negativos (clientes morosos no detectados), ya que estos representan el mayor riesgo financiero para el banco.

## Descripción del Proyecto

Utilicé el dataset "Default of Credit Card Clients" (UCI Machine Learning Repository), que contiene información demográfica y el historial de pagos de 30,000 clientes en Taiwán.

El análisis se centró en comparar tres algoritmos de clasificación:
1. Regresión Logística
2. Random Forest
3. Gradient Boosting

## Resultados Obtenidos

Tras realizar una validación cruzada y optimizar métricas, el modelo **Gradient Boosting** obtuvo el mejor desempeño general.

**Hallazgos principales:**
* **Factor determinante:** La variable `PAY_0` (estado de pago del mes más reciente) resultó ser el predictor más fuerte. El comportamiento histórico inmediato pesa más que el nivel educativo o el monto del crédito.
* **Métrica de decisión:** Se priorizó el F1-Score sobre el Accuracy debido al desbalance de clases (hay muchos más clientes que pagan que clientes que no).

## Tecnologías Utilizadas

* **Python 3**
* **Scikit-Learn:** Para la construcción de pipelines, preprocesamiento (OneHotEncoder, StandardScaler) y modelos.
* **Pandas & NumPy:** Manipulación y limpieza de datos.
* **Matplotlib & Seaborn:** Generación de gráficos para el análisis de resultados.

## Estructura del Repositorio

* `Default_of_Credit_Card_Clients.py`: Script principal. Ejecuta la carga de datos, entrenamiento, evaluación y guarda el modelo final.
* `modelo_riesgo_credito.pkl`: El modelo entrenado serializado con Joblib, listo para su uso.
* `matriz_confusion.png`: Visualización del desempeño del modelo en el set de prueba.
* `feature_importance.png`: Gráfico con las variables más influyentes.

## Cómo ejecutar el código

1. Clonar el repositorio.
2. Instalar las dependencias necesarias:
   `pip install pandas scikit-learn matplotlib seaborn`
3. Ejecutar el script:
   `python Default_of_Credit_Card_Clients.py`

---
Autor: Luis David Flores

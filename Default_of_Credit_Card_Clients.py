#Analisis-Riesgo-Credito

#importamos las librerias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.inspection import permutation_importance

# Configuración de estilo para los gráficos
sns.set(style="whitegrid")

#Cargamos los datos
print("Cargando los datos")
try:
    df=pd.read_csv("UCI_Credit_Card.csv")
except FileNotFoundError:
    print("Hubo un error cargando los datos")

df.rename(columns={"default.payment.next.month": "Mora"}, inplace=True)
X= df.drop(["ID","Mora"], axis=1)
Y= df["Mora"]

X_train, X_test, y_train, y_test = train_test_split(X,Y, test_size=0.2, random_state=42, stratify=Y)


#Hacemos el Pipeline
col_cat= ["SEX","EDUCATION","MARRIAGE"]
col_num= [c for c in X.columns if c not in col_cat]

num_transformer= Pipeline(steps=[
("imputer", SimpleImputer(strategy="median")),
("Scaler", StandardScaler())
])

cat_transformer= Pipeline([
("Imputer", SimpleImputer(strategy="most_frequent")),
("One Hot", OneHotEncoder(handle_unknown='ignore'))
])


preprocessor= ColumnTransformer(transformers=[
("num", num_transformer, col_num),
("cat", cat_transformer, col_cat)
])



#Hacemos el Benchmark

modelos = [
    ('Regresion Logistica', LogisticRegression(max_iter=500)),
    ('Random Forest', RandomForestClassifier(n_estimators=50, random_state=42)),
    ('Gradient Boosting', GradientBoostingClassifier(n_estimators=50, random_state=42))
]

resultados = []

for nombre, modelo in modelos:

    tuberia = Pipeline(steps=[('preprocessor', preprocessor), ('model', modelo)])
    
    inicio = time.time()
    
    cv_score = cross_validate(tuberia, X_train, y_train, cv=3, scoring='f1')
    
    fin = time.time()
    
    # Guardamos los resultados
    resultados.append({
        'Modelo': nombre,
        'F1-Score (Calidad)': cv_score['test_score'].mean(),
        'Tiempo (segundos)': fin - inicio
    })

# Mostramos la tabla de posiciones
leaderboard = pd.DataFrame(resultados).sort_values(by='F1-Score (Calidad)', ascending=False)
print("TABLA DE RESULTADOS:")
print(leaderboard)

#Seleccion del modelo Ganador
ganador_nombre = leaderboard.iloc[0]['Modelo']
print(f"\nEl ganador es: {ganador_nombre}")

if ganador_nombre == 'Random Forest':
    modelo_final = RandomForestClassifier(n_estimators=100, random_state=42)
elif ganador_nombre == 'Gradient Boosting':
    modelo_final = GradientBoostingClassifier(n_estimators=100, random_state=42)
else:
    modelo_final = LogisticRegression(max_iter=1000)

# Entrenamos al ganador con TODOS los datos de entrenamiento
print("Entrenando modelo final con todo el set de entrenamiento...")
pipeline_final = Pipeline(steps=[('preprocessor', preprocessor), ('model', modelo_final)])
pipeline_final.fit(X_train, y_train)

# Hacemos el examen final (Predicción en Test)
y_pred = pipeline_final.predict(X_test)

print("\n--- REPORTE DETALLADO (TEST SET) ---")
print(classification_report(y_test, y_pred))

#
print("\nAnalizando qué variables son más importantes para el riesgo...")
resultado_imp = permutation_importance(pipeline_final, X_test, y_test, n_repeats=5, random_state=42)

importancia = pd.DataFrame({
    'Variable': X.columns,
    'Importancia': resultado_imp.importances_mean
}).sort_values(by='Importancia', ascending=False).head(5)

print(importancia)


# Generando Imagenes
print("\nGenerando visualizaciones para el reporte...")

# Gráfico 1: Matriz de Confusión
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f'Matriz de Confusión - {ganador_nombre}')
plt.xlabel('Predicción (0=Paga, 1=Mora)')
plt.ylabel('Realidad')
plt.savefig('matriz_confusion.png')
plt.close()
print("'matriz_confusion.png' guardado.")

# Gráfico 2: Importancia de Variables 
result = permutation_importance(pipeline_final, X_test, y_test, n_repeats=5, random_state=42)
    
importancia_df = pd.DataFrame({
    'Variable': X.columns,
    'Importancia': result.importances_mean
}).sort_values(by='Importancia', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importancia', y='Variable', hue='Variable', data=importancia_df, palette='viridis', legend=False)
plt.title('Top 10 Variables más Influyentes')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()
print("'feature_importance.png' guardado.")

#Guardamos el  MODELO
archivo_modelo = 'modelo_riesgo_credito.pkl'
joblib.dump(pipeline_final, archivo_modelo)
print(f"\nModelo final guardado exitosamente como: {archivo_modelo}")
print("\nPROCESO FINALIZADO")


















































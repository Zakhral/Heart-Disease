# Importación de librerias
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Configuración
ruta_csv = "heart_disease_examen.csv"
objetivo = "trestbps"
ruta_modelo = "modelos/trestbps_model.pkl"
ruta_columnas = "modelos/columnas.pkl"
random_state = 42
test_size = 0.2

# Carga del dataset
datos = pd.read_csv(ruta_csv)

# Imputación de nulo /- Numéricas -> mediana /- Categóricas -> moda
columnas_numericas = [c for c in datos.columns if ("int" in str(datos[c].dtype) or "float" in str(datos[c].dtype))]
columnas_categoricas = [c for c in datos.columns if c not in columnas_numericas]

valores_imputacion = {}
for c in columnas_numericas:
    valores_imputacion[c] = datos[c].median()
for c in columnas_categoricas:
    try:
        valores_imputacion[c] = datos[c].mode().iloc[0]
    except Exception:
        valores_imputacion[c] = None

datos = datos.fillna(valores_imputacion)

# One-hot a variables categóricas (sin tocar la columna objetivo)
predictoras = datos.drop(columns=[objetivo])
predictoras_oh = pd.get_dummies(predictoras, columns=[c for c in columnas_categoricas if c in predictoras.columns], dtype=int)
datos_procesados = predictoras_oh.join(datos[[objetivo]])

# División del conjunto de datos 80/20
X = datos_procesados.drop(columns=[objetivo])
y = datos_procesados[objetivo]

X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(X, y, test_size=test_size, random_state=random_state)

# Entrenamiento del modelo
modelo = LinearRegression()
modelo.fit(X_entrenamiento, y_entrenamiento)

# Obtencion de métricas en test (para registro)
y_pred = modelo.predict(X_prueba)
mse = mean_squared_error(y_prueba, y_pred)
r2 = r2_score(y_prueba, y_pred)
rmse = mse ** 0.5

print("== MÉTRICAS (test) ==")
print(f"MSE : {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²  : {r2:.3f}")

# Guardado del modelo y columnas
os.makedirs("modelos", exist_ok=True)
columnas_orden = list(X_entrenamiento.columns)

joblib.dump(modelo, ruta_modelo)
joblib.dump(columnas_orden, ruta_columnas)

print("\n== ARCHIVOS GUARDADOS ==")
print(f"Modelo  : {ruta_modelo}")
print(f"Columnas: {ruta_columnas}")
print(f"Total columnas en X_entrenamiento: {len(columnas_orden)}")

#Importación de librerias
from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

# Configuración
RUTA_MODELO = "modelos/trestbps_model.pkl"
RUTA_COLUMNAS = "modelos/columnas.pkl"
OBJETIVO = "trestbps"

# Carga del modelo y columnas
modelo = joblib.load(RUTA_MODELO)
columnas_orden = joblib.load(RUTA_COLUMNAS)

app = Flask(__name__)

# Formulario
@app.route("/", methods=["GET"])
def inicio():
    return render_template("index.html", prediccion=None, error=None)

# Endpoint para predecir
@app.route("/predecir", methods=["POST"])
def predecir():
    try:
        # --- Recibir los datos del formulario (en valores crudos), Nota: se usan nombres iguales a los 'name' del HTML ---
        age      = float(request.form.get("age", 0))
        sex      = request.form.get("sex", "0")          # categórica (0/1)
        cp       = request.form.get("cp", "0")           # categórica (0-3)
        chol     = float(request.form.get("chol", 0))
        fbs      = request.form.get("fbs", "0")          # categórica (0/1)
        restecg  = request.form.get("restecg", "0")      # categórica (0-2)
        thalach  = float(request.form.get("thalach", 0))
        exang    = request.form.get("exang", "0")        # categórica (0/1)
        oldpeak  = float(request.form.get("oldpeak", 0))
        slope    = request.form.get("slope", "0")        # categórica (0-2)
        ca       = request.form.get("ca", "0")           # categórica (0..)
        thal     = request.form.get("thal", "0")         # categórica (0,1,2,3 / según dataset)

        # --- Armar un DataFrame de una fila con las columnas (sin trestbps) ---
        fila = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        # --- Crear el One-hot en variables categóricas como en el entrenamiento, detectandolas por tipo object ---
        cols_cat = [c for c in fila.columns if fila[c].dtype == "object"]
        fila_oh = pd.get_dummies(fila, columns=cols_cat, dtype=int)

        # Agregar columnas faltantes en 0
        for col in columnas_orden:
            if col not in fila_oh.columns:
                fila_oh[col] = 0
        
        # Quitar columnas extras que el modelo no conoce
        fila_oh = fila_oh[columnas_orden]

        # Predecir
        pred = float(modelo.predict(fila_oh)[0])

        return render_template("index.html", prediccion=round(pred, 2), error=None)

    except Exception as e:
        # Error simple para mostrar en la página
        return render_template("index.html", prediccion=None, error=str(e))

if __name__ == "__main__":
    app.run(debug=True)

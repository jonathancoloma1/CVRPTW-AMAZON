#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Entrena dos modelos para predecir Delivery_Time en el dataset de Amazon:

1) Regresión lineal (baseline explicativa).
2) Random Forest (modelo no lineal para el esquema híbrido).

- Lee data/amazon/amazon_delivery.csv (o la ruta que pases por --amazon-csv).
- Calcula la distancia tienda–cliente (en km).
- Usa como features:
    - Distance_km (numérica)
    - Area (categórica)
    - Vehicle (categórica)
    - Weather (categórica)
    - Traffic (categórica)
    - Category (categórica)
- Divide en train / val / test ≈ 70% / 15% / 15%.
- Entrena LinearRegression y RandomForestRegressor.
- Evalúa MAE, RMSE y R² en cada split.
- Guarda:
    - out/amazon/models/delivery_time_linreg.pkl
    - out/amazon/models/delivery_time_rf.pkl
    - out/amazon/models/delivery_time_models_report.json
"""

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """
    Calcula distancia aproximada en km entre dos puntos (lat, lon) usando Haversine.
    lat*, lon* pueden ser arrays de numpy o series de pandas.
    """
    R = 6371.0  # radio de la Tierra en km

    lat1_rad = np.radians(lat1.astype(float))
    lon1_rad = np.radians(lon1.astype(float))
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(a))
    d = R * c
    return d


# ---------------------------------------------------------------------------
# Preparación de datos
# ---------------------------------------------------------------------------

def build_base_dataframe(csv_path: Path) -> pd.DataFrame:
    """
    Lee amazon_delivery.csv y construye un DataFrame con:
    - Delivery_Time como target (elimina filas sin Delivery_Time)
    - Distance_km calculada entre tienda y cliente.
    """
    print(f"[TRAIN] Leyendo datos desde: {csv_path}")
    df = pd.read_csv(csv_path)

    if "Delivery_Time" not in df.columns:
        raise ValueError(
            "No se encontró la columna 'Delivery_Time' en el CSV de Amazon."
        )

    # Eliminar filas sin Delivery_Time
    df = df.dropna(subset=["Delivery_Time"])

    required_cols = [
        "Store_Latitude", "Store_Longitude",
        "Drop_Latitude", "Drop_Longitude",
        "Area", "Vehicle", "Weather", "Traffic", "Category"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas necesarias en el CSV: {missing}"
        )

    # Distancia tienda–cliente (en km)
    df["Distance_km"] = haversine_km(
        df["Store_Latitude"].values,
        df["Store_Longitude"].values,
        df["Drop_Latitude"].values,
        df["Drop_Longitude"].values,
    )

    # Opcional: filtrar outliers de distancia muy grandes
    # (por ejemplo, más de 200 km, ajusta a lo que tenga sentido para ti)
    df = df[df["Distance_km"] < 200].copy()

    print(f"[TRAIN] Registros después de limpiar: {len(df)}")
    return df


def split_data(df: pd.DataFrame):
    """
    Construye X, y y hace split en train / val / test con proporción 70 / 15 / 15.
    """
    feature_cols = [
        "Distance_km",
        "Area",
        "Vehicle",
        "Weather",
        "Traffic",
        "Category",
    ]

    for c in feature_cols:
        if c not in df.columns:
            raise ValueError(f"Falta la columna de feature '{c}' en el DataFrame.")

    X = df[feature_cols].copy()
    y = df["Delivery_Time"].astype(float).values

    # 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    # 15% val, 15% test (dividimos 30% en dos mitades)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

    print(
        "[TRAIN] Tamaños -> "
        f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor():
    """
    Preprocesador común para ambos modelos:
    - Distance_km -> imputación numérica (mediana)
    - (Area, Vehicle, Weather, Traffic, Category) -> imputación + OneHotEncoder
    """
    numeric_features = ["Distance_km"]
    categorical_features = ["Area", "Vehicle", "Weather", "Traffic", "Category"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


# ---------------------------------------------------------------------------
# Entrenamiento y evaluación
# ---------------------------------------------------------------------------

def eval_model(model, X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Calcula MAE, RMSE y R² para train, val y test.
    Devolvemos un diccionario listo para serializar a JSON.
    """
    metrics = {}

    for split_name, X_split, y_split in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        y_pred = model.predict(X_split)
        mae = mean_absolute_error(y_split, y_pred)
        rmse = math.sqrt(mean_squared_error(y_split, y_pred))
        r2 = r2_score(y_split, y_pred)

        metrics[split_name] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
        }

    return metrics


def train_models(X_train, X_val, X_test, y_train, y_val, y_test):
    """
    Entrena:
    - Regresión lineal
    - Random Forest de regresión
    usando el mismo preprocesador.
    """
    preprocessor = build_preprocessor()

    # 1) Regresión lineal
    linreg_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    print("[TRAIN] Entrenando modelo de Regresión Lineal...")
    linreg_pipeline.fit(X_train, y_train)
    linreg_metrics = eval_model(
        linreg_pipeline, X_train, y_train, X_val, y_val, X_test, y_test
    )
    print("[TRAIN] Regresión Lineal - Test:",
          f"MAE={linreg_metrics['test']['MAE']:.3f}, "
          f"RMSE={linreg_metrics['test']['RMSE']:.3f}, "
          f"R2={linreg_metrics['test']['R2']:.3f}")

    # 2) Random Forest (RandomForestRegressor, pero en la memoria lo llamas Random Forest)
    rf_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=200,
                max_depth=None,
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )
    print("[TRAIN] Entrenando modelo Random Forest...")
    rf_pipeline.fit(X_train, y_train)
    rf_metrics = eval_model(
        rf_pipeline, X_train, y_train, X_val, y_val, X_test, y_test
    )
    print("[TRAIN] Random Forest - Test:",
          f"MAE={rf_metrics['test']['MAE']:.3f}, "
          f"RMSE={rf_metrics['test']['RMSE']:.3f}, "
          f"R2={rf_metrics['test']['R2']:.3f}")

    return linreg_pipeline, rf_pipeline, linreg_metrics, rf_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Entrena Regresión Lineal y Random Forest para Delivery_Time (Amazon)."
    )
    parser.add_argument(
        "--amazon-csv",
        type=str,
        default="data/amazon/amazon_delivery.csv",
        help="Ruta al archivo amazon_delivery.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out/amazon/models",
        help="Directorio donde se guardarán los modelos y el reporte.",
    )

    args = parser.parse_args()
    csv_path = Path(args.amazon_csv)
    out_dir = Path(args.out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_base_dataframe(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    linreg_model, rf_model, linreg_metrics, rf_metrics = train_models(
        X_train, X_val, X_test, y_train, y_val, y_test
    )

    # Guardar modelos
    linreg_path = out_dir / "delivery_time_linreg.pkl"
    rf_path = out_dir / "delivery_time_rf.pkl"
    report_path = out_dir / "delivery_time_models_report.json"

    with open(linreg_path, "wb") as f:
        pickle.dump(linreg_model, f)
    with open(rf_path, "wb") as f:
        pickle.dump(rf_model, f)

    # Guardar reporte de métricas
    report = {
        "linear_regression": linreg_metrics,
        "random_forest": rf_metrics,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[TRAIN] Modelo de Regresión Lineal guardado en: {linreg_path}")
    print(f"[TRAIN] Modelo Random Forest guardado en: {rf_path}")
    print(f"[TRAIN] Reporte de métricas guardado en: {report_path}")
    print("[TRAIN] Listo ✅")


if __name__ == "__main__":
    main()

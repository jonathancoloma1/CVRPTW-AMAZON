# amazon_ml_rl.py
#
# Modo "preprocess":
#   - Lee el CSV original de Amazon
#   - Limpia y separa en train/val/test
#
# Modo "train_ml":
#   - Lee train/val/test desde out_dir
#   - Entrena un RandomForestRegressor dentro de un Pipeline de sklearn
#   - Guarda:
#       out_dir/models/delivery_time_model.pkl
#       out_dir/models/delivery_time_meta.json

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TARGET_COL = "Delivery_Time"


def preprocess_csv(csv_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PREPROCESS] Leyendo CSV original desde: {csv_path}")
    df = pd.read_csv(csv_path)

    # Aseguramos que la columna objetivo exista y quitamos filas sin Delivery_Time
    if TARGET_COL not in df.columns:
        raise ValueError(f"No se encontró la columna objetivo '{TARGET_COL}' en el CSV.")

    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    # Mezclar filas para que el split sea aleatorio
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Split 70% / 15% / 15% (train / val / test)
    train_val, test = train_test_split(df, test_size=0.15, random_state=42)
    train, val = train_test_split(train_val, test_size=0.17647, random_state=42)  # 0.15 / 0.85

    print(f"[PREPROCESS] Tamaños: train={len(train)}, val={len(val)}, test={len(test)}")

    train.to_csv(out_dir / "amazon_train.csv", index=False)
    val.to_csv(out_dir / "amazon_val.csv", index=False)
    test.to_csv(out_dir / "amazon_test.csv", index=False)

    print(f"[PREPROCESS] Archivos guardados en: {out_dir}")
    print("[PREPROCESS] Listo ✅")


def run_train_ml(data_dir: Path, out_dir: Path):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "amazon_train.csv"
    val_path = data_dir / "amazon_val.csv"
    test_path = data_dir / "amazon_test.csv"

    if not train_path.exists() or not val_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"No se encuentran amazon_train/val/test.csv en {data_dir}.\n"
            f"Ejecuta primero:\n"
            f"  python amazon_ml_rl.py --mode preprocess --csv data\\amazon\\amazon_delivery.csv --out-dir out\\amazon"
        )

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    # Quitamos filas sin objetivo por seguridad
    df_train = df_train.dropna(subset=[TARGET_COL])
    df_val = df_val.dropna(subset=[TARGET_COL])
    df_test = df_test.dropna(subset=[TARGET_COL])

    y_train = df_train[TARGET_COL].astype(float)
    y_val = df_val[TARGET_COL].astype(float)
    y_test = df_test[TARGET_COL].astype(float)

    # Definimos columnas numéricas y categóricas
    numeric_features = [
        "Agent_Age",
        "Agent_Rating",
        "Store_Latitude",
        "Store_Longitude",
        "Drop_Latitude",
        "Drop_Longitude",
    ]

    categorical_features = [
        "Order_Date",
        "Order_Time",
        "Pickup_Time",
        "Weather",
        "Traffic",
        "Vehicle",
        "Area",
        "Category",
    ]

    # Nos quedamos solo con las columnas que existan en el DataFrame
    numeric_features = [c for c in numeric_features if c in df_train.columns]
    categorical_features = [c for c in categorical_features if c in df_train.columns]

    feature_cols = numeric_features + categorical_features

    X_train = df_train[feature_cols].copy()
    X_val = df_val[feature_cols].copy()
    X_test = df_test[feature_cols].copy()

    print(f"[TRAIN_ML] Leyendo train/val/test desde {data_dir}")
    print(f"[TRAIN_ML] Columnas de entrada: {feature_cols}")
    print(f"[TRAIN_ML] Columna objetivo: {TARGET_COL}")
    print(f"[TRAIN_ML] Tamaños: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # --------------------------------------------------
    # Pipeline de sklearn con imputación + OneHot + RF
    # --------------------------------------------------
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

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=0,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    print("[TRAIN_ML] Entrenando modelo RandomForest (con imputación de NaN)...")
    pipeline.fit(X_train, y_train)

    # -----------------------------------------
    # Evaluación
    # -----------------------------------------
    def eval_split(name, X, y):
        y_pred = pipeline.predict(X)
        mae = mean_absolute_error(y, y_pred)
        rmse = math.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        print(f"[TRAIN_ML] {name}: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")
        return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2)}

    import math

    metrics_train = eval_split("Train", X_train, y_train)
    metrics_val = eval_split("Val", X_val, y_val)
    metrics_test = eval_split("Test", X_test, y_test)

    # -----------------------------------------
    # Guardar modelo y metadatos
    # -----------------------------------------
    model_path = model_dir / "delivery_time_model.pkl"
    meta_path = model_dir / "delivery_time_meta.json"

    save_obj = {
        "pipeline": pipeline,
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
    }

    with open(model_path, "wb") as f:
        pickle.dump(save_obj, f)

    report = {
        "metrics": {
            "train": metrics_train,
            "val": metrics_val,
            "test": metrics_test,
        },
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[TRAIN_ML] Modelo guardado en: {model_path}")
    print(f"[TRAIN_ML] Reporte guardado en: {meta_path}")
    print("[TRAIN_ML] Listo ✅")


def main():
    parser = argparse.ArgumentParser(description="Preprocesamiento y entrenamiento ML para Amazon Delivery.")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["preprocess", "train_ml"],
        help="Modo de ejecución: preprocess o train_ml",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Ruta al CSV original de Amazon (para mode=preprocess)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Carpeta con amazon_train/val/test.csv (para mode=train_ml)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Carpeta de salida (preprocess/train_ml)",
    )

    args = parser.parse_args()
    out_dir = Path(args.out-dir) if hasattr(args, "out-dir") else Path(args.out_dir)  # safeguard
    out_dir = Path(args.out_dir)

    if args.mode == "preprocess":
        if args.csv is None:
            raise ValueError("Debes indicar --csv para mode=preprocess.")
        preprocess_csv(Path(args.csv), out_dir)
    elif args.mode == "train_ml":
        if args.data_dir is None:
            raise ValueError("Debes indicar --data-dir para mode=train_ml.")
        run_train_ml(Path(args.data_dir), out_dir)
    else:
        raise ValueError(f"Modo desconocido: {args.mode}")


if __name__ == "__main__":
    main()

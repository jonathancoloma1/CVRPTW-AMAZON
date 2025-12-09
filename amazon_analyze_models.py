#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Analiza los modelos de entrega de Amazon:
- Regresión lineal: coeficientes por variable (tras OneHotEncoder).
- Random Forest: importancia agrupada por variable original.

Soporta dos formatos de guardado:
- pipeline directo (sklearn Pipeline),
- dict con clave "pipeline" (como en amazon_ml_rl.py).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pickle


# -------------------------------------------------------------------
# Helpers para cargar el modelo y detectar steps
# -------------------------------------------------------------------

def load_pipeline_from_pickle(model_path: Path):
    """
    Carga el pickle que puede ser:
    - un Pipeline de sklearn,
    - o un dict con la clave "pipeline".
    """
    with open(model_path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, dict):
        if "pipeline" in obj:
            pipe = obj["pipeline"]
        else:
            raise ValueError(
                f"El archivo {model_path} es un dict pero no tiene la clave 'pipeline'. "
                f"Claves disponibles: {list(obj.keys())}"
            )
    else:
        pipe = obj

    return pipe


def guess_pre_and_model(pipe, model_kind: str):
    """
    Detecta automáticamente:
    - preprocesador: step con atributo 'transformers_' (ColumnTransformer),
    - modelo:
        * si model_kind == 'linreg'  -> tiene 'coef_'
        * si model_kind == 'rf'      -> tiene 'feature_importances_'.
    """
    pre = None
    model = None

    for name, step in pipe.named_steps.items():
        if pre is None and hasattr(step, "transformers_"):
            pre = step

        if model_kind == "linreg" and model is None and hasattr(step, "coef_"):
            model = step

        if model_kind == "rf" and model is None and hasattr(step, "feature_importances_"):
            model = step

    if pre is None or model is None:
        raise ValueError(
            "No se pudieron detectar automáticamente el preprocesador y el modelo.\n"
            f"Steps disponibles en el pipeline: {list(pipe.named_steps.keys())}\n"
            f"model_kind={model_kind}"
        )

    return pre, model


def extract_feature_names(preprocessor):
    """
    Reconstruye la lista de nombres de columnas después del ColumnTransformer:
    - Primero las numéricas (sin cambiar el nombre).
    - Luego las categóricas expandidas por OneHotEncoder.
    Devuelve:
      feature_names_expanded, original_feature_for_each
    """
    feature_names = []
    orig_feature_for_each = []

    transformers = preprocessor.transformers_

    for name, transformer, cols in transformers:
        if name == "num":
            # columnas numéricas originales
            for col in cols:
                feature_names.append(col)
                orig_feature_for_each.append(col)
        elif name == "cat":
            # pipeline con OneHotEncoder
            ohe = transformer.named_steps["onehot"]
            cat_features = cols  # columnas categóricas originales
            for feat_name, cats in zip(cat_features, ohe.categories_):
                for c in cats:
                    feature_names.append(f"{feat_name}={c}")
                    orig_feature_for_each.append(feat_name)
        else:
            # ignorar otros transformadores si los hubiera
            pass

    return feature_names, orig_feature_for_each


# -------------------------------------------------------------------
# Análisis de la REGRESIÓN LINEAL
# -------------------------------------------------------------------

def analyze_linear(model_path: Path, out_dir: Path):
    print("\n=== Análisis REGRESIÓN LINEAL ===")
    pipe = load_pipeline_from_pickle(model_path)

    pre, reg = guess_pre_and_model(pipe, model_kind="linreg")

    feature_names, orig_for_each = extract_feature_names(pre)
    coefs = np.asarray(reg.coef_).ravel()
    intercept = float(reg.intercept_)

    df = pd.DataFrame(
        {
            "feature_expanded": feature_names,
            "coef": coefs,
            "abs_coef": np.abs(coefs),
            "original_feature": orig_for_each,
        }
    ).sort_values("abs_coef", ascending=False)

    print(f"Intercepto: {intercept:.4f}")
    print("\nTop 15 coeficientes (en valor absoluto):")
    print(df[["feature_expanded", "coef"]].head(15).to_string(index=False))

    # Agrupar por variable original para ver la contribución total
    grouped = (
        df.groupby("original_feature")["abs_coef"]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nImportancia (aprox.) por variable original (suma |coef|):")
    print(grouped.to_string())

    # Guardar en CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "linreg_coeffs.csv", index=False)
    grouped.to_csv(out_dir / "linreg_coeffs_grouped.csv", header=["sum_abs_coef"])

    print(f"\n[OUT] Coeficientes detallados guardados en: {out_dir/'linreg_coeffs.csv'}")
    print(f"[OUT] Agrupación por variable guardada en: {out_dir/'linreg_coeffs_grouped.csv'}")


# -------------------------------------------------------------------
# Análisis del RANDOM FOREST
# -------------------------------------------------------------------

def analyze_random_forest(model_path: Path, out_dir: Path):
    print("\n=== Análisis RANDOM FOREST ===")
    pipe = load_pipeline_from_pickle(model_path)

    pre, rf = guess_pre_and_model(pipe, model_kind="rf")

    feature_names, orig_for_each = extract_feature_names(pre)
    importances = np.asarray(rf.feature_importances_).ravel()

    df = pd.DataFrame(
        {
            "feature_expanded": feature_names,
            "importance": importances,
            "original_feature": orig_for_each,
        }
    ).sort_values("importance", ascending=False)

    print("\nTop 15 features (Random Forest):")
    print(df[["feature_expanded", "importance"]].head(15).to_string(index=False))

    # Agrupar por variable original
    grouped = (
        df.groupby("original_feature")["importance"]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nImportancia agregada por variable original (en %):")
    print((grouped * 100).round(2).to_string(header=["importance_%"]))

    # Guardar en CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "rf_importances_expanded.csv", index=False)
    grouped.to_csv(out_dir / "rf_importances_grouped.csv", header=["importance"])

    print(
        f"\n[OUT] Importancias detalladas guardadas en: "
        f"{out_dir/'rf_importances_expanded.csv'}"
    )
    print(
        f"[OUT] Importancias agrupadas guardadas en: "
        f"{out_dir/'rf_importances_grouped.csv'}"
    )


# -------------------------------------------------------------------
# main
# -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analiza modelos (LR y RF) de tiempo de entrega de Amazon."
    )
    parser.add_argument(
        "--linreg-model",
        type=str,
        default="out/amazon/models/delivery_time_linreg.pkl",
        help="Ruta al modelo de regresión lineal (pipeline o dict con 'pipeline').",
    )
    parser.add_argument(
        "--rf-model",
        type=str,
        default="out/amazon/models/delivery_time_model.pkl",
        help="Ruta al modelo Random Forest (pipeline o dict con 'pipeline').",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out/amazon/model_analysis",
        help="Carpeta de salida para CSVs de análisis.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    linreg_path = Path(args.linreg_model)
    if linreg_path.exists():
        analyze_linear(linreg_path, out_dir)
    else:
        print(f"[WARN] No se encontró modelo lineal en {linreg_path}, se omite análisis de LR.")

    rf_path = Path(args.rf_model)
    if rf_path.exists():
        analyze_random_forest(rf_path, out_dir)
    else:
        print(f"[WARN] No se encontró modelo RF en {rf_path}, se omite análisis de RF.")


if __name__ == "__main__":
    main()

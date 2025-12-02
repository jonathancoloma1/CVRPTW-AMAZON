import argparse
from pathlib import Path
import math
import random
import pickle
import json
from typing import Tuple

import numpy as np
import pandas as pd


def load_data_and_model(data_dir: Path):
    """
    Carga:
      - amazon_test.csv
      - models/delivery_time_model.pkl  (puede ser un pipeline o un dict)
      - models/delivery_time_report.json (meta opcional)

    Devuelve:
      df_test, pipeline, feature_cols, target_col
    """
    data_dir = Path(data_dir)
    test_path = data_dir / "amazon_test.csv"
    model_path = data_dir / "models" / "delivery_time_model.pkl"
    meta_path = data_dir / "models" / "delivery_time_report.json"

    if not test_path.exists():
        raise FileNotFoundError(
            f"No se encuentra {test_path}. "
            f"Ejecuta primero amazon_ml_rl.py --mode preprocess."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encuentra {model_path}. "
            f"Ejecuta primero amazon_ml_rl.py --mode train_ml."
        )

    df_test = pd.read_csv(test_path)

    # ---------- CARGA ROBUSTA DEL MODELO ----------
    with open(model_path, "rb") as f:
        model_obj = pickle.load(f)

    pipeline = None
    model_feature_cols = None
    model_target_col = None

    if isinstance(model_obj, dict):
        # Caso: guardaste algo como {"pipeline": pipeline, "feature_cols": [...], "target_col": "..."}
        if "pipeline" in model_obj:
            pipeline = model_obj["pipeline"]
        else:
            # Por si alguien guardó directamente un dict raro, lo usamos tal cual (pero dará error si no tiene .predict)
            pipeline = model_obj
        model_feature_cols = model_obj.get("feature_cols")
        model_target_col = model_obj.get("target_col")
    else:
        # Caso antiguo/simple: se guardó directamente el Pipeline de sklearn
        pipeline = model_obj

    # ---------- CARGA DEL META (SI EXISTE) ----------
    meta_feature_cols = None
    meta_target_col = None

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta_feature_cols = meta.get("feature_cols")
        meta_target_col = meta.get("target_col")

    # ---------- DECIDIR FEATURE_COLS Y TARGET_COL ----------
    # Prioridad: meta.json > info dentro del .pkl > defaults
    if meta_feature_cols is not None:
        feature_cols = meta_feature_cols
    elif model_feature_cols is not None:
        feature_cols = model_feature_cols
    else:
        feature_cols = [
            "Agent_Age",
            "Agent_Rating",
            "Store_Latitude",
            "Store_Longitude",
            "Drop_Latitude",
            "Drop_Longitude",
            "Order_ID",
            "Order_Date",
            "Order_Time",
            "Pickup_Time",
            "Weather",
            "Traffic",
            "Vehicle",
            "Area",
            "Category",
        ]

    if meta_target_col is not None:
        target_col = meta_target_col
    elif model_target_col is not None:
        target_col = model_target_col
    else:
        target_col = "Delivery_Time"

    if pipeline is None:
        raise RuntimeError(
            "No se pudo extraer el pipeline del archivo "
            f"{model_path}. Vuelve a entrenar amazon_ml_rl.py --mode train_ml."
        )

    return df_test, pipeline, feature_cols, target_col


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.asin(math.sqrt(a))
    return r * c


def pick_store_by_rank(df: pd.DataFrame, rank: int) -> Tuple[float, float, pd.DataFrame]:
    """
    Agrupa por (Store_Latitude, Store_Longitude),
    ordena por número de pedidos y devuelve la tienda de rango `rank` (0 = más pedidos).
    """
    if "Store_Latitude" not in df.columns or "Store_Longitude" not in df.columns:
        raise ValueError("El dataset no tiene Store_Latitude / Store_Longitude.")

    df = df.copy()
    df["store_key"] = list(zip(df["Store_Latitude"], df["Store_Longitude"]))
    counts = df.groupby("store_key").size().reset_index(name="n")
    counts = counts.sort_values("n", ascending=False).reset_index(drop=True)

    if len(counts) == 0:
        raise ValueError("No se encontraron tiendas en el dataset.")

    if rank < 0:
        rank = 0
    if rank >= len(counts):
        rank = len(counts) - 1

    store_lat, store_lon = counts.loc[rank, "store_key"]
    df_store = df[df["store_key"] == (store_lat, store_lon)].copy()
    df_store = df_store.reset_index(drop=True)
    return store_lat, store_lon, df_store


def build_nodes_with_windows(
    df_store: pd.DataFrame,
    feature_cols,
    target_col: str,
    pipeline,
    max_customers: int,
    store_lat: float,
    store_lon: float,
    window_factor: float = 1.2,
    service_time_min: float = 5.0,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Construye los nodos (depósito + clientes) usando:
      - Predicción de Delivery_Time (ML) para cada pedido
      - Ventanas de tiempo basadas en Delivery_Time real (target_col)
    """
    df_store = df_store.copy()
    n_orders = len(df_store)
    if n_orders == 0:
        raise ValueError(
            "La tienda seleccionada no tiene pedidos en el conjunto de test."
        )

    # Limitar a max_customers
    if max_customers is None or max_customers <= 0:
        max_customers = n_orders
    max_customers = min(max_customers, n_orders)

    df_store = df_store.sample(n=max_customers, random_state=seed).reset_index(
        drop=True
    )

    # --- Predicción del tiempo de entrega (modelo ML) por pedido ---
    X = df_store[feature_cols].copy()
    y_pred = pipeline.predict(X)
    df_store["_pred_delivery_time"] = y_pred

    # --- Ventanas de tiempo sintéticas basadas en Delivery_Time real ---
    if target_col not in df_store.columns:
        raise ValueError(f"target_col {target_col} no está en el dataset.")
    df_store["_delivery_real"] = df_store[target_col].astype(float)

    ready_times = []
    due_times = []
    service_times = []

    for i in range(len(df_store)):
        real_t = float(df_store.loc[i, "_delivery_real"])
        if not math.isfinite(real_t) or real_t <= 0:
            real_t = float(df_store["_delivery_real"].median())
        ready = 0.0
        due = real_t * window_factor  # ventana basada en Delivery_Time
        ready_times.append(ready)
        due_times.append(due)
        service_times.append(service_time_min)

    df_store["_ready_time"] = ready_times
    df_store["_due_time"] = due_times
    df_store["_service_time"] = service_times

    # --- DataFrame de nodos: nodo 0 = depósito ---
    rows = []

    rows.append(
        {
            "node_index": 0,
            "is_depot": 1,
            "order_id": "",
            "store_lat": store_lat,
            "store_lon": store_lon,
            "drop_lat": store_lat,
            "drop_lon": store_lon,
            "area": "",
            "vehicle": "",
            "weather": "",
            "traffic": "",
            "category": "",
            "delivery_time_dataset": 0.0,
            "pred_delivery_time": 0.0,
            "ready_time": 0.0,
            "due_time": max(due_times) + 60.0,  # ventana amplia para depósito
            "service_time": 0.0,
        }
    )

    for i, row in df_store.iterrows():
        rows.append(
            {
                "node_index": i + 1,
                "is_depot": 0,
                "order_id": str(row.get("Order_ID", "")),
                "store_lat": float(row["Store_Latitude"]),
                "store_lon": float(row["Store_Longitude"]),
                "drop_lat": float(row["Drop_Latitude"]),
                "drop_lon": float(row["Drop_Longitude"]),
                "area": str(row.get("Area", "")),
                "vehicle": str(row.get("Vehicle", "")),
                "weather": str(row.get("Weather", "")),
                "traffic": str(row.get("Traffic", "")),
                "category": str(row.get("Category", "")),
                "delivery_time_dataset": float(row["_delivery_real"]),
                "pred_delivery_time": float(row["_pred_delivery_time"]),
                "ready_time": float(row["_ready_time"]),
                "due_time": float(row["_due_time"]),
                "service_time": float(row["_service_time"]),
            }
        )

    nodes_df = pd.DataFrame(rows)
    return nodes_df


def build_time_matrix(nodes_df: pd.DataFrame) -> np.ndarray:
    """
    Matriz M_time:
      - Usa distancias geográficas entre nodos
      - Escala usando el tiempo de entrega predicho por el modelo (pred_delivery_time)
        para capturar clima, tráfico, área, vehículo, etc.
    """
    coords = list(zip(nodes_df["drop_lat"], nodes_df["drop_lon"]))
    n = len(coords)
    M = np.zeros((n, n), dtype=float)

    store_lat = float(nodes_df.loc[0, "store_lat"])
    store_lon = float(nodes_df.loc[0, "store_lon"])

    # Distancia del depósito a cada cliente
    dist_store = []
    for i in range(n):
        lat_i, lon_i = coords[i]
        d = haversine_km(store_lat, store_lon, lat_i, lon_i)
        dist_store.append(d)
    dist_store = np.array(dist_store)

    pred_times = nodes_df["pred_delivery_time"].values.astype(float)
    eps = 1e-3

    for i in range(n):
        for j in range(n):
            if i == j:
                M[i, j] = 0.0
            else:
                lat_i, lon_i = coords[i]
                lat_j, lon_j = coords[j]
                d_ij = haversine_km(lat_i, lon_i, lat_j, lon_j)

                if j == 0:
                    # vuelta al depósito ~ mitad del tiempo de entrega del cliente i
                    M[i, j] = max(pred_times[i], 1.0) * 0.5
                elif i == 0:
                    # salida del depósito hacia j ~ tiempo de entrega individual de j
                    M[i, j] = max(pred_times[j], 1.0)
                else:
                    # arco i->j escalado por la "velocidad efectiva" asociada a j
                    base = dist_store[j]
                    if base < eps:
                        base = eps
                    t_per_km = max(pred_times[j], 1.0) / base
                    M[i, j] = t_per_km * d_ij

    return M


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Genera nodos + matriz de tiempos para Amazon "
            "usando ventanas de tiempo sintéticas basadas en Delivery_Time."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directorio con amazon_train/val/test y el modelo entrenado (por ejemplo out/amazon).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directorio de salida donde se guardarán amazon_nodes_demo.csv y amazon_time_matrix_demo.csv.",
    )
    parser.add_argument(
        "--max-customers",
        type=int,
        default=30,
        help="Número máximo de clientes (pedidos) a muestrear para la instancia.",
    )
    parser.add_argument(
        "--store-index",
        type=int,
        default=0,
        help="Índice de la tienda según número de pedidos (0 = la que tiene más).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Semilla aleatoria para el muestreo de pedidos.",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TIME_ORACLE] Leyendo test + modelo desde: {data_dir}")
    df_test, pipeline, feature_cols, target_col = load_data_and_model(data_dir)

    print(
        f"[TIME_ORACLE] Seleccionando tienda con store_index={args.store_index} "
        f"(0 = la de más pedidos)"
    )
    store_lat, store_lon, df_store = pick_store_by_rank(df_test, args.store_index)
    print(
        f"[TIME_ORACLE] Tienda elegida: store_lat={store_lat}, "
        f"store_lon={store_lon}, num_pedidos={len(df_store)}"
    )

    nodes_df = build_nodes_with_windows(
        df_store=df_store,
        feature_cols=feature_cols,
        target_col=target_col,
        pipeline=pipeline,
        max_customers=args.max_customers,
        store_lat=store_lat,
        store_lon=store_lon,
        window_factor=1.2,
        service_time_min=5.0,
        seed=args.seed,
    )

    print(f"[TIME_ORACLE] Nodos generados: {len(nodes_df)} (incluye depósito)")
    nodes_path = out_dir / "amazon_nodes_demo.csv"
    nodes_df.to_csv(nodes_path, index=False)
    print(f"[TIME_ORACLE] Nodos guardados en: {nodes_path}")

    M_time = build_time_matrix(nodes_df)
    mat_path = out_dir / "amazon_time_matrix_demo.csv"
    df_M = pd.DataFrame(
        M_time, index=nodes_df["node_index"], columns=nodes_df["node_index"]
    )
    df_M.to_csv(mat_path)
    print(f"[TIME_ORACLE] Matriz de tiempos guardada en: {mat_path}")

    meta = {
        "store_lat": float(store_lat),
        "store_lon": float(store_lon),
        "max_customers": int(args.max_customers),
        "store_index": int(args.store_index),
        "seed": int(args.seed),
        "window_factor": 1.2,
        "service_time_min": 5.0,
    }
    meta_path = out_dir / "amazon_oracle_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[TIME_ORACLE] Meta info guardada en: {meta_path}")
    print("[TIME_ORACLE] Listo ✅")


if __name__ == "__main__":
    main()

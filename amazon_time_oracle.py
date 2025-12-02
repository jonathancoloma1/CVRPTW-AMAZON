import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd


# ============================================================
# Utils
# ============================================================

def haversine_km(lat1, lon1, lat2, lon2):
    """
    Distancia en km entre dos puntos (lat, lon) usando fórmula de Haversine.
    """
    R = 6371.0  # radio de la Tierra en km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


# ============================================================
# 1) Elegir tienda y clientes de esa tienda
# ============================================================

def select_store_and_customers(
    df_amazon: pd.DataFrame,
    max_customers: int = 30,
    store_index: int = 0,
    seed: int = 123,
):
    """
    Selecciona una tienda (Store_Latitude, Store_Longitude) y luego hasta
    max_customers clientes de esa misma tienda.

    - store_index = 0 -> tienda con más pedidos.
    - store_index = 1 -> segunda tienda con más pedidos, etc.
    """

    rng = np.random.default_rng(seed)

    # Validar columnas necesarias
    required_cols = ["Store_Latitude", "Store_Longitude"]
    for col in required_cols:
        if col not in df_amazon.columns:
            raise ValueError(f"Falta la columna '{col}' en el dataset de Amazon.")

    df = df_amazon.copy()

    # Clave de tienda: redondeamos un poco para agrupar
    df["store_key"] = (
        df["Store_Latitude"].round(6).astype(str)
        + "_"
        + df["Store_Longitude"].round(6).astype(str)
    )

    # Contar pedidos por tienda
    store_counts = df["store_key"].value_counts()
    if store_counts.empty:
        raise ValueError("No se encontraron tiendas en el dataset.")

    stores_sorted = store_counts.index.tolist()

    if store_index < 0 or store_index >= len(stores_sorted):
        print(
            f"[ORACLE] WARN: store_index={store_index} fuera de rango "
            f"(0..{len(stores_sorted)-1}). Se usa la tienda 0."
        )
        store_index = 0

    chosen_key = stores_sorted[store_index]
    n_orders_store = store_counts[chosen_key]

    lat_str, lon_str = chosen_key.split("_")
    store_lat = float(lat_str)
    store_lon = float(lon_str)

    df_store = df[df["store_key"] == chosen_key].copy().reset_index(drop=True)

    print(
        f"[ORACLE] Tienda elegida (index={store_index}): "
        f"Store_Latitude={store_lat}, Store_Longitude={store_lon}, "
        f"{n_orders_store} pedidos en total en el dataset."
    )

    # Elegir hasta max_customers pedidos de esa tienda
    if len(df_store) > max_customers:
        df_sample = df_store.sample(n=max_customers, random_state=seed).reset_index(drop=True)
        print(f"[ORACLE] Muestreo de {max_customers} pedidos de esa tienda.")
    else:
        df_sample = df_store
        print(
            f"[ORACLE] La tienda tiene solo {len(df_store)} pedidos; "
            f"se usan todos (max_customers={max_customers})."
        )

    return df_sample, store_lat, store_lon


# ============================================================
# 2) Construir nodos (DEPOT + clientes de esa tienda)
# ============================================================

def build_nodes_single_store(df_sample: pd.DataFrame, store_lat: float, store_lon: float) -> pd.DataFrame:
    """
    Construye tabla de nodos tipo 'amazon_nodes_demo.csv'.

    Columnas:
      - node_index (int): 0 = depósito, 1..N = clientes.
      - is_depot (int): 1 si es depósito, 0 si cliente.
      - order_id
      - store_lat, store_lon
      - drop_lat, drop_lon
      - area, vehicle, weather, traffic, category
      - delivery_time_dataset (Delivery_Time del CSV original)

    Todos los clientes son de la MISMA tienda (store_lat, store_lon).
    """

    rows = []

    # DEPOT en índice 0
    rows.append(
        {
            "node_index": 0,
            "is_depot": 1,
            "order_id": None,
            "store_lat": store_lat,
            "store_lon": store_lon,
            "drop_lat": np.nan,
            "drop_lon": np.nan,
            "area": None,
            "vehicle": None,
            "weather": None,
            "traffic": None,
            "category": None,
            "delivery_time_dataset": 0.0,
        }
    )

    # Clientes: 1..N
    for i, row in df_sample.iterrows():
        node_idx = i + 1
        rows.append(
            {
                "node_index": node_idx,
                "is_depot": 0,
                "order_id": row.get("Order_ID", None),
                "store_lat": store_lat,
                "store_lon": store_lon,
                "drop_lat": row.get("Drop_Latitude", np.nan),
                "drop_lon": row.get("Drop_Longitude", np.nan),
                "area": row.get("Area", None),
                "vehicle": row.get("Vehicle", None),
                "weather": row.get("Weather", None),
                "traffic": row.get("Traffic", None),
                "category": row.get("Category", None),
                "delivery_time_dataset": float(row.get("Delivery_Time", 0.0)),
            }
        )

    nodes_df = pd.DataFrame(rows)
    return nodes_df


# ============================================================
# 3) Construir matriz de tiempos (geométrica)
# ============================================================

def build_time_matrix(nodes_df: pd.DataFrame, speed_kmh: float = 40.0) -> pd.DataFrame:
    """
    Construye una matriz de tiempos (minutos) basada en distancia geométrica,
    usando una velocidad promedio speed_kmh.

    - Index y columnas: node_index (0=depot, 1..N clientes).
    """

    if "node_index" not in nodes_df.columns:
        raise ValueError("nodes_df debe tener columna 'node_index'.")

    # Para cada nodo, elegimos la posición para los arcos:
    # - Depósito: (store_lat, store_lon)
    # - Cliente: (drop_lat, drop_lon)
    node_indices = nodes_df["node_index"].tolist()
    lat_array = []
    lon_array = []

    for _, row in nodes_df.iterrows():
        if row["is_depot"] == 1:
            lat_array.append(float(row["store_lat"]))
            lon_array.append(float(row["store_lon"]))
        else:
            lat_array.append(float(row["drop_lat"]))
            lon_array.append(float(row["drop_lon"]))

    lat_array = np.array(lat_array)
    lon_array = np.array(lon_array)
    n = len(node_indices)

    # Matriz de tiempos en minutos
    M = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                M[i, j] = 0.0
            else:
                d_km = haversine_km(lat_array[i], lon_array[i], lat_array[j], lon_array[j])
                time_hours = d_km / speed_kmh
                time_minutes = time_hours * 60.0
                M[i, j] = time_minutes

    df_M = pd.DataFrame(M, index=node_indices, columns=node_indices)
    return df_M


# ============================================================
# main()
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Construye una instancia de VRP de Amazon para UNA tienda: "
            "amazon_nodes_demo.csv + amazon_time_matrix_demo.csv"
        )
    )
    parser.add_argument(
        "--amazon-csv",
        type=str,
        required=True,
        help="Ruta al dataset original de Amazon (por ejemplo data\\amazon\\amazon_delivery.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Carpeta de salida donde se guardarán los archivos de nodos y matriz.",
    )
    parser.add_argument(
        "--max-customers",
        type=int,
        default=30,
        help="Máximo de clientes/pedidos de la tienda seleccionada (por defecto 30).",
    )
    parser.add_argument(
        "--store-index",
        type=int,
        default=0,
        help="0 = tienda con más pedidos, 1 = segunda tienda, etc.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Semilla aleatoria para muestreo de pedidos.",
    )
    args = parser.parse_args()

    amazon_csv = Path(args.amazon_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ORACLE] Leyendo dataset de Amazon desde: {amazon_csv}")
    df_amazon = pd.read_csv(amazon_csv)

    # 1) Elegir tienda y clientes de esa tienda
    df_sample, store_lat, store_lon = select_store_and_customers(
        df_amazon=df_amazon,
        max_customers=args.max_customers,
        store_index=args.store_index,
        seed=args.seed,
    )

    print(f"[ORACLE] Instancia con {len(df_sample)} clientes de una misma tienda.")

    # 2) Construir nodos (DEPOT + clientes)
    nodes_df = build_nodes_single_store(df_sample, store_lat, store_lon)
    nodes_path = out_dir / "amazon_nodes_demo.csv"
    nodes_df.to_csv(nodes_path, index=False)
    print(f"[ORACLE] Nodos guardados en: {nodes_path}")

    # 3) Construir matriz de tiempos (geométrica)
    M_df = build_time_matrix(nodes_df, speed_kmh=40.0)
    matrix_path = out_dir / "amazon_time_matrix_demo.csv"
    M_df.to_csv(matrix_path, index=True)
    print(f"[ORACLE] Matriz de tiempos guardada en: {matrix_path}")

    print("[ORACLE] Listo ✅")


if __name__ == "__main__":
    main()

# amazon_experiment_compare.py

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ------------------------------
# Helpers básicos
# ------------------------------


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


def load_time_matrix_np(matrix_csv: Path) -> Tuple[np.ndarray, List[int]]:
    df_M = pd.read_csv(matrix_csv, index_col=0)
    df_M = df_M.sort_index()
    labels = df_M.index.to_list()
    M = df_M.loc[labels, labels].values.astype(float)
    return M, labels


def load_nodes(nodes_csv: Path) -> pd.DataFrame:
    nodes_df = pd.read_csv(nodes_csv)
    if "node_index" not in nodes_df.columns:
        raise ValueError("nodes_csv no tiene columna 'node_index'.")
    nodes_df = nodes_df.sort_values("node_index").reset_index(drop=True)
    if nodes_df.loc[0, "is_depot"] != 1:
        raise ValueError(
            "Se espera que el nodo con node_index=0 sea el depósito (is_depot=1)."
        )
    return nodes_df


def build_geom_matrix(nodes_df: pd.DataFrame) -> np.ndarray:
    """
    Matriz geométrica basada en distancias en km (para el óptimo geométrico).
    """
    coords = list(zip(nodes_df["drop_lat"], nodes_df["drop_lon"]))
    n = len(coords)
    M_geom = np.zeros((n, n), dtype=float)
    for i in range(n):
        lat_i, lon_i = coords[i]
        for j in range(n):
            if i == j:
                M_geom[i, j] = 0.0
            else:
                lat_j, lon_j = coords[j]
                d_km = haversine_km(lat_i, lon_i, lat_j, lon_j)
                # Tomamos "coste geométrico" = distancia en km
                M_geom[i, j] = d_km
    return M_geom


# ------------------------------
# Métricas de una solución
# ------------------------------


def compute_solution_metrics(
    routes: List[List[int]],
    M_eval: np.ndarray,
    nodes_df: pd.DataFrame,
) -> Tuple[int, float, float]:
    """
    Devuelve:
      num_vehicles, total_dist_km, total_time_eval
    donde total_time_eval es suma M_eval[a,b] sobre todos los arcos.
    """
    num_vehicles = len(routes)
    total_dist_km = 0.0
    total_time = 0.0

    drop_lat = nodes_df["drop_lat"].values
    drop_lon = nodes_df["drop_lon"].values

    for r in routes:
        for i in range(len(r) - 1):
            a = r[i]
            b = r[i + 1]
            total_time += M_eval[a, b]
            lat1, lon1 = drop_lat[a], drop_lon[a]
            lat2, lon2 = drop_lat[b], drop_lon[b]
            total_dist_km += haversine_km(lat1, lon1, lat2, lon2)

    return num_vehicles, total_dist_km, total_time


def objective_tuple(
    routes: List[List[int]],
    M_eval: np.ndarray,
    nodes_df: pd.DataFrame,
) -> Tuple[int, float, float]:
    """
    Jerarquía solicitada:
      1) num_vehicles
      2) distancia total (km)
      3) tiempo total (en unidades de la matriz M_eval)
    """
    nv, d_km, t = compute_solution_metrics(routes, M_eval, nodes_df)
    return (nv, d_km, t)


# ------------------------------
# Construcción solución inicial
# ------------------------------


def build_initial_routes_nnh(
    M: np.ndarray,
    max_stops: int,
    rng: np.random.Generator,
) -> List[List[int]]:
    """
    Construye rutas iniciales con Nearest Neighbor + límite de max_stops clientes por vehículo.
    """
    n = M.shape[0]
    customers = list(range(1, n))
    routes: List[List[int]] = []

    while customers:
        route = [0]
        current = 0
        while customers and (len(route) - 1) < max_stops:
            best_c = None
            best_cost = float("inf")
            for c in customers:
                cost = M[current, c]
                if cost < best_cost:
                    best_cost = cost
                    best_c = c
            route.append(best_c)
            customers.remove(best_c)
            current = best_c
        route.append(0)
        routes.append(route)

    return routes


# ------------------------------
# Operadores ALNS
# ------------------------------


def two_opt_route(route: List[int], M: np.ndarray) -> List[int]:
    """
    2-opt simple sobre una ruta (mantiene 0 al inicio y al final).
    Usa M como matriz de evaluación.
    """
    best = route[:]
    improved = True
    n = len(best)

    def route_cost(rt):
        return sum(M[rt[i], rt[i + 1]] for i in range(len(rt) - 1))

    best_cost = route_cost(best)

    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                if j == i + 1:
                    continue
                new_route = best[:i] + best[i:j][::-1] + best[j:]
                new_cost = route_cost(new_route)
                if new_cost + 1e-9 < best_cost:
                    best = new_route
                    best_cost = new_cost
                    improved = True
                    break
            if improved:
                break

    return best


def random_removal(
    routes: List[List[int]],
    q: int,
    rng: np.random.Generator,
) -> Tuple[List[List[int]], List[int]]:
    """
    Elimina q clientes aleatorios (no depósitos) de las rutas.
    Devuelve nuevas rutas + lista de clientes removidos.
    """
    customers = []
    for r in routes:
        customers.extend(r[1:-1])
    if q > len(customers):
        q = len(customers)
    removed = list(rng.choice(customers, size=q, replace=False))

    new_routes: List[List[int]] = []
    for r in routes:
        new_r = [0]
        for node in r[1:-1]:
            if node not in removed:
                new_r.append(node)
        new_r.append(0)
        if len(new_r) > 2:
            new_routes.append(new_r)

    return new_routes, removed


def greedy_insert_customers(
    routes: List[List[int]],
    removed: List[int],
    M_eval: np.ndarray,
    nodes_df: pd.DataFrame,
    max_stops: int,
    rng: np.random.Generator,
) -> List[List[int]]:
    """
    Inserta los clientes removidos eligiendo, para cada uno, la mejor posición
    según la función objetivo (jerarquía).
    """
    for c in removed:
        best_routes = None
        best_obj = None

        # Intentar insertar en rutas existentes
        for r_idx, r in enumerate(routes):
            current_stops = len(r) - 2
            if current_stops >= max_stops:
                continue
            for pos in range(1, len(r)):  # entre 0..0
                new_r = r[:pos] + [c] + r[pos:]
                new_routes = [list(rr) for rr in routes]
                new_routes[r_idx] = new_r
                obj = objective_tuple(new_routes, M_eval, nodes_df)
                if (best_obj is None) or (obj < best_obj):
                    best_obj = obj
                    best_routes = new_routes

        # Si no cabe en ninguna ruta (todas llenas), crear una nueva
        if best_routes is None:
            new_route = [0, c, 0]
            routes.append(new_route)
        else:
            routes = best_routes

    return routes


# ------------------------------
# ALNS global
# ------------------------------


def alns_vrp(
    M_eval: np.ndarray,
    nodes_df: pd.DataFrame,
    max_stops: int,
    time_limit: float,
    iters: int,
    rng: np.random.Generator,
    init_routes: List[List[int]] = None,
) -> Tuple[List[List[int]], Tuple[int, float, float], float]:
    """
    Ejecuta ALNS básico con:
      - random removal
      - greedy insert
      - 2-opt ocasional
    Devuelve rutas_best, métricas_best, runtime_seconds.
    """
    start = time.time()

    if init_routes is None:
        current_routes = build_initial_routes_nnh(M_eval, max_stops, rng)
    else:
        current_routes = [list(r) for r in init_routes]

    best_routes = [list(r) for r in current_routes]
    best_obj = objective_tuple(best_routes, M_eval, nodes_df)

    iter_count = 0
    two_opt_interval = 20

    while iter_count < iters and (time.time() - start) < time_limit:
        iter_count += 1

        total_customers = sum(len(r) - 2 for r in current_routes)
        q = max(1, int(0.2 * total_customers))

        new_routes, removed = random_removal(current_routes, q, rng)
        new_routes = greedy_insert_customers(
            new_routes,
            removed,
            M_eval,
            nodes_df,
            max_stops,
            rng,
        )

        # 2-opt de vez en cuando
        if iter_count % two_opt_interval == 0:
            improved_routes = []
            for r in new_routes:
                if len(r) > 3:
                    improved_routes.append(two_opt_route(r, M_eval))
                else:
                    improved_routes.append(r)
            new_routes = improved_routes

        new_obj = objective_tuple(new_routes, M_eval, nodes_df)

        # Aceptación tipo "mejor o igual"
        if new_obj <= best_obj:
            best_obj = new_obj
            best_routes = [list(r) for r in new_routes]
            current_routes = new_routes
        else:
            # Pequeña probabilidad de aceptar solución peor (diversificación)
            if rng.random() < 0.05:
                current_routes = new_routes

    runtime = time.time() - start
    nv, d_km, t_eval = compute_solution_metrics(best_routes, M_eval, nodes_df)
    return best_routes, (nv, d_km, t_eval), runtime


# ------------------------------
# Visualización centrando depósito
# ------------------------------


def compute_centered_jitter_coords(
    nodes_df: pd.DataFrame,
    jitter_scale: float = 0.004,
    seed: int = 0,
):
    """
    Genera coordenadas SOLO PARA VISUALIZACIÓN:
      - Centra el depósito en el medio del bounding box
      - Aplica un jitter más grande a los clientes, sin deformar los cálculos.
    """
    rng = np.random.default_rng(seed)

    x = nodes_df["drop_lon"].values.astype(float)
    y = nodes_df["drop_lat"].values.astype(float)

    # Depósito = nodo 0
    depot_x = x[0]
    depot_y = y[0]

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    dx = cx - depot_x
    dy = cy - depot_y

    x_shift = x + dx
    y_shift = y + dy

    # Jitter más grande para separar puntos visualmente
    x_jit = x_shift + rng.normal(scale=jitter_scale, size=len(x))
    y_jit = y_shift + rng.normal(scale=jitter_scale, size=len(y))

    # Asegurar depósito exacto en el centro
    x_jit[0] = cx
    y_jit[0] = cy

    return x_jit, y_jit


def plot_routes_three_solutions(
    nodes_df: pd.DataFrame,
    routes_real: List[List[int]],
    routes_opt: List[List[int]],
    routes_hybrid: List[List[int]],
    out_path_png: Path,
    jitter_scale: float = 0.004,
):
    """
    Dibuja las 3 soluciones (real, óptima, híbrida) en subplots separados,
    centrando el depósito SOLO para visualización.
    """
    x_vis, y_vis = compute_centered_jitter_coords(
        nodes_df, jitter_scale=jitter_scale, seed=0
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)

    configs = [
        ("Ruta real (baseline)", routes_real),
        ("Óptima geométrica", routes_opt),
        ("Híbrida (ML + 2-opt + ALNS)", routes_hybrid),
    ]

    for ax, (title, routes) in zip(axes, configs):
        # Clientes
        ax.scatter(
            x_vis[1:], y_vis[1:],
            s=25,
            alpha=0.9,
            label="Clientes",
        )
        # Depósito
        ax.scatter(
            [x_vis[0]],
            [y_vis[0]],
            s=90,
            marker="s",
            edgecolors="black",
            linewidths=1.0,
            label="Depósito",
        )
        # Rutas
        for r in routes:
            xs = [x_vis[i] for i in r]
            ys = [y_vis[i] for i in r]
            ax.plot(xs, ys, linewidth=1.3, alpha=0.9)

        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        fontsize=10,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.tight_layout()
    fig.savefig(out_path_png, dpi=220)
    plt.close(fig)
    print(f"[EXP] Figura con las 3 soluciones guardada en: {out_path_png}")


# ------------------------------
# Baseline real
# ------------------------------


def compute_baseline_from_nodes(
    nodes_df: pd.DataFrame,
    M_time: np.ndarray,
    amazon_df: pd.DataFrame,
):
    """
    Baseline "real":
      - Cada pedido es una entrega individual (un vehículo por cliente).
      - Tiempo real = Delivery_Time del dataset.
      - Distancia = store->cliente->store.
      - Tiempo_M = M_time[0,i] + M_time[i,0] para cada cliente.
    """
    customers = nodes_df[nodes_df["is_depot"] == 0].copy()
    order_ids = customers["order_id"].astype(str).tolist()
    store_lat = float(nodes_df.loc[0, "store_lat"])
    store_lon = float(nodes_df.loc[0, "store_lon"])

    # Filtrar dataset original a esos pedidos
    df_orders = amazon_df.copy()
    df_orders["Order_ID"] = df_orders["Order_ID"].astype(str)
    df_orders = df_orders[df_orders["Order_ID"].isin(order_ids)]

    num_customers = len(customers)
    num_vehicles_real = num_customers

    # Tiempo real (dataset)
    if "Delivery_Time" in df_orders.columns:
        total_time_real_dataset = float(df_orders["Delivery_Time"].sum())
    else:
        total_time_real_dataset = float("nan")

    # Distancia real: store->cliente->store
    total_distance_real_km = 0.0
    for _, row in customers.iterrows():
        lat_c = float(row["drop_lat"])
        lon_c = float(row["drop_lon"])
        d1 = haversine_km(store_lat, store_lon, lat_c, lon_c)
        d2 = haversine_km(lat_c, lon_c, store_lat, store_lon)
        total_distance_real_km += (d1 + d2)

    # Tiempo en la matriz M_time: ida y vuelta
    total_time_real_M = 0.0
    for idx in customers["node_index"].values:
        total_time_real_M += M_time[0, idx] + M_time[idx, 0]

    # Ruta "real": muchas rutas de 2 nodos
    routes_real = [[0, int(idx), 0] for idx in customers["node_index"].values]

    avg_distance_per_customer = (
        total_distance_real_km / num_customers if num_customers > 0 else float("nan")
    )
    avg_time_dataset_per_customer = (
        total_time_real_dataset / num_customers if num_customers > 0 else float("nan")
    )

    print(
        f"[EXP] Baseline real: {num_customers} pedidos, "
        f"num_vehicles_real={num_vehicles_real}, "
        f"total_distance_real_km={total_distance_real_km:.3f}, "
        f"total_time_real_dataset={total_time_real_dataset:.2f}, "
        f"total_time_real_M={total_time_real_M:.2f}"
    )

    return {
        "routes_real": routes_real,
        "num_vehicles_real": num_vehicles_real,
        "total_distance_real_km": total_distance_real_km,
        "total_time_real_dataset": total_time_real_dataset,
        "total_time_real_M": total_time_real_M,
        "avg_distance_per_customer": avg_distance_per_customer,
        "avg_time_dataset_per_customer": avg_time_dataset_per_customer,
    }


# ------------------------------
# Experimento completo
# ------------------------------


def run_experiment(
    amazon_csv: Path,
    nodes_csv: Path,
    matrix_csv: Path,
    out_dir: Path,
    time_limit_opt: float,
    time_limit_hybrid: float,
    max_stops: int,
    iters: int,
    seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Leyendo amazon_csv desde: {amazon_csv}")
    amazon_df = pd.read_csv(amazon_csv)

    print(f"[EXP] Leyendo nodos y matriz desde: {nodes_csv}, {matrix_csv}")
    nodes_df = load_nodes(nodes_csv)
    M_time, labels = load_time_matrix_np(matrix_csv)

    # Asegurar coherencia de índices
    if list(nodes_df["node_index"]) != list(labels):
        raise ValueError(
            "Los node_index de nodes_csv no coinciden con las filas/columnas de la matriz."
        )

    # Matriz geométrica para el óptimo geométrico
    M_geom = build_geom_matrix(nodes_df)

    # ---------- Baseline real ----------
    baseline = compute_baseline_from_nodes(nodes_df, M_time, amazon_df)
    routes_real = baseline["routes_real"]

    # ---------- Óptimo geométrico ----------
    rng = np.random.default_rng(seed)
    print(
        f"[EXP] Buscando ruta óptima geométrica (time_limit_opt={time_limit_opt:.1f}s)..."
    )
    routes_opt, (nv_opt, dist_opt_km, time_opt_geom), runtime_opt = alns_vrp(
        M_geom,
        nodes_df,
        max_stops=max_stops,
        time_limit=time_limit_opt,
        iters=iters,
        rng=rng,
    )
    # Evaluar tiempo bajo matriz M_time (realista)
    _, _, time_opt_M = compute_solution_metrics(routes_opt, M_time, nodes_df)

    print(
        f"[EXP] Óptimo geométrico: num_vehicles_opt={nv_opt}, "
        f"dist={dist_opt_km:.3f} km, "
        f"time_geom={time_opt_geom:.2f}, "
        f"time_M={time_opt_M:.2f}, "
        f"runtime={runtime_opt:.2f}s"
    )

    # ---------- Híbrido (ML) con memoria ----------
    mem_path = out_dir / "hybrid_best.json"
    best_memory = None
    if mem_path.exists():
        with open(mem_path, "r", encoding="utf-8") as f:
            best_memory = json.load(f)
        print(
            f"[EXP] Usando ruta híbrida guardada como punto de partida "
            f"(time_M={best_memory.get('best_time_M', float('nan')):.2f})"
        )

    if best_memory is not None and "best_routes" in best_memory:
        init_routes = best_memory["best_routes"]
    else:
        init_routes = None

    print(
        f"[EXP] Buscando ruta híbrida (time_limit_hybrid={time_limit_hybrid:.1f}s) "
        f"con jerarquía (vehículos, distancia, tiempo)..."
    )
    rng_h = np.random.default_rng(seed + 123)
    routes_hybrid, (nv_h, dist_h_km, time_h_M), runtime_hybrid = alns_vrp(
        M_time,
        nodes_df,
        max_stops=max_stops,
        time_limit=time_limit_hybrid,
        iters=iters,
        rng=rng_h,
        init_routes=init_routes,
    )

    if best_memory is None or time_h_M + 1e-9 < best_memory.get(
        "best_time_M", float("inf")
    ):
        best_payload = {
            "best_time_M": time_h_M,
            "best_routes": routes_hybrid,
        }
        with open(mem_path, "w", encoding="utf-8") as f:
            json.dump(best_payload, f, indent=2)
        print(
            f"[EXP] Nueva ruta híbrida mejora la memoria. time_M={time_h_M:.2f} guardado."
        )
    else:
        print(
            "[EXP] Ruta híbrida no mejora la memoria existente "
            f"(best_time_M={best_memory.get('best_time_M', float('inf')):.2f})."
        )

    print(
        f"[EXP] Híbrido: num_vehicles_hybrid={nv_h}, "
        f"dist={dist_h_km:.3f} km, "
        f"time_M={time_h_M:.2f}, runtime={runtime_hybrid:.2f}s"
    )

    # ---------- Métricas agregadas y promedios ----------
    num_customers = len(nodes_df) - 1

    # Baseline
    avg_dist_real = baseline["avg_distance_per_customer"]
    avg_time_real = baseline["avg_time_dataset_per_customer"]

    # Óptimo
    avg_dist_opt = dist_opt_km / num_customers if num_customers > 0 else float("nan")
    avg_time_opt_M = time_opt_M / num_customers if num_customers > 0 else float("nan")

    # Híbrido
    avg_dist_h = dist_h_km / num_customers if num_customers > 0 else float("nan")
    avg_time_h_M = time_h_M / num_customers if num_customers > 0 else float("nan")

    # ---------- Guardar resumen en XLSX ----------
    summary = pd.DataFrame(
        [
            {
                "solution": "real",
                "num_customers": num_customers,
                "num_vehicles": baseline["num_vehicles_real"],
                "total_distance_km": baseline["total_distance_real_km"],
                "total_time_dataset": baseline["total_time_real_dataset"],
                "total_time_M": baseline["total_time_real_M"],
                "avg_distance_per_customer_km": avg_dist_real,
                "avg_time_per_customer_dataset": avg_time_real,
                "avg_time_per_customer_M": baseline["total_time_real_M"]
                / num_customers
                if num_customers > 0
                else float("nan"),
                "runtime_seconds": 0.0,
            },
            {
                "solution": "optimal_geom",
                "num_customers": num_customers,
                "num_vehicles": nv_opt,
                "total_distance_km": dist_opt_km,
                "total_time_dataset": float("nan"),
                "total_time_M": time_opt_M,
                "avg_distance_per_customer_km": avg_dist_opt,
                "avg_time_per_customer_dataset": float("nan"),
                "avg_time_per_customer_M": avg_time_opt_M,
                "runtime_seconds": runtime_opt,
            },
            {
                "solution": "hybrid_ml",
                "num_customers": num_customers,
                "num_vehicles": nv_h,
                "total_distance_km": dist_h_km,
                "total_time_dataset": float("nan"),
                "total_time_M": time_h_M,
                "avg_distance_per_customer_km": avg_dist_h,
                "avg_time_per_customer_dataset": float("nan"),
                "avg_time_per_customer_M": avg_time_h_M,
                "runtime_seconds": runtime_hybrid,
            },
        ]
    )

    out_xlsx = out_dir / "amazon_route_comparison.xlsx"
    summary.to_excel(out_xlsx, index=False)
    print(f"[EXP] Resumen guardado en: {out_xlsx}")

    # ---------- Figura con las 3 soluciones ----------
    out_png = out_dir / "amazon_routes_three_solutions.png"
    plot_routes_three_solutions(
        nodes_df,
        routes_real,
        routes_opt,
        routes_hybrid,
        out_png,
        jitter_scale=0.004,  # puedes subirlo a 0.005 si quieres aún más separación
    )

    print("[EXP] Listo ✅")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compara 3 soluciones para una instancia de Amazon: "
            "ruta real (entregas individuales), "
            "óptimo geométrico (VRP), "
            "e híbrido (ML + ALNS)."
        )
    )
    parser.add_argument(
        "--amazon-csv",
        type=str,
        required=True,
        help="Ruta al CSV original de Amazon (amazon_delivery.csv).",
    )
    parser.add_argument(
        "--nodes-csv",
        type=str,
        required=True,
        help="CSV con nodos generado por amazon_time_oracle.py (amazon_nodes_demo.csv).",
    )
    parser.add_argument(
        "--matrix-csv",
        type=str,
        required=True,
        help="CSV con matriz de tiempos generado por amazon_time_oracle.py (amazon_time_matrix_demo.csv).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directorio de salida para el Excel y la figura.",
    )
    parser.add_argument(
        "--time-limit-opt",
        type=float,
        default=15.0,
        help="Límite de tiempo (segundos) para el ALNS geométrico.",
    )
    parser.add_argument(
        "--time-limit-hybrid",
        type=float,
        default=15.0,
        help="Límite de tiempo (segundos) para el ALNS híbrido.",
    )
    parser.add_argument(
        "--max-stops",
        type=int,
        default=30,
        help="Máximo de clientes por vehículo.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=5000,
        help="Número máximo de iteraciones de ALNS (además del límite de tiempo).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla aleatoria.",
    )

    args = parser.parse_args()

    run_experiment(
        amazon_csv=Path(args.amazon_csv),
        nodes_csv=Path(args.nodes_csv),
        matrix_csv=Path(args.matrix_csv),
        out_dir=Path(args.out_dir),
        time_limit_opt=args.time_limit_opt,
        time_limit_hybrid=args.time_limit_hybrid,
        max_stops=args.max_stops,
        iters=args.iters,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

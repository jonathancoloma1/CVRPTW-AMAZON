#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
amazon_experiment_compare.py

Compara 4 soluciones para una instancia Amazon (una tienda + subconjunto de clientes):
1) Real (entregas individuales, un pedido por vehículo).
2) Heurística clásica (Clarke & Wright con límite de clientes por ruta).
3) Metaheurística (Clarke & Wright + 2-opt + shaking).
4) Híbrido (solver ALNS + 2-opt + RL/TL usando matriz de tiempos M).

Entrada:
- amazon_delivery.csv (dataset original, sólo para referencia).
- amazon_nodes_demo.csv (nodos de una tienda, generado por amazon_time_oracle.py).
- amazon_time_matrix_demo.csv (matriz de tiempos, también del oracle).

Salida:
- amazon_route_comparison.xlsx  (incluye distancias y tiempos de cómputo)
- amazon_routes_four_solutions.png
"""

import argparse
import math
import time
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from amazon_vrp_solver_hybrid import alns_hybrid


# ============================================================
# Utilidades geográficas / distancias
# ============================================================


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """
    Distancia aproximada en km entre 2 puntos (lat, lon).
    """
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1))
        * np.cos(np.radians(lat2))
        * np.sin(dlon / 2) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def ensure_lat_lon_columns(nodes_df: pd.DataFrame) -> pd.DataFrame:
    """
    Asegura que el DataFrame tenga columnas 'lat' y 'lon' coherentes con node_index:

    - Para el depósito (is_depot==1): usa store_lat/store_lon.
    - Para clientes (is_depot==0): usa drop_lat/drop_lon.

    Además ordena por node_index y resetea índice, de modo que:
        index == node_index.
    """
    if "node_index" not in nodes_df.columns or "is_depot" not in nodes_df.columns:
        raise ValueError("nodes_df debe tener columnas 'node_index' e 'is_depot'.")

    df = nodes_df.copy().sort_values("node_index").reset_index(drop=True)

    lat = np.where(
        df["is_depot"] == 1,
        df["store_lat"],
        df["drop_lat"],
    )
    lon = np.where(
        df["is_depot"] == 1,
        df["store_lon"],
        df["drop_lon"],
    )

    df["lat"] = lat
    df["lon"] = lon
    return df


# ============================================================
# Construcción de nodos y soluciones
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
    """
    rows = []

    rows.append({
        "node_index": 0,
        "is_depot": 1,
        "order_id": "DEPOT",
        "store_lat": store_lat,
        "store_lon": store_lon,
        "drop_lat": store_lat,
        "drop_lon": store_lon,
        "area": "Metropolitian",
        "vehicle": "motorcycle",
        "weather": "Sunny",
        "traffic": "Low",
        "category": "Grocery",
        "delivery_time_dataset": np.nan,
    })

    for i, row in df_sample.reset_index(drop=True).iterrows():
        rows.append({
            "node_index": i + 1,
            "is_depot": 0,
            "order_id": row["Order_ID"],
            "store_lat": store_lat,
            "store_lon": store_lon,
            "drop_lat": row["Drop_Latitude"],
            "drop_lon": row["Drop_Longitude"],
            "area": row["Area"],
            "vehicle": row["Vehicle_type"],
            "weather": row["Weatherconditions"],
            "traffic": row["Road_traffic_density"],
            "category": row["Type_of_order"],
            "delivery_time_dataset": row["Time_taken(min)"],
        })

    df_nodes = pd.DataFrame(rows)
    df_nodes = df_nodes.sort_values("node_index").reset_index(drop=True)
    return df_nodes


def build_real_routes_amazon(nodes_df: pd.DataFrame) -> List[List[int]]:
    """
    Construye rutas "reales": una ruta por cliente, cada ruta sale y vuelve al depósito.

    Ejemplo:
        Para N=3 clientes -> rutas:
            [0,1,0]
            [0,2,0]
            [0,3,0]
    """
    customers = nodes_df[nodes_df["is_depot"] == 0]["node_index"].tolist()
    routes = []
    for c in customers:
        routes.append([0, c, 0])
    return routes


def route_distance_km(route: List[int], nodes_df: pd.DataFrame) -> float:
    """
    Distancia geográfica total de una ruta (ida+vuelta) en km.
    """
    total = 0.0
    for i in range(len(route) - 1):
        n1 = route[i]
        n2 = route[i + 1]
        lat1 = nodes_df.loc[n1, "lat"]
        lon1 = nodes_df.loc[n1, "lon"]
        lat2 = nodes_df.loc[n2, "lat"]
        lon2 = nodes_df.loc[n2, "lon"]
        total += haversine_km(lat1, lon1, lat2, lon2)
    return total


def solution_total_distance_km(routes: List[List[int]], nodes_df: pd.DataFrame) -> float:
    return sum(route_distance_km(r, nodes_df) for r in routes)


# ============================================================
# Clarke & Wright Savings (heurística)
# ============================================================


def clarke_wright_savings(nodes_df: pd.DataFrame, max_stops: int = 20) -> List[List[int]]:
    """
    Versión sencilla de Clarke & Wright para generar rutas (VRP sin capacidad explícita),
    sólo max_stops por ruta, sin ventanas de tiempo.
    """
    depot_index = 0
    customers = [i for i in nodes_df["node_index"] if i != depot_index]

    routes = [[depot_index, c, depot_index] for c in customers]

    lat = nodes_df["lat"].values
    lon = nodes_df["lon"].values

    n = len(lat)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist[i, j] = haversine_km(lat[i], lon[i], lat[j], lon[j])

    savings = []
    for i in customers:
        for j in customers:
            if i < j:
                s_ij = dist[depot_index, i] + dist[depot_index, j] - dist[i, j]
                savings.append((s_ij, i, j))
    savings.sort(reverse=True, key=lambda x: x[0])

    route_of = {}
    for idx, c in enumerate(customers):
        route_of[c] = idx

    for s_ij, i, j in savings:
        ri = route_of[i]
        rj = route_of[j]
        if ri == rj:
            continue

        route_i = routes[ri]
        route_j = routes[rj]

        if route_i[-2] == i and route_j[1] == j:
            merged_route = route_i[:-1] + route_j[1:]
        elif route_i[1] == i and route_j[-2] == j:
            merged_route = route_j[:-1] + route_i[1:]
        else:
            continue

        num_customers_merged = len(merged_route) - 2
        if num_customers_merged > max_stops:
            continue

        new_routes = []
        new_route_of = {}
        new_idx = 0
        for k, r in enumerate(routes):
            if k not in (ri, rj):
                new_routes.append(r)
                for c in r[1:-1]:
                    new_route_of[c] = new_idx
                new_idx += 1

        new_routes.append(merged_route)
        for c in merged_route[1:-1]:
            new_route_of[c] = new_idx
        routes = new_routes
        route_of = new_route_of

    return routes


# ============================================================
# Metaheurística: 2-opt + shaking sobre rutas de CW
# ============================================================


def two_opt(route: List[int], nodes_df: pd.DataFrame) -> List[int]:
    best_route = route[:]
    best_dist = route_distance_km(best_route, nodes_df)
    improved = True

    while improved:
        improved = False
        for i in range(1, len(best_route) - 2):
            for j in range(i + 1, len(best_route) - 1):
                new_route = best_route[:]
                new_route[i:j] = reversed(best_route[i:j])
                new_dist = route_distance_km(new_route, nodes_df)
                if new_dist < best_dist - 1e-6:
                    best_route = new_route
                    best_dist = new_dist
                    improved = True
    return best_route


def two_opt_all(routes: List[List[int]], nodes_df: pd.DataFrame) -> List[List[int]]:
    return [two_opt(r, nodes_df) for r in routes]


def shake_routes(routes: List[List[int]], strength: int = 1, seed: int = 0) -> List[List[int]]:
    """
    Shaking: intercambio aleatorio de clientes entre rutas.
    """
    rng = np.random.default_rng(seed)
    new_routes = [r[:] for r in routes]

    customers_positions = []
    for ridx, r in enumerate(new_routes):
        for pos in range(1, len(r) - 1):
            customers_positions.append((ridx, pos))

    for _ in range(strength):
        if len(customers_positions) < 2:
            break
        (r1, p1), (r2, p2) = rng.choice(customers_positions, size=2, replace=False)
        c1 = new_routes[r1][p1]
        c2 = new_routes[r2][p2]
        new_routes[r1][p1] = c2
        new_routes[r2][p2] = c1

    return new_routes


def metaheuristic_cw_2opt_shaking(
    nodes_df: pd.DataFrame,
    max_stops: int = 20,
    iterations: int = 100,
    shake_strength: int = 1,
    seed: int = 0,
) -> List[List[int]]:
    """
    Metaheurística simple:
      1) solución inicial = Clarke & Wright.
      2) mejoramos cada ruta con 2-opt.
      3) repetimos shaking + 2-opt, aceptando si mejora.
    """
    rng = np.random.default_rng(seed)

    routes = clarke_wright_savings(nodes_df, max_stops=max_stops)
    routes = two_opt_all(routes, nodes_df)
    best_routes = [r[:] for r in routes]
    best_dist = solution_total_distance_km(best_routes, nodes_df)

    for _ in range(iterations):
        shaken = shake_routes(best_routes, strength=shake_strength, seed=int(rng.integers(0, 1e9)))
        shaken = two_opt_all(shaken, nodes_df)
        dist_shaken = solution_total_distance_km(shaken, nodes_df)
        if dist_shaken < best_dist - 1e-6:
            best_routes = shaken
            best_dist = dist_shaken

    return best_routes


# ============================================================
# Híbrido: uso matriz de tiempos (ALNS + 2-opt + RL/TL)
# ============================================================


def load_time_matrix(matrix_csv: Path) -> np.ndarray:
    df = pd.read_csv(matrix_csv, index_col=0)
    return df.values.astype(float)


def hybrid_search(
    nodes_df: pd.DataFrame,
    time_matrix: np.ndarray,
    base_routes: List[List[int]],
    time_limit_s: float = 30.0,
    seed: int = 0,
) -> List[List[int]]:
    """Búsqueda híbrida usando el solver ALNS + 2-opt + RL/TL de
    ``amazon_vrp_solver_hybrid.py``.

    En esta versión del experimento, el rol de *ML* está en la construcción
    de la matriz de tiempos ``time_matrix`` (por ejemplo, usando el modelo
    Random Forest entrenado en ``amazon_train_models.py`` para estimar
    tiempos tienda–cliente). Sobre esa matriz aplicamos el solver híbrido
    que combina:

    - Solución inicial tipo nearest–neighbor.
    - Mejora local 2-opt en todas las rutas.
    - ALNS con operadores de destrucción/reparación.
    - Política RL estilo bandit con *transfer learning* (Q-values persistentes).

    El número de vehículos se toma de la solución metaheurística base
    (CW + 2-opt + shaking).
    """
    num_vehicles = len(base_routes)

    iterations = max(200, int(time_limit_s * 100))

    M_torch = torch.tensor(time_matrix, dtype=torch.float32)

    tl_path = Path("alns_operator_q_experiment.json")

    routes_hybrid, _ = alns_hybrid(
        M=M_torch,
        num_vehicles=num_vehicles,
        iterations=iterations,
        max_destroy=5,
        seed=seed,
        tl_path=tl_path,
    )
    return routes_hybrid


# ============================================================
# Jitter horizontal por nodo + plot
# ============================================================


def jitter_nodes_horizontal(
    nodes_df: pd.DataFrame,
    jitter_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Aplica jitter SOLO en la coordenada horizontal (longitud / X) a los clientes.
    El depósito NO se mueve.

    - jitter_radius está en grados (p.ej. 0.01).
    - El valor de jitter de cada nodo es determinístico, usando node_index.
    - Esto garantiza que un mismo nodo se vea SIEMPRE en el mismo lugar
      en todos los subplots.
    """
    lat = nodes_df["lat"].values.copy()
    lon = nodes_df["lon"].values.copy()

    if jitter_radius <= 0:
        return lat, lon

    depot_mask = nodes_df["is_depot"].values == 1
    client_mask = ~depot_mask

    orig_lon_clients = lon[client_mask]
    node_indices_clients = nodes_df.loc[client_mask, "node_index"].values

    jitter_lon = orig_lon_clients.copy()
    for i, node_idx in enumerate(node_indices_clients):
        rng = np.random.default_rng(node_idx)
        offset = rng.uniform(-jitter_radius, jitter_radius)
        jitter_lon[i] = orig_lon_clients[i] + offset

    lon[client_mask] = jitter_lon
    return lat, lon


def plot_routes_amazon(
    nodes_df: pd.DataFrame,
    routes: List[List[int]],
    ax: plt.Axes,
    title: str = "",
    jitter_radius: float = 0.0,
):
    """
    Dibuja las rutas aplicando jitter horizontal por nodo (izquierda/derecha).
    El depósito permanece fijo.
    """
    lat, lon = jitter_nodes_horizontal(nodes_df, jitter_radius=jitter_radius)

    depot_row = nodes_df[nodes_df["is_depot"] == 1].iloc[0]
    depot_idx = depot_row["node_index"]
    depot_lat = lat[depot_idx]
    depot_lon = lon[depot_idx]

    ax.scatter(depot_lon, depot_lat, c="black", marker="s", s=30, label="DEPOT")

    colors = plt.cm.tab20(np.linspace(0, 1, len(routes)))

    for r_idx, route in enumerate(routes):
        xs, ys = [], []
        for node in route:
            xs.append(lon[node])
            ys.append(lat[node])

        ax.plot(xs, ys, "-", linewidth=1.0, color=colors[r_idx])
        ax.scatter(xs[1:-1], ys[1:-1], s=10, color=colors[r_idx])

    ax.set_title(title)
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")


def count_vehicles(routes: List[List[int]]) -> int:
    return len(routes)


# ============================================================
# Experimento principal
# ============================================================


def run_experiment(
    amazon_csv: Path,
    nodes_csv: Path,
    matrix_csv: Path,
    out_dir: Path,
    max_stops: int,
    meta_iterations: int,
    shake_strength: int,
    time_limit_hybrid: float,
    seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    _ = pd.read_csv(amazon_csv)

    nodes_df = pd.read_csv(nodes_csv)
    nodes_df = ensure_lat_lon_columns(nodes_df)
    time_matrix = load_time_matrix(matrix_csv)

    # -----------------------------
    # 1) Solución REAL
    # -----------------------------
    t0 = time.perf_counter()
    routes_real = build_real_routes_amazon(nodes_df)
    time_real_s = time.perf_counter() - t0

    num_veh_real = count_vehicles(routes_real)
    dist_real_km = solution_total_distance_km(routes_real, nodes_df)

    # -----------------------------
    # 2) Clarke & Wright
    # -----------------------------
    t0 = time.perf_counter()
    routes_heur = clarke_wright_savings(nodes_df, max_stops=max_stops)
    time_heur_s = time.perf_counter() - t0

    num_veh_heur = count_vehicles(routes_heur)
    dist_heur_km = solution_total_distance_km(routes_heur, nodes_df)

    # -----------------------------
    # 3) Metaheurística
    # -----------------------------
    t0 = time.perf_counter()
    routes_meta = metaheuristic_cw_2opt_shaking(
        nodes_df=nodes_df,
        max_stops=max_stops,
        iterations=meta_iterations,
        shake_strength=shake_strength,
        seed=seed,
    )
    time_meta_s = time.perf_counter() - t0

    num_veh_meta = count_vehicles(routes_meta)
    dist_meta_km = solution_total_distance_km(routes_meta, nodes_df)

    # -----------------------------
    # 4) Híbrido (ALNS + 2-opt + RL/TL)
    # -----------------------------
    t0 = time.perf_counter()
    routes_hybrid = hybrid_search(
        nodes_df=nodes_df,
        time_matrix=time_matrix,
        base_routes=routes_meta,
        time_limit_s=time_limit_hybrid,
        seed=seed,
    )
    time_hybrid_s = time.perf_counter() - t0

    num_veh_hybrid = count_vehicles(routes_hybrid)
    dist_hybrid_km = solution_total_distance_km(routes_hybrid, nodes_df)

    # -----------------------------
    # Resumen a Excel (incluye tiempos)
    # -----------------------------
    summary = {
        "num_customers": int((nodes_df["is_depot"] == 0).sum()),
        "num_vehicles_real": num_veh_real,
        "total_distance_real_km": dist_real_km,
        "time_real_s": time_real_s,
        "num_vehicles_heur": num_veh_heur,
        "total_distance_heur_km": dist_heur_km,
        "time_heur_s": time_heur_s,
        "num_vehicles_meta": num_veh_meta,
        "total_distance_meta_km": dist_meta_km,
        "time_meta_s": time_meta_s,
        "num_vehicles_hybrid": num_veh_hybrid,
        "total_distance_hybrid_km": dist_hybrid_km,
        "time_hybrid_s": time_hybrid_s,
    }
    df_summary = pd.DataFrame([summary])
    xlsx_path = out_dir / "amazon_route_comparison.xlsx"
    df_summary.to_excel(xlsx_path, index=False)
    print(f"[INFO] Resumen guardado en {xlsx_path}")

    # -----------------------------
    # Plot (4 subplots) con jitter horizontal por nodo
    # -----------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    jitter_radius_base = 0.015
    jitter_radius_hybrid = 0.03  # un poco mayor, pero siempre horizontal por nodo

    plot_routes_amazon(
        nodes_df,
        routes_real,
        axes[0],
        title=f"Real (veh={num_veh_real}, dist={dist_real_km:.1f} km)",
        jitter_radius=jitter_radius_base,
    )
    plot_routes_amazon(
        nodes_df,
        routes_heur,
        axes[1],
        title=f"CW (veh={num_veh_heur}, dist={dist_heur_km:.1f} km)",
        jitter_radius=jitter_radius_base,
    )
    plot_routes_amazon(
        nodes_df,
        routes_meta,
        axes[2],
        title=f"Metaheurística (veh={num_veh_meta}, dist={dist_meta_km:.1f} km)",
        jitter_radius=jitter_radius_base,
    )
    plot_routes_amazon(
        nodes_df,
        routes_hybrid,
        axes[3],
        title=f"Híbrido (veh={num_veh_hybrid}, dist={dist_hybrid_km:.1f} km)",
        jitter_radius=jitter_radius_hybrid,
    )

    for ax in axes:
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    fig_path = out_dir / "amazon_routes_four_solutions.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Figura guardada en {fig_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Comparación de 4 soluciones (Real, CW, Metaheurística, Híbrido) para Amazon."
    )
    parser.add_argument(
        "--amazon-csv",
        type=Path,
        default=Path("data/amazon/amazon_delivery.csv"),
        help="Ruta al CSV original de Amazon (amazon_delivery.csv)",
    )
    parser.add_argument(
        "--nodes-csv",
        type=Path,
        default=Path("data/amazon/amazon_nodes_demo.csv"),
        help="Ruta al CSV de nodos (amazon_nodes_demo.csv)",
    )
    parser.add_argument(
        "--matrix-csv",
        type=Path,
        default=Path("data/amazon/amazon_time_matrix_demo.csv"),
        help="Ruta al CSV de matriz de tiempos (amazon_time_matrix_demo.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/amazon/experiment"),
        help="Directorio de salida.",
    )
    parser.add_argument(
        "--max-stops",
        type=int,
        default=20,
        help="Máximo de clientes por ruta en CW.",
    )
    parser.add_argument(
        "--meta-iterations",
        type=int,
        default=200,
        help="Iteraciones de la metaheurística CW+2opt+shaking.",
    )
    parser.add_argument(
        "--shake-strength",
        type=int,
        default=1,
        help="Fuerza del shaking (intercambios aleatorios por iteración).",
    )
    parser.add_argument(
        "--time-limit-hybrid",
        type=float,
        default=30.0,
        help="Parámetro que controla aproximadamente el esfuerzo del híbrido (s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla aleatoria.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_experiment(
        amazon_csv=args.amazon_csv,
        nodes_csv=args.nodes_csv,
        matrix_csv=args.matrix_csv,
        out_dir=args.out_dir,
        max_stops=args.max_stops,
        meta_iterations=args.meta_iterations,
        shake_strength=args.shake_strength,
        time_limit_hybrid=args.time_limit_hybrid,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

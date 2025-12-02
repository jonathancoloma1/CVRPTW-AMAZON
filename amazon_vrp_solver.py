#!/usr/bin/env python3
import argparse
import csv
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ==========================
# Parámetros clave del modelo
# ==========================

MAX_CUSTOMERS_PER_ROUTE = 30      # Máx. 30 clientes por vehículo (no cuenta el depósito)
ROUTE_PENALTY = 5000.0           # penalización por cada ruta usada
LEN_VIOL_PENALTY = 10000.0       # penalización por cada cliente sobre el límite
BIG_NUMBER = 1e12


# ==========================
# Estructuras de datos
# ==========================

@dataclass
class Node:
    idx: int
    x: float
    y: float
    label: str


# ==========================
# Lectura de datos Amazon
# ==========================

def load_time_matrix(matrix_csv: str) -> Tuple[np.ndarray, List[str]]:
    """
    Lee la matriz de tiempos Amazon (por ejemplo, la que generaste con amazon_time_oracle.py).

    Espera un CSV con:
      - primera columna = etiqueta (ej: DEPOT, C1, C2, ...)
      - columnas = mismas etiquetas en el mismo orden
    """
    df = pd.read_csv(matrix_csv, index_col=0)
    labels = list(df.index)
    M = df.to_numpy(dtype=float)
    return M, labels


def load_nodes(nodes_csv: str, labels: Optional[List[str]] = None) -> List[Node]:
    """
    Lee el CSV de nodos (amazon_nodes_demo.csv o versión storeX).

    Formatos soportados:
      - Con columna 'node_index', 'x', 'y', 'label' (versión antigua)
      - Con columnas: node_id, type, store_lat, store_lon, drop_lat, drop_lon, Order_ID
        (versión generada por amazon_time_oracle.py)

    Si se pasan 'labels', el orden de los nodos se reordena para coincidir con la
    matriz de tiempos (labels = DEPOT, C1, C2, ...).
    """
    df = pd.read_csv(nodes_csv)

    # Caso 1: versión antigua con 'node_index'
    if "node_index" in df.columns:
        df = df.sort_values("node_index")
        nodes: List[Node] = []
        for _, row in df.iterrows():
            idx = int(row["node_index"])
            x = float(row["x"])
            y = float(row["y"])
            label = str(row.get("label", idx))
            nodes.append(Node(idx=idx, x=x, y=y, label=label))
        return nodes

    # Caso 2: versión nueva con 'node_id' / coordenadas lat/lon
    if labels is not None and "node_id" in df.columns:
        # Reordenar filas para que coincidan con las etiquetas de la matriz
        df = df.set_index("node_id")
        df = df.loc[labels]
        df = df.reset_index(drop=False)

    nodes: List[Node] = []

    for i, row in df.iterrows():
        idx = i  # índice numérico consistente con la posición en la matriz

        # Determinar coordenadas para graficar (solo visualización)
        x = None
        y = None

        # Preferimos drop_lon/drop_lat si existen y no son NaN (clientes)
        if "drop_lon" in df.columns and "drop_lat" in df.columns:
            drop_lon = row.get("drop_lon", np.nan)
            drop_lat = row.get("drop_lat", np.nan)
            store_lon = row.get("store_lon", np.nan)
            store_lat = row.get("store_lat", np.nan)

            if pd.notna(drop_lon) and pd.notna(drop_lat):
                x = float(drop_lon)
                y = float(drop_lat)
            elif pd.notna(store_lon) and pd.notna(store_lat):
                x = float(store_lon)
                y = float(store_lat)

        # Si no se ha podido determinar x,y, probar con columnas genéricas 'x','y'
        if x is None or y is None:
            if "x" in df.columns and "y" in df.columns:
                x = float(row["x"])
                y = float(row["y"])
            else:
                # fallback: poner algo para no romper; no afecta al modelo, solo a la figura
                x = float(i)
                y = float(i)

        # Etiqueta
        if "Order_ID" in df.columns and isinstance(row.get("Order_ID"), str):
            label = str(row["Order_ID"])
        elif "node_id" in df.columns:
            label = str(row["node_id"])
        else:
            label = str(idx)

        nodes.append(Node(idx=idx, x=x, y=y, label=label))

    return nodes


# ==========================
# Evaluación de soluciones
# ==========================

def evaluate_routes(
    routes: List[List[int]],
    M_time: np.ndarray,
    max_customers_per_route: int = MAX_CUSTOMERS_PER_ROUTE,
) -> Tuple[int, float, float]:
    """
    Evalúa un conjunto de rutas sobre la matriz de tiempo M_time.

    Devuelve:
      - num_routes: número de rutas no triviales
      - total_time: tiempo total (suma de tiempos de la matriz)
      - len_violation: exceso de clientes sobre el límite de 30 por ruta
    """
    total_time = 0.0
    len_violation = 0.0
    num_routes = 0

    for r in routes:
        if len(r) <= 2:   # ruta [0,0] o vacía
            continue
        num_routes += 1

        # tiempo de la ruta
        for i in range(len(r) - 1):
            a = r[i]
            b = r[i + 1]
            total_time += M_time[a, b]

        # violación de longitud
        num_customers = len(r) - 2  # sin contar el depot de inicio y fin
        if num_customers > max_customers_per_route:
            len_violation += (num_customers - max_customers_per_route)

    return num_routes, total_time, len_violation


def compute_cost(
    routes: List[List[int]],
    M_time: np.ndarray,
    max_customers_per_route: int = MAX_CUSTOMERS_PER_ROUTE,
) -> Tuple[float, int, float, float]:
    """
    Costo jerárquico:
      1) Minimizar # de rutas (vehículos)
      2) Minimizar tiempo total (M_time)
      3) Penalizar fuertemente si alguna ruta tiene más de 30 clientes
    """
    nr, total_time, len_violation = evaluate_routes(
        routes, M_time, max_customers_per_route
    )

    cost = (
        ROUTE_PENALTY * nr
        + total_time
        + LEN_VIOL_PENALTY * len_violation
    )
    return cost, nr, total_time, len_violation


# ==========================
# Construcción inicial
# ==========================

def build_initial_solution(
    n_customers: int,
    max_customers_per_route: int = MAX_CUSTOMERS_PER_ROUTE,
) -> List[List[int]]:
    """
    Construye una solución inicial sencilla:

      - Recorre los clientes 1..n en orden
      - Los reparte en rutas de a lo más 'max_customers_per_route' clientes
      - Cada ruta tiene forma [0, ..., 0]

    n_customers = cantidad de nodos clientes (sin contar el depósito).
    """
    customers = list(range(1, n_customers + 1))
    routes: List[List[int]] = []

    for i in range(0, len(customers), max_customers_per_route):
        chunk = customers[i : i + max_customers_per_route]
        routes.append([0] + chunk + [0])

    return routes


# ==========================
# Operadores (2-opt y ALNS)
# ==========================

def route_time(route: List[int], M_time: np.ndarray) -> float:
    t = 0.0
    for i in range(len(route) - 1):
        a = route[i]
        b = route[i + 1]
        t += M_time[a, b]
    return t


def two_opt_route(route: List[int], M_time: np.ndarray) -> List[int]:
    """
    Aplica 2-opt a una sola ruta (no toca el 0 de inicio y fin).
    Optimiza respecto al tiempo M_time.
    """
    if len(route) <= 3:
        return route[:]

    best = route[:]
    best_cost = route_time(best, M_time)
    improved = True

    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                if j - i == 1:
                    continue
                new_route = best[:i] + best[i:j][::-1] + best[j:]
                new_cost = route_time(new_route, M_time)
                if new_cost + 1e-9 < best_cost:
                    best = new_route
                    best_cost = new_cost
                    improved = True
    return best


def random_removal(
    routes: List[List[int]],
    k: int,
    rng: random.Random,
) -> Tuple[List[List[int]], List[int]]:
    """Elimina k clientes aleatorios (no depósitos) de todas las rutas."""
    all_customers = [node for r in routes for node in r[1:-1]]
    if not all_customers:
        return routes, []

    k = min(k, len(all_customers))
    to_remove = set(rng.sample(all_customers, k))
    removed = []
    new_routes = []

    for r in routes:
        base = [0]
        for node in r[1:-1]:
            if node in to_remove:
                removed.append(node)
            else:
                base.append(node)
        base.append(0)
        new_routes.append(base)

    return new_routes, removed


def greedy_repair(
    routes: List[List[int]],
    removed: List[int],
    M_time: np.ndarray,
    rng: random.Random,
    max_customers_per_route: int = MAX_CUSTOMERS_PER_ROUTE,
) -> List[List[int]]:
    """
    Reinserta los clientes removidos en la mejor posición posible,
    respetando el máximo de clientes por ruta (30).
    Si no cabe en ninguna ruta, se crea una ruta nueva [0, n, 0].
    """
    routes = [r for r in routes if len(r) > 2]

    for node in removed:
        best_ridx = None
        best_pos = None
        best_delta = None

        for ridx, r in enumerate(routes):
            # cuántos clientes tiene esta ruta
            num_c = len(r) - 2
            if num_c >= max_customers_per_route:
                continue  # ya está llena (30)

            for pos in range(1, len(r)):  # insertar antes de r[pos]
                prev = r[pos - 1]
                nxt = r[pos]
                base = M_time[prev, nxt]
                new = M_time[prev, node] + M_time[node, nxt]
                delta = new - base

                if (best_delta is None) or (delta < best_delta):
                    best_delta = delta
                    best_ridx = ridx
                    best_pos = pos

        if best_ridx is None:
            # No cabe en ninguna ruta -> ruta nueva
            routes.append([0, node, 0])
        else:
            r = routes[best_ridx]
            routes[best_ridx] = r[:best_pos] + [node] + r[best_pos:]

    return routes


def alns_solve(
    M_time: np.ndarray,
    iterations: int = 4000,
    destroy_fraction: float = 0.25,
    max_destroy: int = 5,
    seed: int = 0,
) -> Tuple[List[List[int]], float, int, float, float]:
    """
    ALNS sencillo sobre la matriz de tiempos M_time.

    - Construcción inicial: rutas en bloques de hasta 30 clientes.
    - Operadores:
        * random_removal
        * greedy_repair
        * 2-opt por ruta
    - Aceptación por Simulated Annealing.
    - Respeta MAX_CUSTOMERS_PER_ROUTE en la reparación.
    """

    rng = random.Random(seed)
    n = M_time.shape[0] - 1  # nodos clientes = 1..n

    routes = build_initial_solution(n, MAX_CUSTOMERS_PER_ROUTE)
    best_routes = [r[:] for r in routes]
    best_cost, _, _, _ = compute_cost(best_routes, M_time, MAX_CUSTOMERS_PER_ROUTE)

    current_routes = [r[:] for r in routes]
    current_cost = best_cost

    T0 = 1.0
    alpha = 0.999
    T = T0

    for it in range(1, iterations + 1):
        k = max(1, int(destroy_fraction * n))
        k = min(k, max_destroy)

        cand_routes, removed = random_removal(current_routes, k, rng)
        cand_routes = greedy_repair(
            cand_routes,
            removed,
            M_time,
            rng,
            max_customers_per_route=MAX_CUSTOMERS_PER_ROUTE,
        )

        # 2-opt por ruta
        cand_routes = [two_opt_route(r, M_time) for r in cand_routes]

        cand_cost, _, _, _ = compute_cost(
            cand_routes, M_time, MAX_CUSTOMERS_PER_ROUTE
        )

        if cand_cost < best_cost:
            best_cost = cand_cost
            best_routes = [r[:] for r in cand_routes]

        delta = cand_cost - current_cost
        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-6)):
            current_routes = [r[:] for r in cand_routes]
            current_cost = cand_cost

        T *= alpha

        if it % 500 == 0:
            print(f"[ALNS] Iter {it}/{iterations} | T={T:.3f} | best_cost={best_cost:.2f}")

    nr, total_time, len_violation = evaluate_routes(
        best_routes, M_time, MAX_CUSTOMERS_PER_ROUTE
    )
    return best_routes, best_cost, nr, total_time, len_violation


# ==========================
# Visualización
# ==========================

def plot_routes(
    nodes: List[Node],
    routes: List[List[int]],
    out_path: str,
    title: str = "",
):
    xs = [n.x for n in nodes]
    ys = [n.y for n in nodes]

    # Jitter solo para visualización (NO afecta al modelo)
    jitter_scale = 0.002
    rng = random.Random(42)
    xs_j = [x + (rng.random() - 0.5) * jitter_scale for x in xs]
    ys_j = [y + (rng.random() - 0.5) * jitter_scale for y in ys]

    plt.figure(figsize=(8, 8))
    # clientes (1..n)
    plt.scatter(xs_j[1:], ys_j[1:], s=10, alpha=0.7, label="Clientes")
    # depósito (0)
    plt.scatter(xs_j[0], ys_j[0], s=80, marker="s", label="Depósito")

    cmap = plt.get_cmap("tab20")
    color_idx = 0
    for r in routes:
        if len(r) <= 2:
            continue
        col = cmap(color_idx % 20)
        color_idx += 1
        rx = [xs_j[i] for i in r]
        ry = [ys_j[i] for i in r]
        plt.plot(rx, ry, linewidth=1.0, color=col, alpha=0.9)

    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[VRP] Figura guardada en: {out_path}")


# ==========================
# main + CLI
# ==========================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Solver VRP ALNS+2opt para Amazon, "
            "con límite de 30 clientes por vehículo."
        )
    )
    parser.add_argument(
        "--matrix-csv",
        type=str,
        required=True,
        help="Matriz de tiempos (CSV) generada por amazon_time_oracle.py",
    )
    parser.add_argument(
        "--nodes-csv",
        type=str,
        required=True,
        help="CSV de nodos (coordenadas) generado por amazon_time_oracle.py",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out\\amazon\\vrp",
        help="Carpeta de salida para solución y figura",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=4000,
        help="Número de iteraciones ALNS",
    )
    parser.add_argument(
        "--destroy-fraction",
        type=float,
        default=0.25,
        help="Fracción aprox. de clientes a eliminar en cada iteración",
    )
    parser.add_argument(
        "--max-destroy",
        type=int,
        default=5,
        help="Máximo de clientes eliminados en una iteración",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla aleatoria",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    M_time, labels = load_time_matrix(args.matrix_csv)
    nodes = load_nodes(args.nodes_csv, labels=labels)

    print(
        f"[VRP] Nodos={M_time.shape[0]} (1 depot + {M_time.shape[0]-1} clientes), "
        f"MAX_CLIENTES_RUTA={MAX_CUSTOMERS_PER_ROUTE}"
    )

    t0 = time.time()
    routes, best_cost, nr, total_time, len_violation = alns_solve(
        M_time=M_time,
        iterations=args.iterations,
        destroy_fraction=args.destroy_fraction,
        max_destroy=args.max_destroy,
        seed=args.seed,
    )
    runtime = time.time() - t0

    print(
        f"[VRP] Mejor solución: {nr} rutas, "
        f"tiempo_total={total_time:.2f}, "
        f"len_violation={len_violation:.2f}, "
        f"cost={best_cost:.2f}, runtime={runtime:.2f}s"
    )

    base = Path(args.matrix_csv).stem
    sol_path = os.path.join(args.out_dir, f"{base}_solution_max30.txt")
    fig_path = os.path.join(args.out_dir, f"{base}_routes_max30.png")

    # Guardar solución en TXT
    with open(sol_path, "w", encoding="utf-8") as f:
        f.write(f"MATRIX_CSV: {args.matrix_csv}\n")
        f.write(f"NODES_CSV: {args.nodes_csv}\n")
        f.write(f"MAX_CUSTOMERS_PER_ROUTE: {MAX_CUSTOMERS_PER_ROUTE}\n\n")
        f.write(f"Num routes: {nr}\n")
        f.write(f"Total time (M): {total_time:.3f}\n")
        f.write(f"Length violation: {len_violation:.3f}\n")
        f.write(f"Objective cost: {best_cost:.3f}\n")
        f.write(f"Runtime (s): {runtime:.3f}\n\n")

        for k, r in enumerate(routes):
            if len(r) <= 2:
                continue
            num_c = len(r) - 2
            f.write(f"Route {k+1} (customers={num_c}): " + " ".join(map(str, r)) + "\n")

    print(f"[VRP] Solución guardada en: {sol_path}")

    # Figura
    title = f"{base} | {nr} rutas, tiempo={total_time:.1f}"
    plot_routes(nodes, routes, fig_path, title=title)


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import random

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


def load_time_matrix(matrix_csv: Path, device: torch.device) -> Tuple[torch.Tensor, List[str]]:
    df_M = pd.read_csv(matrix_csv, index_col=0)
    labels = list(df_M.index)
    M_np = df_M.values.astype(float)
    M = torch.tensor(M_np, dtype=torch.float32, device=device)
    return M, labels


def load_nodes(nodes_csv: Path) -> pd.DataFrame:
    df_nodes = pd.read_csv(nodes_csv)
    return df_nodes


def compute_route_cost(route: List[int], M: torch.Tensor) -> float:
    """Coste de una ruta (lista de índices de nodos, incluyendo 0 al inicio y al final)."""
    if len(route) < 2:
        return 0.0
    idx = torch.tensor(route, dtype=torch.long, device=M.device)
    return float(M[idx[:-1], idx[1:]].sum().item())


def compute_solution_cost(routes: List[List[int]], M: torch.Tensor) -> float:
    return sum(compute_route_cost(r, M) for r in routes)


def nearest_neighbor_init(
    num_nodes: int,
    num_vehicles: int,
    M: torch.Tensor,
    rng: random.Random
) -> List[List[int]]:
    """
    Construye una solución inicial usando Nearest Neighbor,
    repartiendo los clientes en num_vehicles rutas por chunks.
    """
    customers = list(range(1, num_nodes))  # 1..N-1 son clientes
    rng.shuffle(customers)
    routes: List[List[int]] = []

    if num_vehicles <= 0:
        num_vehicles = 1

    # Partimos la lista de clientes en "chunks" para cada vehículo
    chunk_size = max(1, int(np.ceil(len(customers) / num_vehicles)))
    for v in range(num_vehicles):
        chunk = customers[v * chunk_size:(v + 1) * chunk_size]
        if not chunk:
            continue

        # Tour NN dentro de ese chunk
        unvisited = set(chunk)
        current = 0
        route = [0]
        while unvisited:
            best_j = None
            best_cost = float("inf")
            for j in unvisited:
                c = float(M[current, j].item())
                if c < best_cost:
                    best_cost = c
                    best_j = j
            route.append(best_j)
            unvisited.remove(best_j)
            current = best_j
        route.append(0)
        routes.append(route)

    if not routes:
        routes = [[0, 0]]
    return routes


def two_opt_route(route: List[int], M: torch.Tensor, rng: random.Random) -> List[int]:
    """2-opt local search sobre una sola ruta."""
    best = route
    best_cost = compute_route_cost(best, M)
    improved = True
    n = len(route)

    while improved:
        improved = False
        for i in range(1, n - 2):
            for k in range(i + 1, n - 1):
                if k - i == 1:
                    continue
                new_route = best[:i] + best[i:k][::-1] + best[k:]
                new_cost = compute_route_cost(new_route, M)
                if new_cost + 1e-6 < best_cost:
                    best = new_route
                    best_cost = new_cost
                    improved = True
        route = best

    return best


def two_opt_all(routes: List[List[int]], M: torch.Tensor, rng: random.Random) -> List[List[int]]:
    """Aplica 2-opt a todas las rutas."""
    return [two_opt_route(r, M, rng) for r in routes]


def destroy_repair(
    routes: List[List[int]],
    M: torch.Tensor,
    max_destroy: int,
    rng: random.Random
) -> List[List[int]]:
    """
    Operador simple de ALNS:
    - Destroy: elimina aleatoriamente hasta max_destroy clientes del conjunto de rutas.
    - Repair: reinsertar cada cliente en la mejor posición de todas las rutas.
    """

    # Clientes (ignoramos depots)
    all_customers = [node for r in routes for node in r[1:-1]]
    if not all_customers:
        return routes

    num_remove = rng.randint(1, min(max_destroy, len(all_customers)))
    removed = set(rng.sample(all_customers, num_remove))

    new_routes: List[List[int]] = []
    removed_nodes: List[int] = []

    # Eliminar nodos
    for r in routes:
        new_r = [r[0]]
        for node in r[1:-1]:
            if node in removed:
                removed_nodes.append(node)
            else:
                new_r.append(node)
        new_r.append(0)
        new_routes.append(new_r)

    # Repair: insertar cada nodo en la mejor posición global
    for node in removed_nodes:
        best_inc = float("inf")
        best_route_idx = None
        best_pos = None

        for ri, r in enumerate(new_routes):
            for pos in range(1, len(r)):
                a = r[pos - 1]
                b = r[pos]
                inc = float(M[a, node].item() + M[node, b].item() - M[a, b].item())
                if inc < best_inc:
                    best_inc = inc
                    best_route_idx = ri
                    best_pos = pos

        if best_route_idx is None:
            # fallback (muy raro)
            rng_route = rng.randrange(len(new_routes))
            new_routes[rng_route].insert(-1, node)
        else:
            new_routes[best_route_idx].insert(best_pos, node)

    return new_routes


def alns_solve(
    M: torch.Tensor,
    num_vehicles: int,
    iterations: int,
    max_destroy: int,
    seed: int
) -> Tuple[List[List[int]], float]:
    rng = random.Random(seed)
    num_nodes = M.shape[0]

    # Solución inicial NN + 2-opt
    routes = nearest_neighbor_init(num_nodes, num_vehicles, M, rng)
    routes = two_opt_all(routes, M, rng)

    best_routes = [r[:] for r in routes]
    best_cost = compute_solution_cost(best_routes, M)
    current_routes = [r[:] for r in best_routes]
    current_cost = best_cost

    # "Templado simulado" simple para aceptar peores soluciones
    T0 = current_cost / 10.0 if current_cost > 0 else 1.0
    T = T0

    for it in range(1, iterations + 1):
        candidate_routes = destroy_repair(current_routes, M, max_destroy, rng)
        candidate_routes = two_opt_all(candidate_routes, M, rng)
        candidate_cost = compute_solution_cost(candidate_routes, M)

        delta = candidate_cost - current_cost
        accept = False
        if delta < 0:
            accept = True
        else:
            prob = np.exp(-delta / T) if T > 1e-8 else 0.0
            if rng.random() < prob:
                accept = True

        if accept:
            current_routes = candidate_routes
            current_cost = candidate_cost

        if current_cost < best_cost - 1e-6:
            best_cost = current_cost
            best_routes = [r[:] for r in current_routes]

        # Enfriamiento lineal
        T = T0 * (1 - it / iterations)
        if it % max(1, iterations // 8) == 0:
            print(f"[ALNS-GPU] Iter {it}/{iterations} | T={T:.3f} | best_cost={best_cost:.3f}")

    print(f"[ALNS-GPU] Best cost = {best_cost:.3f}")
    return best_routes, best_cost


def plot_solution(routes: List[List[int]], nodes_df: pd.DataFrame, out_path: Path):
    """
    Dibuja la solución usando las coordenadas de amazon_nodes_demo.csv.
    Asume columnas:
      - depot: node_id == 'DEPOT', usa store_lon / store_lat
      - clientes: node_id == 'Ck', usa drop_lon / drop_lat
    """
    depot = nodes_df[nodes_df["node_id"] == "DEPOT"].iloc[0]
    depot_x = depot["store_lon"]
    depot_y = depot["store_lat"]

    plt.figure(figsize=(6, 6))
    plt.scatter(depot_x, depot_y, marker="s", label="DEPOT")

    cmap = plt.cm.get_cmap("tab20", len(routes))

    for i, route in enumerate(routes):
        xs = []
        ys = []
        for node in route:
            if node == 0:
                xs.append(depot_x)
                ys.append(depot_y)
            else:
                row = nodes_df[nodes_df["node_id"] == f"C{node}"].iloc[0]
                xs.append(row["drop_lon"])
                ys.append(row["drop_lat"])
        plt.plot(xs, ys, marker="o", label=f"Veh {i+1}", color=cmap(i))

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Amazon VRP Solution (GPU)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[VRP-GPU] Plot saved to: {out_path}")


def save_solution_text(routes: List[List[int]], best_cost: float, out_path: Path):
    """
    Guarda un archivo de texto tipo:
      Best total cost: ...
      Vehicle 1: DEPOT -> C3 -> C7 -> DEPOT
      ...
    """
    lines = []
    lines.append(f"Best total cost: {best_cost:.6f}")
    for i, route in enumerate(routes):
        # route es [0, ..., 0]
        node_names = ["DEPOT"] + [f"C{node}" for node in route[1:-1]] + ["DEPOT"]
        route_str = " -> ".join(node_names)
        lines.append(f"Vehicle {i+1}: {route_str}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[VRP-GPU] Solution text saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Amazon VRP solver with GPU-accelerated cost evaluation (simple ALNS)."
    )
    parser.add_argument(
        "--matrix-csv",
        type=str,
        required=True,
        help="Time matrix CSV (amazon_time_matrix_demo.csv)",
    )
    parser.add_argument(
        "--nodes-csv",
        type=str,
        required=True,
        help="Nodes CSV (amazon_nodes_demo.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Number of ALNS iterations",
    )
    parser.add_argument(
        "--max-destroy",
        type=int,
        default=5,
        help="Max customers to remove in destroy step",
    )
    parser.add_argument(
        "--num-vehicles",
        type=int,
        default=3,
        help="Number of vehicles",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Use CUDA GPU if available",
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seleccionar dispositivo
    if args.use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[VRP-GPU] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[VRP-GPU] Using CPU (no CUDA or --use-gpu not set).")

    matrix_csv = Path(args.matrix_csv)
    nodes_csv = Path(args.nodes_csv)

    M, labels = load_time_matrix(matrix_csv, device=device)
    if labels[0] != "DEPOT":
        raise ValueError("First row/col of matrix must be DEPOT.")
    num_nodes = len(labels)
    print(f"[VRP-GPU] Loaded time matrix for {num_nodes-1} customers (+ depot).")

    nodes_df = load_nodes(nodes_csv)

    # Resolver con ALNS simple
    routes, best_cost = alns_solve(
        M=M,
        num_vehicles=args.num_vehicles,
        iterations=args.iterations,
        max_destroy=args.max_destroy,
        seed=args.seed,
    )

    # Guardar solución texto
    sol_txt_path = out_dir / "amazon_vrp_solution_gpu.txt"
    save_solution_text(routes, best_cost, sol_txt_path)

    # Gráfico
    plot_path = out_dir / "amazon_vrp_solution_gpu.png"
    plot_solution(routes, nodes_df, plot_path)


if __name__ == "__main__":
    main()


import argparse
from pathlib import Path
from typing import List, Tuple, Dict
import random
import json
import time
from math import radians, sin, cos, sqrt, atan2

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Carga de matriz y nodos
# ---------------------------------------------------------------------


def load_time_matrix(matrix_csv: Path, device: torch.device) -> Tuple[torch.Tensor, List[str]]:
    df_M = pd.read_csv(matrix_csv, index_col=0)
    labels = list(df_M.index)
    M_np = df_M.values.astype(float)
    M = torch.tensor(M_np, dtype=torch.float32, device=device)
    return M, labels


def load_nodes(nodes_csv: Path) -> pd.DataFrame:
    return pd.read_csv(nodes_csv)


# ---------------------------------------------------------------------
# Cálculo de costos (tiempo de viaje)
# ---------------------------------------------------------------------


def compute_route_cost(route: List[int], M: torch.Tensor) -> float:
    """Coste de una ruta (lista de índices de nodos, incluyendo 0 al inicio y al final)."""
    if len(route) < 2:
        return 0.0
    idx = torch.tensor(route, dtype=torch.long, device=M.device)
    return float(M[idx[:-1], idx[1:]].sum().item())


def compute_solution_cost(routes: List[List[int]], M: torch.Tensor) -> float:
    return sum(compute_route_cost(r, M) for r in routes)


# ---------------------------------------------------------------------
# Distancia geográfica aproximada (km) usando lat/lon
# ---------------------------------------------------------------------


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia aproximada en km entre dos puntos (lat, lon) usando Haversine."""
    R = 6371.0  # radio Tierra km
    phi1 = radians(lat1)
    phi2 = radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(dlambda / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c


def compute_solution_distance_km(routes: List[List[int]], nodes_df: pd.DataFrame) -> float:
    """
    Distancia total aproximada en km, usando:
      - DEPOT: store_lat/store_lon
      - Clientes: drop_lat/drop_lon
    """
    # Construimos un diccionario node_id -> (lat, lon)
    coord_map: Dict[str, Tuple[float, float]] = {}
    for _, row in nodes_df.iterrows():
        nid = row["node_id"]
        if nid == "DEPOT":
            coord_map[nid] = (row["store_lat"], row["store_lon"])
        else:
            coord_map[nid] = (row["drop_lat"], row["drop_lon"])

    total_km = 0.0
    for r in routes:
        for i in range(len(r) - 1):
            a = r[i]
            b = r[i + 1]
            if a == 0:
                ida = "DEPOT"
            else:
                ida = f"C{a}"
            if b == 0:
                idb = "DEPOT"
            else:
                idb = f"C{b}"
            lat1, lon1 = coord_map[ida]
            lat2, lon2 = coord_map[idb]
            total_km += haversine_km(lat1, lon1, lat2, lon2)
    return total_km


# ---------------------------------------------------------------------
# Solución inicial (Nearest Neighbor en chunks)
# ---------------------------------------------------------------------


def nearest_neighbor_init(
    num_nodes: int,
    num_vehicles: int,
    M: torch.Tensor,
    rng: random.Random
) -> List[List[int]]:
    """
    Solución inicial:
    - repartimos clientes en num_vehicles chunks,
    - construimos tour NN en cada chunk.
    """
    customers = list(range(1, num_nodes))  # 1..N-1 son clientes
    rng.shuffle(customers)
    routes: List[List[int]] = []

    if num_vehicles <= 0:
        num_vehicles = 1

    chunk_size = max(1, int(np.ceil(len(customers) / num_vehicles)))
    for v in range(num_vehicles):
        chunk = customers[v * chunk_size:(v + 1) * chunk_size]
        if not chunk:
            continue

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


# ---------------------------------------------------------------------
# 2-opt
# ---------------------------------------------------------------------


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


# ---------------------------------------------------------------------
# Destroy operators
# ---------------------------------------------------------------------


def random_removal(routes: List[List[int]], max_destroy: int, rng: random.Random) -> Tuple[List[List[int]], List[int]]:
    """Elimina clientes al azar."""
    all_customers = [node for r in routes for node in r[1:-1]]
    if not all_customers:
        return routes, []

    num_remove = rng.randint(1, min(max_destroy, len(all_customers)))
    removed = set(rng.sample(all_customers, num_remove))

    new_routes: List[List[int]] = []
    removed_nodes: List[int] = []

    for r in routes:
        new_r = [r[0]]
        for node in r[1:-1]:
            if node in removed:
                removed_nodes.append(node)
            else:
                new_r.append(node)
        new_r.append(0)
        new_routes.append(new_r)

    return new_routes, removed_nodes


def worst_removal(routes: List[List[int]], max_destroy: int, M: torch.Tensor, rng: random.Random) -> Tuple[List[List[int]], List[int]]:
    """Elimina los clientes con mayor costo marginal (peor impacto en la ruta)."""
    contributions: Dict[int, float] = {}
    for r in routes:
        for pos in range(1, len(r) - 1):
            a = r[pos - 1]
            b = r[pos]
            c = r[pos + 1]
            inc = float(M[a, b].item() + M[b, c].item() - M[a, c].item())
            contributions[b] = contributions.get(b, 0.0) + inc

    if not contributions:
        return routes, []

    sorted_customers = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
    num_remove = min(max_destroy, len(sorted_customers))
    to_remove = {cid for cid, _ in sorted_customers[:num_remove]}

    new_routes: List[List[int]] = []
    removed_nodes: List[int] = []

    for r in routes:
        new_r = [r[0]]
        for node in r[1:-1]:
            if node in to_remove:
                removed_nodes.append(node)
            else:
                new_r.append(node)
        new_r.append(0)
        new_routes.append(new_r)

    return new_routes, removed_nodes


def repair_insert(
    routes: List[List[int]],
    removed_nodes: List[int],
    M: torch.Tensor,
    rng: random.Random
) -> List[List[int]]:
    """Reinserta cada cliente en la mejor posición global (como en ALNS)."""
    new_routes = [r[:] for r in routes]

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
            rng_route = rng.randrange(len(new_routes))
            new_routes[rng_route].insert(-1, node)
        else:
            new_routes[best_route_idx].insert(best_pos, node)

    return new_routes


# ---------------------------------------------------------------------
# Política RL estilo bandit para elegir operador
# ---------------------------------------------------------------------


class OperatorRLPolicy:
    def __init__(self, operators: List[str], tl_path: Path, alpha: float = 0.1, tau: float = 0.5):
        self.operators = operators
        self.alpha = alpha   # tasa de aprendizaje
        self.tau = tau       # temperatura para softmax
        self.q: Dict[str, float] = {op: 0.0 for op in operators}
        self.counts: Dict[str, int] = {op: 0 for op in operators}
        self.tl_path = tl_path

        # Transfer learning: cargar Q si existe
        if self.tl_path.exists():
            try:
                data = json.loads(self.tl_path.read_text(encoding="utf-8"))
                for op in operators:
                    if op in data.get("q", {}):
                        self.q[op] = float(data["q"][op])
                        self.counts[op] = int(data.get("counts", {}).get(op, 0))
                print(f"[HYBRID-RL] Loaded TL Q-values from {self.tl_path}")
            except Exception as e:
                print(f"[HYBRID-RL] WARNING: could not load TL file {self.tl_path}: {e}")

    def select_operator(self, rng: random.Random) -> str:
        """Softmax sobre Q para elegir operador."""
        qs = np.array([self.q[op] for op in self.operators], dtype=float)
        if self.tau <= 1e-6:
            idx = int(np.argmax(qs))
            return self.operators[idx]

        qs_scaled = qs / self.tau
        qs_scaled -= qs_scaled.max()
        probs = np.exp(qs_scaled)
        probs_sum = probs.sum()
        if probs_sum <= 0:
            probs = np.ones_like(qs) / len(qs)
        else:
            probs /= probs_sum

        r = rng.random()
        cum = 0.0
        for i, p in enumerate(probs):
            cum += p
            if r <= cum:
                return self.operators[i]
        return self.operators[-1]

    def update(self, op: str, reward: float):
        """Q-learning simple: Q <- Q + alpha * (reward - Q)."""
        old_q = self.q[op]
        new_q = old_q + self.alpha * (reward - old_q)
        self.q[op] = new_q
        self.counts[op] += 1

    def save(self):
        data = {
            "q": self.q,
            "counts": self.counts,
        }
        try:
            self.tl_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"[HYBRID-RL] Saved TL Q-values to {self.tl_path}")
        except Exception as e:
            print(f"[HYBRID-RL] WARNING: could not save TL file {self.tl_path}: {e}")


# ---------------------------------------------------------------------
# ALNS híbrido (ML + 2-opt + RL bandit + TL)
# ---------------------------------------------------------------------


def alns_hybrid(
    M: torch.Tensor,
    num_vehicles: int,
    iterations: int,
    max_destroy: int,
    seed: int,
    tl_path: Path,
) -> Tuple[List[List[int]], float]:
    rng = random.Random(seed)
    num_nodes = M.shape[0]

    operators = ["random_removal", "worst_removal"]
    policy = OperatorRLPolicy(operators, tl_path=tl_path, alpha=0.1, tau=0.5)

    routes = nearest_neighbor_init(num_nodes, num_vehicles, M, rng)
    routes = two_opt_all(routes, M, rng)

    best_routes = [r[:] for r in routes]
    best_cost = compute_solution_cost(best_routes, M)
    current_routes = [r[:] for r in best_routes]
    current_cost = best_cost

    T0 = current_cost / 10.0 if current_cost > 0 else 1.0
    T = T0

    print(f"[HYBRID] Initial cost (total travel time units) = {current_cost:.3f}")

    for it in range(1, iterations + 1):
        op = policy.select_operator(rng)

        if op == "random_removal":
            destroyed_routes, removed_nodes = random_removal(current_routes, max_destroy, rng)
        elif op == "worst_removal":
            destroyed_routes, removed_nodes = worst_removal(current_routes, max_destroy, M, rng)
        else:
            destroyed_routes, removed_nodes = random_removal(current_routes, max_destroy, rng)

        repaired_routes = repair_insert(destroyed_routes, removed_nodes, M, rng)
        candidate_routes = two_opt_all(repaired_routes, M, rng)
        candidate_cost = compute_solution_cost(candidate_routes, M)

        delta = candidate_cost - current_cost
        accept = False
        reward = 0.0

        if delta < 0:
            accept = True
            reward = -delta
        else:
            prob = np.exp(-delta / T) if T > 1e-8 else 0.0
            if rng.random() < prob:
                accept = True
                reward = 0.0

        if accept:
            current_routes = candidate_routes
            current_cost = candidate_cost

        if current_cost < best_cost - 1e-6:
            best_cost = current_cost
            best_routes = [r[:] for r in current_routes]
            reward += 0.5 * (T0 / (1 + it))

        policy.update(op, reward)

        T = T0 * (1 - it / iterations)
        if it % max(1, iterations // 8) == 0:
            print(
                f"[HYBRID] Iter {it}/{iterations} | T={T:.3f} | best_cost={best_cost:.3f} "
                f"| op={op} | reward={reward:.4f} | Q={policy.q}"
            )

    print(f"[HYBRID] Best cost (total travel time units) = {best_cost:.3f}")
    policy.save()
    return best_routes, best_cost


# ---------------------------------------------------------------------
# Plot y guardado de solución
# ---------------------------------------------------------------------


def plot_solution(routes: List[List[int]], nodes_df: pd.DataFrame, out_path: Path):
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
    plt.title("Amazon VRP Hybrid Solution (ML + ALNS + RL/TL)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[HYBRID] Plot saved to: {out_path}")


def save_solution_text(
    routes: List[List[int]],
    best_cost: float,
    total_distance_km: float,
    runtime_seconds: float,
    out_path: Path
):
    lines = []
    lines.append(f"Best total objective (travel time units): {best_cost:.6f}")
    lines.append(f"Approx total distance (km): {total_distance_km:.6f}")
    lines.append(f"Compute time (seconds): {runtime_seconds:.6f}")
    lines.append("")
    for i, route in enumerate(routes):
        node_names = ["DEPOT"] + [f"C{node}" for node in route[1:-1]] + ["DEPOT"]
        route_str = " -> ".join(node_names)
        lines.append(f"Vehicle {i+1}: {route_str}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[HYBRID] Solution text saved to: {out_path}")


# ---------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Amazon VRP hybrid solver (ML + 2-opt + ALNS + RL bandit + TL)."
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
        default=2000,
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
        help="Intentar usar CUDA GPU si está disponible (si falla, cae a CPU).",
    )
    parser.add_argument(
        "--tl-file",
        type=str,
        default=None,
        help="Path a JSON con Q-values iniciales (Transfer Learning). Si no se da, se usa out-dir/alns_operator_q_hybrid.json",
    )

    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()

    # Selección de dispositivo con fallback
    if args.use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "CUDA device"
        print(f"[HYBRID] Intentando usar GPU: {name}")
    else:
        device = torch.device("cpu")
        print("[HYBRID] Usando CPU (no CUDA o --use-gpu no seteado).")

    matrix_csv = Path(args.matrix_csv)
    nodes_csv = Path(args.nodes_csv)

    # Intentar cargar matriz en GPU; si CUDA falla, caer a CPU
    try:
        M, labels = load_time_matrix(matrix_csv, device=device)
    except RuntimeError as e:
        msg = str(e)
        if "no kernel image is available" in msg or "not compatible" in msg:
            print("[HYBRID] WARNING: CUDA no compatible con la GPU / PyTorch instalado.")
            print("[HYBRID] Haciendo fallback a CPU...")
            device = torch.device("cpu")
            M, labels = load_time_matrix(matrix_csv, device=device)
        else:
            raise

    if labels[0] != "DEPOT":
        raise ValueError("First row/col of matrix must be DEPOT.")
    num_nodes = len(labels)
    print(f"[HYBRID] Loaded time matrix for {num_nodes-1} customers (+ depot).")
    print(f"[HYBRID] Device final usado para costos: {device}")

    nodes_df = load_nodes(nodes_csv)

    # path para Transfer Learning
    if args.tl_file is not None:
        tl_path = Path(args.tl_file)
    else:
        tl_path = out_dir / "alns_operator_q_hybrid.json"

    routes, best_cost = alns_hybrid(
        M=M,
        num_vehicles=args.num_vehicles,
        iterations=args.iterations,
        max_destroy=args.max_destroy,
        seed=args.seed,
        tl_path=tl_path,
    )

    # Métricas finales
    total_distance_km = compute_solution_distance_km(routes, nodes_df)
    runtime_seconds = time.perf_counter() - start_time

    print(f"[HYBRID] === FINAL METRICS ===")
    print(f"[HYBRID] Total travel time (objective units): {best_cost:.3f}")
    print(f"[HYBRID] Total distance ~ {total_distance_km:.3f} km")
    print(f"[HYBRID] Compute time: {runtime_seconds:.3f} s")

    sol_txt_path = out_dir / "amazon_vrp_solution_hybrid.txt"
    save_solution_text(routes, best_cost, total_distance_km, runtime_seconds, sol_txt_path)

    plot_path = out_dir / "amazon_vrp_solution_hybrid.png"
    plot_solution(routes, nodes_df, plot_path)


if __name__ == "__main__":
    main()

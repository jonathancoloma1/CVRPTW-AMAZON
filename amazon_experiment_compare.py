import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Utilidades generales
# -----------------------------


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia en km entre dos puntos (lat, lon)."""
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(
        dlambda / 2
    ) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


# -----------------------------
# Carga de datos
# -----------------------------


def load_nodes(nodes_csv: Path) -> pd.DataFrame:
    """
    Lee el CSV de nodos generado por amazon_time_oracle.py y construye columnas lat/lon.
    Espera columnas:
      - node_index
      - is_depot (1 o 0)
      - store_lat, store_lon
      - drop_lat, drop_lon
      - delivery_time_dataset (tiempo real del dataset, minutos)
    """
    df = pd.read_csv(nodes_csv)

    required = {
        "node_index",
        "is_depot",
        "store_lat",
        "store_lon",
        "drop_lat",
        "drop_lon",
        "delivery_time_dataset",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Faltan columnas requeridas en {nodes_csv}: {sorted(missing)}"
        )

    df = df.sort_values("node_index").reset_index(drop=True)

    # Construimos columnas lat/lon coherentes con el depósito y clientes
    lats = []
    lons = []
    for _, row in df.iterrows():
        if int(row["is_depot"]) == 1:
            lats.append(float(row["store_lat"]))
            lons.append(float(row["store_lon"]))
        else:
            lats.append(float(row["drop_lat"]))
            lons.append(float(row["drop_lon"]))

    df["lat"] = lats
    df["lon"] = lons

    return df


def load_time_matrix_np(
    matrix_csv: Path, node_indices: Sequence[int]
) -> Tuple[np.ndarray, List[int]]:
    """
    Lee la matriz de tiempos desde CSV y la reordena según node_indices.
    El CSV debe tener índices y columnas con los mismos node_index
    (aunque estén como string, aquí los convertimos a int).
    """
    df_M = pd.read_csv(matrix_csv, index_col=0)

    # Intentar convertir índice y columnas a int (para arreglar '0','1',... vs 0,1,...)
    try:
        df_M.index = df_M.index.astype(int)
        df_M.columns = df_M.columns.astype(int)
    except Exception:
        # Si no se puede, dejamos como está
        pass

    # Comprobación amigable
    missing_idx = set(node_indices).difference(df_M.index)
    if missing_idx:
        raise ValueError(
            f"La matriz {matrix_csv} no contiene todos los node_index requeridos.\n"
            f"Faltan: {sorted(missing_idx)}\n"
            f"Índices disponibles en la matriz: {list(df_M.index)}"
        )

    df_M = df_M.loc[node_indices, node_indices]
    M = df_M.values.astype(float)
    labels = list(node_indices)
    return M, labels


def build_distance_matrix_from_nodes(df_nodes: pd.DataFrame) -> np.ndarray:
    """Construye una matriz de distancias geométricas (km) usando lat/lon."""
    df_nodes = df_nodes.sort_values("node_index").reset_index(drop=True)
    lats = df_nodes["lat"].to_list()
    lons = df_nodes["lon"].to_list()
    n = len(lats)
    M = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            M[i, j] = haversine_km(lats[i], lons[i], lats[j], lons[j])
    return M


# -----------------------------
# Jitter solo para visualización
# -----------------------------


def build_jitter_map(
    df_nodes: pd.DataFrame,
    jitter_radius_deg: float = 0.004,
    seed: int = 42,
) -> Dict[int, Tuple[float, float]]:
    """
    Genera un mapa node_index -> (lon_j, lat_j) aplicando jitter SOLO a nodos con misma ubicación.
    Si en un grupo hay k nodos con la misma (lat, lon), se deja 1 sin jitter y se desplazan los otros k-1.
    """
    rng = np.random.RandomState(seed)
    coord_groups: Dict[Tuple[float, float], List[int]] = {}

    for _, row in df_nodes.iterrows():
        idx = int(row["node_index"])
        lat = float(row["lat"])
        lon = float(row["lon"])
        key = (round(lat, 6), round(lon, 6))  # redondeo para agrupar mejor
        coord_groups.setdefault(key, []).append(idx)

    jitter_map: Dict[int, Tuple[float, float]] = {}
    for (lat, lon), idxs in coord_groups.items():
        if len(idxs) == 1:
            jitter_map[idxs[0]] = (lon, lat)
        else:
            # Dejar el primero sin jitter
            jitter_map[idxs[0]] = (lon, lat)
            # Aplicar jitter más grande a los restantes
            for node_idx in idxs[1:]:
                angle = rng.uniform(0, 2 * math.pi)
                radius = rng.uniform(0, jitter_radius_deg)
                dlat = radius * math.sin(angle)
                dlon = radius * math.cos(angle)
                jitter_map[node_idx] = (lon + dlon, lat + dlat)

    return jitter_map


# -----------------------------
# Representación de soluciones
# -----------------------------


def build_baseline_routes(df_nodes: pd.DataFrame) -> List[List[int]]:
    """
    Solución base "real": cada cliente es un vehículo distinto (una entrega individual).
    Representamos rutas como listas de clientes (sin incluir el depósito 0).
    """
    df_nodes = df_nodes.sort_values("node_index").reset_index(drop=True)
    customers = df_nodes[df_nodes["is_depot"] == 0]["node_index"].astype(int).tolist()
    routes = [[c] for c in customers]
    return routes


def flatten_routes(routes: List[List[int]]) -> List[int]:
    return [c for r in routes for c in r]


def check_feasibility(
    routes: List[List[int]], customers: Sequence[int], max_stops: int
) -> None:
    """Verifica que todos los clientes aparecen exactamente una vez y que se respeta max_stops."""
    flat = flatten_routes(routes)
    flat_sorted = sorted(flat)
    cust_sorted = sorted(customers)
    if flat_sorted != cust_sorted:
        raise ValueError(
            f"La solución no cubre correctamente a los clientes. "
            f"Esperado={cust_sorted}, obtenido={flat_sorted}"
        )
    for r in routes:
        if len(r) > max_stops:
            raise ValueError(
                f"Ruta con demasiados clientes: {len(r)} > max_stops={max_stops}"
            )


def build_initial_routes(
    customers: Sequence[int],
    max_stops: int,
    rng: np.random.RandomState,
) -> List[List[int]]:
    """
    Construye una solución inicial simple dividiendo la lista de clientes en bloques de tamaño max_stops.
    """
    customers = list(customers)
    rng.shuffle(customers)
    routes: List[List[int]] = []
    for i in range(0, len(customers), max_stops):
        routes.append(customers[i : i + max_stops])
    return routes


# -----------------------------
# Cálculo de costes
# -----------------------------


def route_distance_km(route: List[int], M_dist: np.ndarray) -> float:
    if not route:
        return 0.0
    dist = 0.0
    prev = 0
    for c in route:
        dist += M_dist[prev, c]
        prev = c
    dist += M_dist[prev, 0]
    return dist


def route_time_M(route: List[int], M_time: np.ndarray) -> float:
    if not route:
        return 0.0
    t = 0.0
    prev = 0
    for c in route:
        t += M_time[prev, c]
        prev = c
    t += M_time[prev, 0]
    return t


def compute_solution_metrics(
    routes: List[List[int]],
    M_dist: np.ndarray,
    M_time: np.ndarray,
    max_stops: int,
) -> Tuple[float, float, float, float, float, int]:
    """
    Devuelve:
      - total_distance_km
      - total_time_M
      - avg_distance_per_customer
      - avg_time_M_per_customer
      - cost_scalar (para la ALNS)
      - num_vehicles
    """
    customers = flatten_routes(routes)
    n_cust = len(customers)
    num_vehicles = len(routes)

    total_dist = 0.0
    total_time = 0.0
    for r in routes:
        if len(r) > max_stops:
            # Penalización fuerte si se viola la capacidad
            return (
                1e12,
                1e12,
                1e12,
                1e12,
                1e15,
                num_vehicles,
            )
        total_dist += route_distance_km(r, M_dist)
        total_time += route_time_M(r, M_time)

    if n_cust > 0:
        avg_dist = total_dist / n_cust
        avg_time = total_time / n_cust
    else:
        avg_dist = 0.0
        avg_time = 0.0

    # Jerarquía: 1) num_vehicles, 2) distancia, 3) tiempo
    cost_scalar = num_vehicles * 1e6 + total_dist * 1e3 + total_time

    return total_dist, total_time, avg_dist, avg_time, cost_scalar, num_vehicles


# -----------------------------
# Operadores ALNS (multi-ruta)
# -----------------------------


def random_removal(
    routes: List[List[int]],
    q: int,
    rng: np.random.RandomState,
) -> Tuple[List[List[int]], List[int]]:
    """Elimina q clientes al azar de las rutas."""
    customers = flatten_routes(routes)
    if q >= len(customers):
        q = len(customers) - 1
    removed = rng.choice(customers, size=q, replace=False).tolist()
    removed_set = set(removed)
    new_routes: List[List[int]] = []
    for r in routes:
        nr = [c for c in r if c not in removed_set]
        if nr:
            new_routes.append(nr)
    return new_routes, removed


def worst_removal(
    routes: List[List[int]],
    M_time: np.ndarray,
    q: int,
    rng: np.random.RandomState,
) -> Tuple[List[List[int]], List[int]]:
    """Elimina los q clientes con peor contribución de coste (aproximada) según M_time."""
    contribs: List[Tuple[float, int]] = []  # (delta, customer)
    for r in routes:
        if not r:
            continue
        prev = 0
        for i, c in enumerate(r):
            nxt = r[i + 1] if i + 1 < len(r) else 0
            t_orig = M_time[prev, c] + M_time[c, nxt]
            t_new = M_time[prev, nxt]
            delta = t_orig - t_new
            contribs.append((delta, c))
            prev = c

    if not contribs:
        return routes, []

    contribs.sort(reverse=True, key=lambda x: x[0])
    top = contribs[: min(q, len(contribs))]
    removed = [c for _, c in top]
    removed_set = set(removed)

    new_routes: List[List[int]] = []
    for r in routes:
        nr = [c for c in r if c not in removed_set]
        if nr:
            new_routes.append(nr)

    rng.shuffle(removed)
    return new_routes, removed


def greedy_insert(
    routes: List[List[int]],
    removed: List[int],
    M_time: np.ndarray,
    max_stops: int,
    rng: np.random.RandomState,
) -> List[List[int]]:
    """
    Inserta de forma codiciosa los clientes eliminados, tratando de minimizar incremento de tiempo.
    Siempre reinsertamos TODOS los clientes (no se permite dejarlos fuera).
    """
    routes = [list(r) for r in routes]
    removed = list(removed)
    rng.shuffle(removed)

    for c in removed:
        best_inc = None
        best_pos = None  # (route_idx, insert_pos)
        for ridx, r in enumerate(routes):
            if len(r) >= max_stops:
                continue
            for pos in range(len(r) + 1):
                if len(r) == 0:
                    inc = M_time[0, c] + M_time[c, 0] - M_time[0, 0]
                else:
                    prev = 0 if pos == 0 else r[pos - 1]
                    nxt = 0 if pos == len(r) else r[pos]
                    inc = M_time[prev, c] + M_time[c, nxt] - M_time[prev, nxt]
                if best_inc is None or inc < best_inc:
                    best_inc = inc
                    best_pos = (ridx, pos)
        new_route_inc = M_time[0, c] + M_time[c, 0]
        if best_inc is None or new_route_inc < best_inc:
            routes.append([c])
        else:
            ridx, pos = best_pos
            routes[ridx].insert(pos, c)

    return routes


def two_opt_route(route: List[int], M_dist: np.ndarray) -> List[int]:
    """Aplica 2-opt a una ruta (en espacio de clientes, depot=0 implícito)."""
    if len(route) < 3:
        return route
    best = route
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                a = 0 if i == 0 else best[i]
                b = best[i + 1]
                c = best[j]
                d = 0 if j == len(best) - 1 else best[j + 1]
                before = M_dist[a, b] + M_dist[c, d]
                after = M_dist[a, c] + M_dist[b, d]
                gain = before - after
                if gain > 1e-6:
                    best = best[: i + 1] + best[i + 1 : j + 1][::-1] + best[j + 1 :]
                    improved = True
                    break
            if improved:
                break
    return best


# -----------------------------
# ALNS multi-vehículo
# -----------------------------


def alns_multi(
    customers: Sequence[int],
    M_dist: np.ndarray,
    M_time: np.ndarray,
    max_stops: int,
    time_limit_s: float,
    rng: np.random.RandomState,
    initial_routes: List[List[int]] | None = None,
) -> Tuple[List[List[int]], Dict[str, float]]:
    """
    ALNS multi-vehículo simple con operadores random_removal, worst_removal y greedy_insert + 2-opt.
    Minimiza jerárquicamente: num_vehículos, distancia, tiempo.
    """
    if not customers:
        return [], {
            "total_distance_km": 0.0,
            "total_time_M": 0.0,
            "avg_distance_per_customer": 0.0,
            "avg_time_M_per_customer": 0.0,
            "num_vehicles": 0,
            "runtime_s": 0.0,
        }

    customers = list(customers)

    if initial_routes is not None:
        seen = set(flatten_routes(initial_routes))
        missing = [c for c in customers if c not in seen]
        routes = [list(r) for r in initial_routes if r]
        if missing:
            routes = greedy_insert(routes, missing, M_time, max_stops, rng)
    else:
        routes = build_initial_routes(customers, max_stops, rng)

    (
        total_dist,
        total_time,
        avg_dist,
        avg_time,
        cost_scalar,
        num_vehicles,
    ) = compute_solution_metrics(routes, M_dist, M_time, max_stops)

    best_routes = [list(r) for r in routes]
    best_cost = cost_scalar
    best_metrics = {
        "total_distance_km": total_dist,
        "total_time_M": total_time,
        "avg_distance_per_customer": avg_dist,
        "avg_time_M_per_customer": avg_time,
        "num_vehicles": num_vehicles,
    }

    current_routes = [list(r) for r in routes]
    current_cost = cost_scalar

    t0 = time.perf_counter()
    T0 = 1.0
    T_min = 1e-3

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= time_limit_s:
            break
        frac = elapsed / max(time_limit_s, 1e-9)
        T = max(T_min, T0 * (1.0 - frac))

        q = max(1, int(0.2 * len(customers)))
        if rng.rand() < 0.5:
            destroyed, removed = random_removal(current_routes, q, rng)
        else:
            destroyed, removed = worst_removal(current_routes, M_time, q, rng)

        candidate_routes = greedy_insert(destroyed, removed, M_time, max_stops, rng)
        candidate_routes = [two_opt_route(r, M_dist) for r in candidate_routes]

        (
            cand_dist,
            cand_time,
            cand_avg_dist,
            cand_avg_time,
            cand_cost,
            cand_num_veh,
        ) = compute_solution_metrics(candidate_routes, M_dist, M_time, max_stops)

        accept = False
        if cand_cost < current_cost:
            accept = True
        else:
            delta = cand_cost - current_cost
            if T > 0:
                prob = math.exp(-delta / T)
                if rng.rand() < prob:
                    accept = True

        if accept:
            current_routes = candidate_routes
            current_cost = cand_cost

            if cand_cost < best_cost:
                best_cost = cand_cost
                best_routes = [list(r) for r in candidate_routes]
                best_metrics = {
                    "total_distance_km": cand_dist,
                    "total_time_M": cand_time,
                    "avg_distance_per_customer": cand_avg_dist,
                    "avg_time_M_per_customer": cand_avg_time,
                    "num_vehicles": cand_num_veh,
                }

    runtime_s = time.perf_counter() - t0
    best_metrics["runtime_s"] = runtime_s

    try:
        check_feasibility(best_routes, customers, max_stops)
    except ValueError as e:
        print("[WARN] Solución ALNS no factible:", e)

    return best_routes, best_metrics


# -----------------------------
# Memoria híbrida
# -----------------------------


def load_hybrid_memory(path: Path) -> Tuple[List[List[int]] | None, float | None]:
    if not path.exists():
        return None, None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        routes = [[int(c) for c in r] for r in data.get("routes", [])]
        best_time = float(data.get("best_time_M", None))
        return routes, best_time
    except Exception as e:
        print(f"[WARN] No pude leer memoria híbrida {path}: {e}")
        return None, None


def save_hybrid_memory(path: Path, routes: List[List[int]], best_time_M: float) -> None:
    data = {
        "best_time_M": float(best_time_M),
        "routes": [[int(c) for c in r] for r in routes],
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# -----------------------------
# Gráficos
# -----------------------------


def plot_solution(
    ax: plt.Axes,
    df_nodes: pd.DataFrame,
    routes: List[List[int]],
    jitter_map: Dict[int, Tuple[float, float]],
    title: str,
) -> None:
    cmap = plt.colormaps["tab20"]
    depot_row = df_nodes[df_nodes["is_depot"] == 1].iloc[0]
    depot_idx = int(depot_row["node_index"])
    depot_x, depot_y = jitter_map[depot_idx]
    ax.scatter([depot_x], [depot_y], marker="s", s=80, color="black", label="Depósito")

    for ridx, r in enumerate(routes):
        if not r:
            continue
        color = cmap(ridx % 20)
        xs = [depot_x]
        ys = [depot_y]
        for c in r:
            x, y = jitter_map[int(c)]
            xs.append(x)
            ys.append(y)
        xs.append(depot_x)
        ys.append(depot_y)
        ax.plot(xs, ys, "-", linewidth=1.5, color=color)
        ax.scatter(xs[1:-1], ys[1:-1], s=20, color=color)

    ax.set_title(title)
    ax.set_xlabel("lon (jitter)")
    ax.set_ylabel("lat (jitter)")
    ax.grid(True, alpha=0.3)


def plot_routes_three_solutions(
    df_nodes: pd.DataFrame,
    routes_real: List[List[int]],
    routes_opt: List[List[int]],
    routes_hybrid: List[List[int]],
    out_path: Path,
    jitter_radius_deg: float = 0.004,
) -> None:
    jitter_map = build_jitter_map(df_nodes, jitter_radius_deg=jitter_radius_deg, seed=123)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    plot_solution(axes[0], df_nodes, routes_real, jitter_map, "Real (entregas individuales)")
    plot_solution(axes[1], df_nodes, routes_opt, jitter_map, "Óptimo geométrico (ALNS)")
    plot_solution(axes[2], df_nodes, routes_hybrid, jitter_map, "Híbrido (ALNS + memoria)")

    xs = [xy[0] for xy in jitter_map.values()]
    ys = [xy[1] for xy in jitter_map.values()]
    margin_x = (max(xs) - min(xs)) * 0.1 if xs else 0.01
    margin_y = (max(ys) - min(ys)) * 0.1 if ys else 0.01
    for ax in axes:
        ax.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
        ax.set_ylim(min(ys) - margin_y, max(ys) + margin_y)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# -----------------------------
# Experimento principal
# -----------------------------


def run_experiment(
    amazon_csv: Path,
    nodes_csv: Path,
    matrix_csv: Path,
    out_dir: Path,
    time_limit_opt: float,
    time_limit_hybrid: float,
    max_stops: int,
    seed: int,
) -> None:
    rng = np.random.RandomState(seed)
    ensure_dir(out_dir)

    print(f"Leyendo amazon_csv desde: {amazon_csv}")
    df_amazon = pd.read_csv(amazon_csv)  # se carga por consistencia, por si lo usas después

    df_nodes = load_nodes(nodes_csv)
    node_indices = df_nodes["node_index"].astype(int).tolist()
    print(
        f"[EXP] Leyendo nodos y matriz desde: {nodes_csv}, {matrix_csv} "
        f"({len(node_indices)} nodos)"
    )
    M_time, labels_time = load_time_matrix_np(matrix_csv, node_indices)
    if labels_time != node_indices:
        print("[WARN] labels_time != node_indices; se usa el orden de node_indices.")

    M_dist = build_distance_matrix_from_nodes(df_nodes)

    customers = [idx for idx in node_indices if idx != 0]

    # --------- Baseline real ----------
    routes_real = build_baseline_routes(df_nodes)
    df_nodes_sorted = df_nodes.sort_values("node_index").reset_index(drop=True)

    real_times = df_nodes_sorted[df_nodes_sorted["is_depot"] == 0][
        "delivery_time_dataset"
    ].astype(float)
    total_time_real_dataset = float(real_times.sum())

    total_dist_real = 0.0
    total_time_real_M = 0.0
    for r in routes_real:
        total_dist_real += route_distance_km(r, M_dist)
        total_time_real_M += route_time_M(r, M_time)

    num_vehicles_real = len(routes_real)
    n_cust = len(customers)
    avg_dist_real = total_dist_real / n_cust if n_cust > 0 else 0.0
    avg_time_real_dataset = total_time_real_dataset / n_cust if n_cust > 0 else 0.0
    avg_time_real_M = total_time_real_M / n_cust if n_cust > 0 else 0.0

    print(
        f"[EXP] Baseline real: {n_cust} pedidos, "
        f"num_vehicles_real={num_vehicles_real}, "
        f"total_distance_real_km={total_dist_real:.3f}, "
        f"total_time_real_dataset={total_time_real_dataset:.2f}, "
        f"total_time_real_M={total_time_real_M:.2f}"
    )

    # --------- Óptimo geométrico ----------
    print(
        f"[EXP] Buscando ruta óptima geométrica (time_limit_opt={time_limit_opt:.1f}s, "
        f"max_stops={max_stops})..."
    )
    t0 = time.perf_counter()
    routes_opt, metrics_opt = alns_multi(
        customers=customers,
        M_dist=M_dist,
        M_time=M_time,
        max_stops=max_stops,
        time_limit_s=time_limit_opt,
        rng=rng,
        initial_routes=None,
    )
    runtime_opt = metrics_opt.get("runtime_s", time.perf_counter() - t0)
    total_dist_opt = metrics_opt["total_distance_km"]
    total_time_opt_M = metrics_opt["total_time_M"]
    num_vehicles_opt = int(metrics_opt["num_vehicles"])

    print(
        f"[EXP] Óptimo geométrico aproximado: num_vehicles_opt={num_vehicles_opt}, "
        f"dist={total_dist_opt:.3f} km, time_M={total_time_opt_M:.2f}, "
        f"runtime={runtime_opt:.2f}s"
    )

    # --------- Híbrido (con memoria) ----------
    memory_path = out_dir / "hybrid_memory.json"
    routes_mem, best_time_mem = load_hybrid_memory(memory_path)
    if routes_mem is not None and best_time_mem is not None:
        print(
            f"[EXP] Usando ruta híbrida guardada como punto de partida (best_time_M={best_time_mem:.2f})"
        )
        initial_routes_hybrid = routes_mem
    else:
        print("[EXP] No hay memoria híbrida previa; se parte desde solución geométrica.")
        initial_routes_hybrid = routes_opt

    print(
        f"[EXP] Buscando ruta híbrida (time_limit_hybrid={time_limit_hybrid:.1f}s, "
        f"max_stops={max_stops}) con jerarquía (vehículos, distancia, tiempo)..."
    )

    t0 = time.perf_counter()
    routes_hybrid, metrics_hybrid = alns_multi(
        customers=customers,
        M_dist=M_dist,
        M_time=M_time,
        max_stops=max_stops,
        time_limit_s=time_limit_hybrid,
        rng=rng,
        initial_routes=initial_routes_hybrid,
    )
    runtime_hybrid = metrics_hybrid.get("runtime_s", time.perf_counter() - t0)
    total_dist_hybrid = metrics_hybrid["total_distance_km"]
    total_time_hybrid_M = metrics_hybrid["total_time_M"]
    num_vehicles_hybrid = int(metrics_hybrid["num_vehicles"])

    if best_time_mem is None or total_time_hybrid_M + 1e-6 < best_time_mem:
        print(
            f"[EXP] Nueva ruta híbrida mejora la memoria. time_M={total_time_hybrid_M:.2f} guardado."
        )
        save_hybrid_memory(memory_path, routes_hybrid, total_time_hybrid_M)
    else:
        print(
            f"[EXP] Ruta híbrida no mejora la memoria existente (best_time_M={best_time_mem:.2f})."
        )

    print(
        f"[EXP] Híbrido: num_vehicles_hybrid={num_vehicles_hybrid}, "
        f"dist={total_dist_hybrid:.3f} km, time_M={total_time_hybrid_M:.2f}, "
        f"runtime={runtime_hybrid:.2f}s"
    )

    # --------- Resumen a Excel ----------
    comparison_path = out_dir / "amazon_route_comparison.xlsx"
    data_rows = [
        {
            "solution": "real",
            "num_vehicles": num_vehicles_real,
            "total_distance_km": total_dist_real,
            "total_time_dataset": total_time_real_dataset,
            "total_time_M": total_time_real_M,
            "avg_distance_per_customer": avg_dist_real,
            "avg_time_dataset_per_customer": avg_time_real_dataset,
            "avg_time_M_per_customer": avg_time_real_M,
            "runtime_s": 0.0,
        },
        {
            "solution": "opt_geom",
            "num_vehicles": num_vehicles_opt,
            "total_distance_km": total_dist_opt,
            "total_time_dataset": np.nan,
            "total_time_M": total_time_opt_M,
            "avg_distance_per_customer": metrics_opt["avg_distance_per_customer"],
            "avg_time_dataset_per_customer": np.nan,
            "avg_time_M_per_customer": metrics_opt["avg_time_M_per_customer"],
            "runtime_s": runtime_opt,
        },
        {
            "solution": "hybrid",
            "num_vehicles": num_vehicles_hybrid,
            "total_distance_km": total_dist_hybrid,
            "total_time_dataset": np.nan,
            "total_time_M": total_time_hybrid_M,
            "avg_distance_per_customer": metrics_hybrid[
                "avg_distance_per_customer"
            ],
            "avg_time_dataset_per_customer": np.nan,
            "avg_time_M_per_customer": metrics_hybrid[
                "avg_time_M_per_customer"
            ],
            "runtime_s": runtime_hybrid,
        },
    ]
    df_comp = pd.DataFrame(data_rows)
    df_comp.to_excel(comparison_path, index=False)
    print(f"[EXP] Resumen guardado en: {comparison_path}")

    # --------- Figura de comparación ----------
    fig_path = out_dir / "amazon_routes_three_solutions.png"
    plot_routes_three_solutions(
        df_nodes=df_nodes,
        routes_real=routes_real,
        routes_opt=routes_opt,
        routes_hybrid=routes_hybrid,
        out_path=fig_path,
        jitter_radius_deg=0.004,
    )
    print(f"[EXP] Figura con las 3 soluciones guardada en: {fig_path}")
    print("[EXP] Listo ✅")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Comparación de rutas Amazon: real vs óptimo geométrico vs híbrido."
    )
    parser.add_argument(
        "--amazon-csv",
        type=str,
        required=True,
        help="Ruta al CSV original del dataset de Amazon (para tiempos reales).",
    )
    parser.add_argument(
        "--nodes-csv",
        type=str,
        required=True,
        help="CSV de nodos generado por amazon_time_oracle.py",
    )
    parser.add_argument(
        "--matrix-csv",
        type=str,
        required=True,
        help="Matriz de tiempos generada por amazon_time_oracle.py",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directorio de salida para Excel y figura.",
    )
    parser.add_argument(
        "--time-limit-opt",
        type=float,
        default=15.0,
        help="Límite de tiempo en segundos para ALNS geométrico.",
    )
    parser.add_argument(
        "--time-limit-hybrid",
        type=float,
        default=15.0,
        help="Límite de tiempo en segundos para ALNS híbrido.",
    )
    parser.add_argument(
        "--max-stops",
        type=int,
        default=30,
        help="Máximo de clientes por vehículo.",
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
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

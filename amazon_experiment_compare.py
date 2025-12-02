import argparse
import copy
import json
import math
import time as _time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Utilidades de carga de nodos y matrices
# ---------------------------------------------------------


def load_nodes(nodes_csv: Path) -> pd.DataFrame:
    """
    Carga el CSV de nodos generado por amazon_time_oracle.py
    y lo normaliza a un formato estándar con:
    - node_index
    - is_depot
    - order_id (si existe)
    - lat_plot, lon_plot (solo para visualización)
    - delivery_time_dataset (si existe)
    """
    df = pd.read_csv(nodes_csv)
    cols_lower = {c.lower(): c for c in df.columns}

    def has(col_name: str) -> bool:
        return col_name in cols_lower

    def col(col_name: str, default=None):
        return cols_lower.get(col_name, default)

    # --------------------------
    # node_index e is_depot
    # --------------------------
    if has("node_index"):
        node_index_col = col("node_index")
    else:
        # Si no existe, creamos node_index y una columna is_depot básica
        df.insert(0, "node_index", range(len(df)))
        node_index_col = "node_index"
        if "is_depot" not in df.columns:
            is_depot = np.zeros(len(df), dtype=int)
            if has("type"):
                tcol = col("type")
                is_depot |= (df[tcol].astype(str).str.upper() == "DEPOT").astype(int)
            if has("order_id"):
                ocol = col("order_id")
                is_depot |= df[ocol].isna().astype(int)
            if is_depot.sum() == 0:
                is_depot[0] = 1
            df["is_depot"] = is_depot

    if has("is_depot"):
        is_depot_col = col("is_depot")
    else:
        is_depot_col = "is_depot"
        df[is_depot_col] = 0
        df.loc[0, is_depot_col] = 1

    # --------------------------
    # order_id (si existe)
    # --------------------------
    order_col = None
    for cand in ["order_id", "orderid", "order_id_str"]:
        if has(cand):
            order_col = col(cand)
            break
    if order_col is None and "Order_ID" in df.columns:
        order_col = "Order_ID"
        df["order_id"] = df[order_col].astype(str)
        order_col = "order_id"

    # --------------------------
    # Coordenadas (store/drop)
    # --------------------------
    store_lat_col = col("store_lat")
    store_lon_col = col("store_lon")
    drop_lat_col = col("drop_lat")
    drop_lon_col = col("drop_lon")

    if store_lat_col is None and has("lat"):
        store_lat_col = col("lat")
        store_lon_col = col("lon")
    if drop_lat_col is None and has("lat"):
        drop_lat_col = col("lat")
        drop_lon_col = col("lon")

    n = len(df)
    lat_plot = np.zeros(n)
    lon_plot = np.zeros(n)

    for i, row in df.iterrows():
        is_dep = bool(row[is_depot_col])
        if is_dep:
            lat = None
            lon = None
            if store_lat_col is not None:
                lat = row[store_lat_col]
                lon = row[store_lon_col]
            if (lat is None or pd.isna(lat)) and drop_lat_col is not None:
                lat = row[drop_lat_col]
                lon = row[drop_lon_col]
        else:
            lat = None
            lon = None
            if drop_lat_col is not None:
                lat = row[drop_lat_col]
                lon = row[drop_lon_col]
            if (lat is None or pd.isna(lat)) and store_lat_col is not None:
                lat = row[store_lat_col]
                lon = row[store_lon_col]
        lat_plot[i] = float(lat)
        lon_plot[i] = float(lon)

    df["lat_plot"] = lat_plot
    df["lon_plot"] = lon_plot

    # --------------------------
    # delivery_time_dataset
    # --------------------------
    if not has("delivery_time_dataset"):
        if "Delivery_Time" in df.columns:
            df["delivery_time_dataset"] = df["Delivery_Time"]
        else:
            df["delivery_time_dataset"] = np.nan

    # Normalizar nombres importantes
    df.rename(
        columns={
            node_index_col: "node_index",
            is_depot_col: "is_depot",
        },
        inplace=True,
    )
    if order_col is not None and order_col != "order_id":
        df.rename(columns={order_col: "order_id"}, inplace=True)

    # Ordenar por node_index y forzar consecutivos 0..n-1
    df = df.sort_values("node_index").reset_index(drop=True)
    df["node_index"] = np.arange(len(df))
    return df


def load_time_matrix_np(matrix_csv: Path):
    """
    Carga la matriz de tiempos M desde CSV y devuelve:
    - M: numpy.ndarray (N x N)
    - labels: [0, 1, ..., N-1]  (ignoramos los nombres de filas/columnas del CSV)
    Esto evita el error de KeyError por desajuste de etiquetas.
    """
    df_M = pd.read_csv(matrix_csv, index_col=0)
    M = df_M.to_numpy(dtype=float)
    n = M.shape[0]
    labels = list(range(n))
    return M, labels


# ---------------------------------------------------------
# Métricas geométricas y matrices de distancia
# ---------------------------------------------------------


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def build_distance_matrix(nodes_df: pd.DataFrame) -> np.ndarray:
    lat = nodes_df["lat_plot"].to_numpy()
    lon = nodes_df["lon_plot"].to_numpy()
    n = len(nodes_df)
    dist = np.zeros((n, n), dtype=float)
    for i in range(n):
        dist[i, :] = haversine_km(lat[i], lon[i], lat, lon)
    return dist


# ---------------------------------------------------------
# Representación de rutas y evaluación
# ---------------------------------------------------------


def compute_route_distance(route, dist_mat):
    d = 0.0
    for i in range(len(route) - 1):
        d += dist_mat[route[i], route[i + 1]]
    return d


def compute_route_time(route, time_mat):
    if time_mat is None:
        return 0.0
    t = 0.0
    for i in range(len(route) - 1):
        t += time_mat[route[i], route[i + 1]]
    return t


def evaluate_routes(routes, dist_mat, time_mat=None):
    """
    Devuelve:
    - num_vehicles: cantidad de rutas con al menos un cliente
    - total_distance_km
    - total_time (si time_mat is not None)
    """
    non_trivial_routes = [r for r in routes if len(r) > 2]
    num_vehicles = len(non_trivial_routes)
    total_dist = 0.0
    total_time = 0.0
    for r in non_trivial_routes:
        total_dist += compute_route_distance(r, dist_mat)
        if time_mat is not None:
            total_time += compute_route_time(r, time_mat)
    return num_vehicles, total_dist, total_time


def scalar_cost(num_vehicles, total_dist, total_time, w_veh=1e6, w_dist=1e3, w_time=1.0):
    """
    Costo escalar para Simulated Annealing.
    Jerarquía aproximada:
    1) vehículos (peso enorme)
    2) distancia (peso grande)
    3) tiempo (peso normal)
    """
    return w_veh * num_vehicles + w_dist * total_dist + w_time * total_time


# ---------------------------------------------------------
# Construcción de soluciones iniciales y movimientos
# ---------------------------------------------------------


def build_initial_routes_nn(dist_mat, max_stops, rng):
    """
    Construye rutas iniciales tipo VRP con Nearest Neighbor:
      - Depósito = nodo 0.
      - Cada vehículo visita como máx. max_stops clientes.
    """
    n = dist_mat.shape[0]
    customers = list(range(1, n))  # nodos 1..N-1 son clientes
    routes = []
    while customers:
        route = [0]
        while customers and (len(route) - 1) < max_stops:
            current = route[-1]
            best_c = None
            best_d = float("inf")
            for c in customers:
                d = dist_mat[current, c]
                if d < best_d:
                    best_d = d
                    best_c = c
            route.append(best_c)
            customers.remove(best_c)
        route.append(0)
        routes.append(route)
    return routes


def two_opt_single_route(route, dist_mat):
    """
    2-opt determinista (best-improvement) sobre una sola ruta.
    La ruta incluye depósito al inicio y final.
    """
    best_route = route
    best_delta = 0.0
    improved = True
    n = len(route)
    while improved:
        improved = False
        for i in range(1, n - 2):
            for k in range(i + 1, n - 1):
                a, b = route[i - 1], route[i]
                c, d = route[k], route[k + 1]
                old = dist_mat[a, b] + dist_mat[c, d]
                new = dist_mat[a, c] + dist_mat[b, d]
                delta = new - old
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_route = route[:i] + route[i : k + 1][::-1] + route[k + 1 :]
                    improved = True
        route = best_route
    return best_route


def relocate_move(routes, dist_mat, max_stops, rng):
    """
    Movimiento de reubicación (Relocate):
    - Toma un cliente de una ruta
    - Lo inserta en otra ruta (o la misma) mientras no se supere max_stops
    """
    customer_positions = []
    for r_idx, r in enumerate(routes):
        for pos in range(1, len(r) - 1):
            customer_positions.append((r_idx, pos))

    if not customer_positions:
        return routes

    from_r_idx, from_pos = rng.choice(customer_positions)
    node = routes[from_r_idx][from_pos]

    candidate_routes = list(range(len(routes)))
    rng.shuffle(candidate_routes)

    for to_r_idx in candidate_routes:
        r = routes[to_r_idx]
        cust_count = len(r) - 2
        if to_r_idx != from_r_idx and cust_count >= max_stops:
            continue

        for insert_pos in range(1, len(r)):  # antes del depósito final
            new_routes = copy.deepcopy(routes)
            removed = new_routes[from_r_idx].pop(from_pos)
            assert removed == node
            if from_r_idx == to_r_idx and from_pos < insert_pos:
                insert_pos -= 1
            new_routes[to_r_idx].insert(insert_pos, node)
            return new_routes

    return routes


# ---------------------------------------------------------
# ALNS simplificado con SA
# ---------------------------------------------------------


def alns_vrp(
    dist_mat,
    time_mat,
    max_stops,
    iters=2000,
    time_limit_s=15.0,
    seed=0,
    w_veh=1e6,
    w_dist=1e3,
    w_time=1.0,
    start_routes=None,
):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    import random as _rnd

    _rnd.seed(seed)

    if start_routes is None:
        routes = build_initial_routes_nn(dist_mat, max_stops, rng)
    else:
        routes = [list(r) for r in start_routes]

    nveh, dist_tot, time_tot = evaluate_routes(routes, dist_mat, time_mat)
    best_routes = [list(r) for r in routes]
    best_tuple = (nveh, dist_tot, time_tot)
    best_scalar = scalar_cost(nveh, dist_tot, time_tot, w_veh, w_dist, w_time)

    current_routes = [list(r) for r in routes]
    current_tuple = best_tuple
    current_scalar = best_scalar

    T0 = 1.0
    T_min = 1e-3
    alpha = 0.995

    t_start = _time.time()
    it = 0
    while it < iters and (_time.time() - t_start) < time_limit_s:
        it += 1
        op = "relocate" if rng.random() < 0.6 else "two_opt"
        cand_routes = copy.deepcopy(current_routes)

        if op == "relocate":
            cand_routes = relocate_move(cand_routes, dist_mat, max_stops, rng)
        else:
            non_triv = [idx for idx, r in enumerate(cand_routes) if len(r) > 2]
            if non_triv:
                r_idx = rng.choice(non_triv)
                cand_routes[r_idx] = two_opt_single_route(cand_routes[r_idx], dist_mat)

        nveh_c, dist_c, time_c = evaluate_routes(cand_routes, dist_mat, time_mat)
        cand_tuple = (nveh_c, dist_c, time_c)
        cand_scalar = scalar_cost(nveh_c, dist_c, time_c, w_veh, w_dist, w_time)

        T = max(T_min, T0 * (alpha**it))

        accept = False
        if cand_scalar < current_scalar - 1e-9:
            accept = True
        else:
            delta = cand_scalar - current_scalar
            p = math.exp(-delta / max(T, 1e-9))
            if rng.random() < p:
                accept = True

        if accept:
            current_routes = cand_routes
            current_tuple = cand_tuple
            current_scalar = cand_scalar

        if cand_tuple < best_tuple:
            best_routes = cand_routes
            best_tuple = cand_tuple
            best_scalar = cand_scalar

    return best_routes, best_tuple


# ---------------------------------------------------------
# Rutas baseline (real)
# ---------------------------------------------------------


def build_baseline_routes(nodes_df: pd.DataFrame):
    """
    Baseline: cada cliente es atendido por un vehículo (ruta 0 -> i -> 0).
    """
    customers = [idx for idx in nodes_df["node_index"] if idx != 0]
    routes = []
    for c in customers:
        routes.append([0, int(c), 0])
    return routes


# ---------------------------------------------------------
# Plot de las 3 soluciones con jitter y colores por ruta
# ---------------------------------------------------------


def plot_three_solutions(nodes_df, routes_real, routes_opt, routes_hyb, out_path_png: Path):
    """
    Dibuja las 3 soluciones (real, óptima, híbrida) en subplots separados.
    Cada ruta dentro de un subplot tiene un color distinto (paleta tab20).
    El jitter sólo afecta la visualización (no los cálculos).
    """
    lat = nodes_df["lat_plot"].to_numpy()
    lon = nodes_df["lon_plot"].to_numpy()
    n = len(nodes_df)

    # Centro aproximado para "flatten" lon/lat
    lat_center = lat.mean()
    lon_center = lon.mean()
    x_base = (lon - lon_center) * math.cos(math.radians(lat_center))
    y_base = (lat - lat_center)

    # Jitter sólo visual
    rng = np.random.default_rng(42)
    jitter_scale = 0.02  # un poco más grande para separar mejor las rutas
    jx = rng.normal(scale=jitter_scale, size=n)
    jy = rng.normal(scale=jitter_scale, size=n)

    x = x_base + jx
    y = y_base + jy

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    titles = ["Real (baseline)", "Óptimo geométrico", "Híbrido (ML)"]
    routes_list = [routes_real, routes_opt, routes_hyb]

    for ax, title, routes in zip(axes, titles, routes_list):
        ax.scatter(x[1:], y[1:], s=20, alpha=0.8, label="Clientes")
        ax.scatter(x[0], y[0], marker="s", s=80, label="Depósito")

        if routes:
            cmap = plt.cm.get_cmap("tab20")
            n_routes = max(1, len(routes))
            for r_idx, r in enumerate(routes):
                color = cmap(r_idx / n_routes)
                for i in range(len(r) - 1):
                    a, b = r[i], r[i + 1]
                    ax.plot([x[a], x[b]], [y[a], y[b]],
                            linewidth=1.3, alpha=0.9, color=color)

        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path_png, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------
# Experimento principal
# ---------------------------------------------------------


def run_experiment(
    amazon_csv: Path,
    nodes_csv: Path,
    matrix_csv: Path,
    out_dir: Path,
    time_limit_opt: float = 15.0,
    time_limit_hybrid: float = 15.0,
    max_stops: int = 30,
    iters: int = 4000,
    seed: int = 0,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Leyendo amazon_csv desde: {amazon_csv}")
    df_amazon = pd.read_csv(amazon_csv)  # por si luego quieres análisis extra

    print(f"[EXP] Leyendo nodos desde: {nodes_csv}")
    nodes_df = load_nodes(nodes_csv)

    print(f"[EXP] Leyendo matriz de tiempos desde: {matrix_csv}")
    M_time, labels_time = load_time_matrix_np(matrix_csv)

    n_nodes = len(nodes_df)
    if M_time.shape[0] != n_nodes:
        print(
            f"[WARN] Matriz de tiempos {M_time.shape} no coincide con nodos {n_nodes}. "
            f"Ajustando al mínimo común."
        )
        n = min(M_time.shape[0], n_nodes)
        M_time = M_time[:n, :n]
        nodes_df = nodes_df.iloc[:n].reset_index(drop=True)

    dist_mat = build_distance_matrix(nodes_df)

    # ---------------- Baseline real ----------------
    routes_real = build_baseline_routes(nodes_df)
    num_customers = sum(len(r) - 2 for r in routes_real)

    nveh_real, dist_real_km, time_real_M = evaluate_routes(routes_real, dist_mat, M_time)

    if "delivery_time_dataset" in nodes_df.columns:
        time_real_dataset = nodes_df.loc[
            nodes_df["node_index"] != 0, "delivery_time_dataset"
        ].sum()
    else:
        time_real_dataset = float("nan")

    avg_dist_real = dist_real_km / num_customers if num_customers > 0 else float("nan")
    avg_time_real_dataset = (
        time_real_dataset / num_customers if num_customers > 0 else float("nan")
    )
    avg_time_real_M = time_real_M / num_customers if num_customers > 0 else float("nan")

    print(
        f"[EXP] Baseline real: {num_customers} pedidos, "
        f"num_vehicles_real={nveh_real}, "
        f"total_distance_real_km={dist_real_km:.3f}, "
        f"total_time_real_dataset={time_real_dataset:.2f}, "
        f"total_time_real_M={time_real_M:.2f}"
    )

    # ---------------- Óptimo geométrico ----------------
    print(f"[EXP] Buscando ruta óptima geométrica (time_limit_opt={time_limit_opt:.1f}s)...")
    t0 = _time.time()
    routes_opt, (nveh_opt, dist_opt_km, time_opt_M) = alns_vrp(
        dist_mat=dist_mat,
        time_mat=M_time,  # medimos time_M, pero el costo ignora tiempo
        max_stops=max_stops,
        iters=iters,
        time_limit_s=time_limit_opt,
        seed=seed,
        w_veh=1e6,
        w_dist=1.0,  # prioriza distancia
        w_time=0.0,  # ignora tiempo en el costo
        start_routes=None,
    )
    runtime_opt = _time.time() - t0
    avg_dist_opt = dist_opt_km / num_customers if num_customers > 0 else float("nan")
    avg_time_opt_M = time_opt_M / num_customers if num_customers > 0 else float("nan")

    print(
        f"[EXP] Óptimo geométrico: num_vehicles_opt={nveh_opt}, "
        f"dist={dist_opt_km:.3f} km, time_M={time_opt_M:.2f}, runtime={runtime_opt:.2f}s"
    )

    # ---------------- Híbrido (ML + memoria) ----------------
    memory_path = out_dir / "best_hybrid.json"
    best_historical_tuple = None
    start_routes_hybrid = None

    if memory_path.exists():
        try:
            with open(memory_path, "r", encoding="utf-8") as f:
                mem = json.load(f)
            mem_routes = mem.get("routes", [])
            mem_routes = [[int(x) for x in r] for r in mem_routes]
            mem_tuple = tuple(mem.get("cost_tuple", []))
            if len(mem_tuple) == 3:
                best_historical_tuple = mem_tuple
                start_routes_hybrid = mem_routes
                print(
                    "[EXP] Usando ruta híbrida guardada como punto de partida "
                    f"(num_veh={mem_tuple[0]}, dist={mem_tuple[1]:.3f}, time_M={mem_tuple[2]:.2f})"
                )
        except Exception as e:
            print(f"[WARN] No se pudo leer memoria híbrida previa: {e}")

    if start_routes_hybrid is None:
        start_routes_hybrid = routes_opt

    print(
        f"[EXP] Buscando ruta híbrida (time_limit_hybrid={time_limit_hybrid:.1f}s) "
        f"con jerarquía (vehículos, distancia, tiempo)..."
    )
    t0 = _time.time()
    routes_hyb, (nveh_hyb, dist_hyb_km, time_hyb_M) = alns_vrp(
        dist_mat=dist_mat,
        time_mat=M_time,
        max_stops=max_stops,
        iters=iters,
        time_limit_s=time_limit_hybrid,
        seed=seed,
        w_veh=1e6,
        w_dist=100.0,  # fuerte peso a distancia
        w_time=1.0,  # luego tiempo
        start_routes=start_routes_hybrid,
    )
    runtime_hyb = _time.time() - t0
    avg_dist_hyb = dist_hyb_km / num_customers if num_customers > 0 else float("nan")
    avg_time_hyb_M = time_hyb_M / num_customers if num_customers > 0 else float("nan")

    print(
        f"[EXP] Híbrido: num_vehicles_hybrid={nveh_hyb}, "
        f"dist={dist_hyb_km:.3f} km, time_M={time_hyb_M:.2f}, runtime={runtime_hyb:.2f}s"
    )

    def tuple_better(a, b):
        if b is None:
            return True
        return a < b

    current_tuple = (nveh_hyb, dist_hyb_km, time_hyb_M)
    if tuple_better(current_tuple, best_historical_tuple):
        with open(memory_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "routes": routes_hyb,
                    "cost_tuple": current_tuple,
                    "meta": {
                        "max_stops": max_stops,
                        "iters": iters,
                        "time_limit_hybrid": time_limit_hybrid,
                    },
                },
                f,
                indent=2,
            )
        print("[EXP] Nueva ruta híbrida mejora la memoria previa. Guardada.")
    else:
        print("[EXP] Ruta híbrida no mejora la memoria vigente.")

    # ---------------- Excel de comparación (.xlsx) ----------------
    summary = pd.DataFrame(
        [
            {
                "num_customers": num_customers,
                "max_stops": max_stops,
                # Real
                "num_vehicles_real": nveh_real,
                "total_distance_real_km": dist_real_km,
                "total_time_real_dataset": time_real_dataset,
                "total_time_real_M": time_real_M,
                "avg_distance_real_km": avg_dist_real,
                "avg_time_real_dataset": avg_time_real_dataset,
                "avg_time_real_M": avg_time_real_M,
                # Óptimo geométrico
                "num_vehicles_opt": nveh_opt,
                "total_distance_opt_km": dist_opt_km,
                "total_time_opt_M": time_opt_M,
                "avg_distance_opt_km": avg_dist_opt,
                "avg_time_opt_M": avg_time_opt_M,
                "runtime_opt_s": runtime_opt,
                # Híbrido
                "num_vehicles_hybrid": nveh_hyb,
                "total_distance_hybrid_km": dist_hyb_km,
                "total_time_hybrid_M": time_hyb_M,
                "avg_distance_hybrid_km": avg_dist_hyb,
                "avg_time_hybrid_M": avg_time_hyb_M,
                "runtime_hybrid_s": runtime_hyb,
            }
        ]
    )

    excel_path = out_dir / "amazon_route_comparison.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary.to_excel(writer, index=False, sheet_name="summary")
    print(f"[EXP] Resumen guardado en: {excel_path}")

    # ---------------- Figura con las 3 soluciones ----------------
    fig_path = out_dir / "amazon_routes_three_solutions.png"
    plot_three_solutions(nodes_df, routes_real, routes_opt, routes_hyb, fig_path)
    print(f"[EXP] Figura con las 3 soluciones guardada en: {fig_path}")
    print("[EXP] Listo ✅")


# ---------------------------------------------------------
# main
# ---------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Comparar rutas real, óptima geométrica e híbrida (ML) para Amazon."
    )
    parser.add_argument(
        "--amazon-csv",
        type=str,
        required=True,
        help="Ruta al CSV completo de amazon_delivery.csv",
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
        help="CSV de matriz de tiempos generado por amazon_time_oracle.py",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directorio de salida para resumen y figuras",
    )
    parser.add_argument(
        "--time-limit-opt",
        type=float,
        default=15.0,
        help="Tiempo límite (s) para la búsqueda óptima geométrica",
    )
    parser.add_argument(
        "--time-limit-hybrid",
        type=float,
        default=15.0,
        help="Tiempo límite (s) para la búsqueda híbrida",
    )
    parser.add_argument(
        "--max-stops",
        type=int,
        default=30,
        help="Máximo de clientes por vehículo",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=4000,
        help="Máximo de iteraciones de ALNS",
    )
    parser.add_argument("--seed", type=int, default=0, help="Semilla aleatoria")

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

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import math
import random
import time
import json
import datetime

import numpy as np
import matplotlib.pyplot as plt  # para las figuras


# =========================
#  Estructuras de datos
# =========================

@dataclass
class Customer:
    cust_no: int
    x: float
    y: float
    demand: float
    ready_time: float
    due_date: float
    service_time: float


@dataclass
class SolomonInstance:
    name: str
    num_vehicles: int
    capacity: float
    customers: List[Customer]


# =========================
#  Parser de instancias Solomon
# =========================

def parse_solomon_instance(path) -> SolomonInstance:
    """
    Parsea una instancia clásica de Solomon (C101, R101, etc.).
    Formato estándar: sección VEHICLE, luego sección CUSTOMER.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [line.rstrip("\n") for line in f]

    if not lines:
        raise ValueError(f"Archivo vacío: {path}")

    # Nombre de la instancia = primera línea (ej. "C101")
    name = lines[0].strip()

    # 1) Sección VEHICLE
    vehicle_idx = None
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("VEHICLE"):
            vehicle_idx = i
            break

    if vehicle_idx is None:
        raise ValueError(f"No se encontró la sección VEHICLE en {path}")

    # La línea con NUMBER / CAPACITY suele estar 2 líneas más abajo
    veh_line_idx = vehicle_idx + 2
    if veh_line_idx >= len(lines):
        raise ValueError(f"Formato VEHICLE inesperado en {path}")
    veh_line = lines[veh_line_idx].split()
    if len(veh_line) < 2:
        raise ValueError(f"No se pudo leer NUMBER/CAPACITY en {path}")

    num_vehicles = int(veh_line[0])
    capacity = float(veh_line[1])

    # 2) Sección CUSTOMER
    customer_idx = None
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("CUSTOMER"):
            customer_idx = i
            break

    if customer_idx is None:
        raise ValueError(f"No se encontró la sección CUSTOMER en {path}")

    header_idx = customer_idx + 1
    data_start = header_idx + 1

    customers: List[Customer] = []

    for line in lines[data_start:]:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 7:
            continue

        cust_no = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        demand = float(parts[3])
        ready_time = float(parts[4])
        due_date = float(parts[5])
        service_time = float(parts[6])

        customers.append(
            Customer(
                cust_no=cust_no,
                x=x,
                y=y,
                demand=demand,
                ready_time=ready_time,
                due_date=due_date,
                service_time=service_time,
            )
        )

    if not customers:
        raise ValueError(f"No se leyeron clientes en {path}")

    # 3) Localizar depósito y reordenar customers para que quede en índice 0 (sin WARN)
    depot_idx = None
    for i, c in enumerate(customers):
        if c.cust_no == 0:
            depot_idx = i
            break

    # Si no hay cliente 0 explícito, usamos el primero con demanda 0 como depósito
    if depot_idx is None:
        for i, c in enumerate(customers):
            if c.demand == 0:
                depot_idx = i
                break

    if depot_idx is None:
        raise ValueError(f"No se encontró depósito (cliente 0 o demanda 0) en {path}")

    if depot_idx != 0:
        depot = customers[depot_idx]
        others = customers[:depot_idx] + customers[depot_idx + 1 :]
        customers = [depot] + others

    return SolomonInstance(
        name=name,
        num_vehicles=num_vehicles,
        capacity=capacity,
        customers=customers,
    )


# =========================
#  Utilidades geométricas
# =========================

def build_distance_matrix(instance: SolomonInstance) -> np.ndarray:
    n = len(instance.customers)
    xs = np.array([c.x for c in instance.customers], dtype=float)
    ys = np.array([c.y for c in instance.customers], dtype=float)
    dx = xs.reshape((n, 1)) - xs.reshape((1, n))
    dy = ys.reshape((n, 1)) - ys.reshape((1, n))
    return np.sqrt(dx * dx + dy * dy)


def route_distance(route, dist_mat: np.ndarray) -> float:
    """
    Distancia de una ruta simple (sin incluir el nodo 0 dentro de la lista).
    Recorre: 0 -> r[0] -> ... -> r[-1] -> 0
    """
    if not route:
        return 0.0
    d = 0.0
    prev = 0
    for node in route:
        d += dist_mat[prev, node]
        prev = node
    d += dist_mat[prev, 0]
    return float(d)


def compute_solution_distance(routes, dist_mat: np.ndarray) -> float:
    return float(sum(route_distance(r, dist_mat) for r in routes))


def compute_time_capacity_violations(
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    routes,
) -> Tuple[float, float]:
    """
    Calcula violaciones de capacidad y ventana de tiempo.
    Capacidad: suma del exceso por ruta.
    Tiempo: suma del retraso (t - due_date) cuando se llega tarde.
    """
    capacity = instance.capacity
    customers = instance.customers

    demands = np.array([c.demand for c in customers], dtype=float)
    ready = np.array([c.ready_time for c in customers], dtype=float)
    due = np.array([c.due_date for c in customers], dtype=float)
    service = np.array([c.service_time for c in customers], dtype=float)

    total_cap_violation = 0.0
    total_time_violation = 0.0

    for route in routes:
        if not route:
            continue
        load = 0.0
        t = 0.0
        prev = 0
        for node in route:
            load += demands[node]
            travel = dist_mat[prev, node]
            t += travel
            if t < ready[node]:
                t = ready[node]
            if t > due[node]:
                total_time_violation += t - due[node]
            t += service[node]
            prev = node

        # regreso al depósito
        travel = dist_mat[prev, 0]
        t += travel

        if load > capacity:
            total_cap_violation += (load - capacity)

    return float(total_cap_violation), float(total_time_violation)


def _orientation(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(p1, p2, p3, p4) -> bool:
    (x1, y1) = p1
    (x2, y2) = p2
    (x3, y3) = p3
    (x4, y4) = p4

    o1 = _orientation(x1, y1, x2, y2, x3, y3)
    o2 = _orientation(x1, y1, x2, y2, x4, y4)
    o3 = _orientation(x3, y3, x4, y4, x1, y1)
    o4 = _orientation(x3, y3, x4, y4, x2, y2)

    # Colineales: ignoramos como "cruce" (solo se tocan en línea)
    if o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0:
        return False

    return (o1 * o2 < 0) and (o3 * o4 < 0)


def count_crossings(instance: SolomonInstance, routes) -> int:
    """
    Cuenta cruces de aristas en todas las rutas, incluyendo aristas que
    salen del depósito (0) y vuelven al depósito.
    """
    customers = instance.customers
    xs = [c.x for c in customers]
    ys = [c.y for c in customers]

    edges = []
    for route in routes:
        if not route:
            continue
        prev = 0
        for node in route:
            edges.append((prev, node))
            prev = node
        edges.append((prev, 0))

    n_edges = len(edges)
    crossings = 0

    for i in range(n_edges):
        a, b = edges[i]
        p1 = (xs[a], ys[a])
        p2 = (xs[b], ys[b])
        for j in range(i + 1, n_edges):
            c, d = edges[j]
            # Si comparten nodo, no lo consideramos cruce
            if len({a, b, c, d}) < 4:
                continue
            p3 = (xs[c], ys[c])
            p4 = (xs[d], ys[d])
            if _segments_intersect(p1, p2, p3, p4):
                crossings += 1

    return crossings


def count_nested_routes(instance: SolomonInstance, routes) -> int:
    """
    Cuenta pares de rutas donde la caja mínima (bounding box) de una
    está completamente dentro de la otra (aproximación de "ruta anidada").
    """
    customers = instance.customers
    xs = [c.x for c in customers]
    ys = [c.y for c in customers]

    boxes = []
    for route in routes:
        if not route:
            boxes.append(None)
            continue
        rx = [xs[i] for i in route]
        ry = [ys[i] for i in route]
        boxes.append((min(rx), max(rx), min(ry), max(ry)))

    nested_pairs = 0
    for i in range(len(routes)):
        if boxes[i] is None:
            continue
        minx_i, maxx_i, miny_i, maxy_i = boxes[i]
        for j in range(i + 1, len(routes)):
            if boxes[j] is None:
                continue
            minx_j, maxx_j, miny_j, maxy_j = boxes[j]

            inside_i_in_j = (
                minx_j < minx_i < maxx_j
                and minx_j < maxx_i < maxx_j
                and miny_j < miny_i < maxy_j
                and miny_j < maxy_i < maxy_j
            )
            inside_j_in_i = (
                minx_i < minx_j < maxx_i
                and minx_i < maxx_j < maxx_i
                and miny_i < miny_j < maxy_i
                and miny_i < maxy_j < maxy_i
            )

            if inside_i_in_j or inside_j_in_i:
                nested_pairs += 1

    return nested_pairs


# =========================
#  Evaluación de soluciones
# =========================

def evaluate_solution(
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    routes,
    cross_penalty: float,
    nested_penalty: float,
    route_penalty: float,
) -> dict:
    """
    Calcula todas las métricas y el objetivo jerárquico:
    1) #vehículos (num_routes * route_penalty)
    2) distancia total
    3) violaciones capacidad / tiempo
    4) cruces y rutas anidadas
    """
    routes = [r for r in routes if r]  # eliminar rutas vacías
    num_routes = len(routes)
    total_distance = compute_solution_distance(routes, dist_mat)
    cap_violation, time_violation = compute_time_capacity_violations(
        instance, dist_mat, routes
    )
    num_cross = count_crossings(instance, routes)
    num_nested = count_nested_routes(instance, routes)

    # Penalizaciones fuertes para violaciones duras
    BIG_CAP = 100000.0
    BIG_TIME = 1000.0

    objective = (
        num_routes * route_penalty
        + total_distance
        + BIG_CAP * cap_violation
        + BIG_TIME * time_violation
        + cross_penalty * num_cross
        + nested_penalty * num_nested
    )

    num_customers = sum(len(r) for r in routes)

    return {
        "num_routes": num_routes,
        "total_distance": float(total_distance),
        "capacity_violation": float(cap_violation),
        "time_violation": float(time_violation),
        "num_crossings": int(num_cross),
        "num_nested_pairs": int(num_nested),
        "objective": float(objective),
        "num_customers": int(num_customers),
    }


# =========================
#  Heurística inicial
# =========================

def initial_solution_greedy(
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    seed: int = 0,
) -> list:
    """
    Construye una solución inicial simple:
    - Reparte clientes aleatoriamente.
    - Va insertando en la posición final de la ruta que menos aumenta la distancia,
      respetando capacidad.
    """
    rng = random.Random(seed)
    n = len(instance.customers)
    capacity = instance.capacity
    demands = [c.demand for c in instance.customers]

    customers = list(range(1, n))  # 0 es depósito
    rng.shuffle(customers)

    routes = []

    for cust in customers:
        best_route_idx = None
        best_extra = math.inf

        for k, route in enumerate(routes):
            load = sum(demands[i] for i in route) + demands[cust]
            if load > capacity:
                continue
            prev = route[-1] if route else 0
            extra = (
                dist_mat[prev, cust]
                + dist_mat[cust, 0]
                - dist_mat[prev, 0]
            )
            if extra < best_extra:
                best_extra = extra
                best_route_idx = k

        if best_route_idx is None:
            routes.append([cust])
        else:
            routes[best_route_idx].append(cust)

    return routes


# =========================
#  2-OPT en una ruta
# =========================

def two_opt_route(route, dist_mat: np.ndarray) -> list:
    """
    Aplica 2-opt en una ruta sencilla.
    """
    if len(route) < 4:
        return route[:]

    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                a = best[i - 1] if i > 0 else 0
                b = best[i]
                c = best[j]
                d = best[j + 1] if j + 1 < len(best) else 0

                before = dist_mat[a, b] + dist_mat[c, d]
                after = dist_mat[a, c] + dist_mat[b, d]

                if after + 1e-9 < before:
                    best[i : j + 1] = reversed(best[i : j + 1])
                    improved = True
                    break
            if improved:
                break
    return best


# =========================
#  Operadores ALNS básicos
# =========================

def random_removal(routes, k: int, rng: random.Random):
    """
    Elimina k clientes al azar de la solución (no borra el depósito).
    Devuelve rutas resultantes y lista de clientes removidos.
    """
    routes = [r[:] for r in routes]
    all_positions = []
    for ri, r in enumerate(routes):
        for pos in range(len(r)):
            all_positions.append((ri, pos))

    if not all_positions:
        return routes, []

    k = min(k, len(all_positions))
    rng.shuffle(all_positions)
    # Borramos de atrás hacia adelante por ruta para no romper índices
    to_remove = sorted(all_positions[:k], key=lambda x: (x[0], -x[1]))

    removed_customers = []
    for ri, pos in to_remove:
        removed_customers.append(routes[ri][pos])
        del routes[ri][pos]

    routes = [r for r in routes if r]
    return routes, removed_customers


def greedy_insert(
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    routes,
    removed_customers,
    route_penalty: float,
    rng: random.Random,
):
    """
    Reinserta clientes en la mejor posición (mínimo aumento de distancia),
    con posibilidad de crear nuevas rutas penalizadas por route_penalty.
    """
    capacity = instance.capacity
    demands = [c.demand for c in instance.customers]

    routes = [r[:] for r in routes]
    customers_order = removed_customers[:]
    rng.shuffle(customers_order)

    for cust in customers_order:
        best_cost = math.inf
        best_route_idx = None
        best_pos = None

        # Insertar en rutas existentes
        for k, route in enumerate(routes):
            current_load = sum(demands[i] for i in route)
            if current_load + demands[cust] > capacity:
                continue

            for pos in range(len(route) + 1):
                left = route[pos - 1] if pos > 0 else 0
                right = route[pos] if pos < len(route) else 0
                extra = (
                    dist_mat[left, cust]
                    + dist_mat[cust, right]
                    - dist_mat[left, right]
                )
                if extra < best_cost:
                    best_cost = extra
                    best_route_idx = k
                    best_pos = pos

        # Opción: crear ruta nueva (penalizada)
        extra_new_route = route_penalty + 2 * dist_mat[0, cust]
        if extra_new_route < best_cost:
            routes.append([cust])
        else:
            if best_route_idx is None:
                routes.append([cust])
            else:
                routes[best_route_idx].insert(best_pos, cust)

    return routes


# =========================
#  ALNS principal
# =========================

def alns_solve(
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    alns_iters: int,
    time_limit_s: float,
    cross_penalty: float,
    nested_penalty: float,
    route_penalty: float,
    seed: int,
    init_routes=None,
) -> Tuple[list, dict]:
    """
    ALNS sencillo con:
    - random_removal + greedy_insert
    - 2-opt por ruta
    - aceptación tipo simulated annealing
    """
    rng = random.Random(seed)

    if init_routes is None:
        current_routes = initial_solution_greedy(instance, dist_mat, seed)
    else:
        current_routes = [r[:] for r in init_routes]

    best_stats = evaluate_solution(
        instance,
        dist_mat,
        current_routes,
        cross_penalty,
        nested_penalty,
        route_penalty,
    )
    best_routes = [r[:] for r in current_routes]
    current_stats = best_stats.copy()

    n_customers = len(instance.customers) - 1
    max_destroy = max(1, int(0.2 * n_customers))  # destruir hasta 20% de clientes

    t0 = 1.0
    t_min = 0.001

    start_time = time.time()
    for it in range(1, alns_iters + 1):
        if time.time() - start_time > time_limit_s:
            break

        k = rng.randint(1, max_destroy)
        destroyed, removed = random_removal(current_routes, k, rng)
        repaired = greedy_insert(
            instance,
            dist_mat,
            destroyed,
            removed,
            route_penalty,
            rng,
        )

        improved_routes = []
        for r in repaired:
            improved_routes.append(two_opt_route(r, dist_mat))

        cand_stats = evaluate_solution(
            instance,
            dist_mat,
            improved_routes,
            cross_penalty,
            nested_penalty,
            route_penalty,
        )

        cand_cost = cand_stats["objective"]
        curr_cost = current_stats["objective"]
        best_cost = best_stats["objective"]

        # Actualizar mejor global
        if cand_cost + 1e-9 < best_cost:
            best_stats = cand_stats
            best_routes = [r[:] for r in improved_routes]

        # Aceptación (SA simple)
        if cand_cost <= curr_cost:
            current_stats = cand_stats
            current_routes = [r[:] for r in improved_routes]
        else:
            frac = it / max(1, alns_iters)
            T = max(t0 * (1.0 - frac), t_min)
            if T > 0:
                try:
                    accept_prob = math.exp(-(cand_cost - curr_cost) / T)
                except OverflowError:
                    accept_prob = 0.0
                if rng.random() < accept_prob:
                    current_stats = cand_stats
                    current_routes = [r[:] for r in improved_routes]

    return best_routes, best_stats


# =========================
#  Helper: escribir rutas a TXT
# =========================

def write_routes_txt(
    txt_path: Path,
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    routes,
    stats: dict,
) -> None:
    """
    Escribe un archivo de texto legible con las rutas:
    - Encabezado con métricas globales
    - Una línea por ruta: 0 -> ... -> 0, distancia y carga
    """
    routes = [r for r in routes if r]
    demands = [c.demand for c in instance.customers]

    lines = []
    lines.append(f"Instance: {instance.name}")
    lines.append(f"Best objective: {stats.get('objective', 0.0):.3f}")
    lines.append(f"Total distance: {stats.get('total_distance', 0.0):.3f}")
    lines.append(f"Num routes (vehicles used): {stats.get('num_routes', len(routes))}")
    lines.append(f"Capacity: {instance.capacity:.3f}")
    lines.append(
        f"Capacity_violation: {stats.get('capacity_violation', 0.0):.3f}, "
        f"Time_violation: {stats.get('time_violation', 0.0):.3f}"
    )
    lines.append(
        f"Crossings: {stats.get('num_crossings', 0)}, "
        f"Nested_pairs: {stats.get('num_nested_pairs', 0)}"
    )
    lines.append("")
    for ridx, r in enumerate(routes, start=1):
        load = sum(demands[i] for i in r)
        dist = route_distance(r, dist_mat)
        seq = [0] + r + [0]
        seq_str = " -> ".join(str(x) for x in seq)
        lines.append(
            f"Route {ridx} (len={len(r)}, load={load:.1f}, dist={dist:.3f}):"
        )
        lines.append(f"  {seq_str}")
        lines.append("")

    txt_path.write_text("\n".join(lines), encoding="utf-8")


# =========================
#  Simulación y figura VRPTW (todas las rutas)
# =========================

def simulate_solution_for_plot(
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    routes,
):
    """
    Simula TODA la solución para poder graficar:
      - Rutas en el plano
      - Perfil de carga por visita
      - Ventanas de tiempo y tiempos de llegada
    """
    customers = instance.customers
    all_data = []

    for r_idx, route in enumerate(routes):
        if not route:
            continue

        time_now = 0.0
        load = 0.0
        prev = 0

        arrival_times = []
        nodes = []
        loads = []
        visit_positions = []
        visit_idx = 0

        for node in route:
            # Viaje
            time_now += dist_mat[prev, node]
            arrival = time_now

            c = customers[node]
            # Espera si llega antes de la ventana
            if time_now < c.ready_time:
                time_now = c.ready_time

            # Servicio
            time_now += c.service_time
            load += c.demand
            visit_idx += 1

            nodes.append(node)
            arrival_times.append(arrival)
            loads.append(load)
            visit_positions.append(visit_idx)

            prev = node

        total_dist = route_distance(route, dist_mat)

        all_data.append(
            {
                "route_index": r_idx,
                "route": route,
                "total_distance": total_dist,
                "arrival_times": arrival_times,
                "nodes": nodes,
                "loads": loads,
                "visit_positions": visit_positions,
            }
        )

    return all_data


def plot_vrptw_figure(
    instance: SolomonInstance,
    dist_mat: np.ndarray,
    routes,
    out_path: Path,
) -> None:
    """
    Genera una figura con 3 subplots:
      1) Rutas en el plano (todas las rutas).
      2) Perfil de carga vs capacidad.
      3) Ventanas de tiempo + tiempos de llegada (por ruta).
    Guarda la figura en out_path.
    """
    routes = [r for r in routes if r]
    if not routes:
        return

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    customers = instance.customers
    depot = customers[0]

    sim_data = simulate_solution_for_plot(instance, dist_mat, routes)

    fig, axes = plt.subplots(3, 1, figsize=(8, 12))
    ax_map, ax_cap, ax_tw = axes
    cmap = plt.cm.get_cmap("tab20")

    # 1) Rutas en el plano
    for data in sim_data:
        r_idx = data["route_index"]
        r = data["route"]
        color = cmap(r_idx % cmap.N)

        xs = [depot.x] + [customers[i].x for i in r] + [depot.x]
        ys = [depot.y] + [customers[i].y for i in r] + [depot.y]
        ax_map.plot(xs, ys, "-o", color=color, markersize=4, linewidth=1.5,
                    label=f"Ruta {r_idx+1}")

    ax_map.scatter([depot.x], [depot.y], marker="s", s=80,
                   color="black", label="Depósito")
    ax_map.set_title(f"{instance.name}: rutas en el plano")
    ax_map.set_xlabel("X")
    ax_map.set_ylabel("Y")
    ax_map.grid(True, linestyle="--", alpha=0.3)
    ax_map.legend(fontsize=8, ncol=2)

    # 2) Perfil de carga vs capacidad
    ax_cap.set_title("Perfil de carga por ruta (vs capacidad)")
    ax_cap.set_xlabel("Visita dentro de la ruta")
    ax_cap.set_ylabel("Carga acumulada")

    for data in sim_data:
        r_idx = data["route_index"]
        visit_pos = data["visit_positions"]
        loads = data["loads"]
        if not visit_pos:
            continue
        color = cmap(r_idx % cmap.N)
        ax_cap.step(visit_pos, loads, where="post", color=color,
                    label=f"Ruta {r_idx+1}")

    ax_cap.axhline(instance.capacity, color="red", linestyle="--",
                   label=f"Capacidad={instance.capacity:.0f}")
    ax_cap.grid(True, linestyle="--", alpha=0.3)
    ax_cap.legend(fontsize=8, ncol=2)

    # 3) Ventanas de tiempo + tiempos de llegada
    ax_tw.set_title("Ventanas de tiempo y tiempos de llegada")
    ax_tw.set_xlabel("Tiempo")
    ax_tw.set_ylabel("Ruta")

    max_time = 0.0
    for data in sim_data:
        r_idx = data["route_index"]
        nodes = data["nodes"]
        arrivals = data["arrival_times"]
        color = cmap(r_idx % cmap.N)
        y_val = r_idx + 1  # Ruta 1, 2, 3,...

        for node, arr in zip(nodes, arrivals):
            c = customers[node]
            rdy = c.ready_time
            due = c.due_date

            max_time = max(max_time, due, arr)

            # Ventana
            ax_tw.hlines(y_val, rdy, due, colors=color, alpha=0.25)
            # Llegada
            ax_tw.scatter(arr, y_val, color=color, s=12)

    ax_tw.set_yticks(range(1, len(sim_data) + 1))
    ax_tw.set_yticklabels([f"Ruta {i+1}" for i in range(len(sim_data))])
    ax_tw.set_xlim(0, max_time * 1.05 if max_time > 0 else 1.0)
    ax_tw.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[SOL] Figura VRPTW guardada en: {out_path}")


# =========================
#  Wrapper solve_instance
# =========================

def solve_instance(
    instance_path,
    out_dir,
    alns_iters: int = 2000,
    time_limit_s: float = 30.0,
    cross_penalty: float = 50000.0,
    nested_penalty: float = 5000.0,
    route_penalty: float = 5000.0,
    seed: int = 0,
) -> dict:
    """
    Envuelve todo:
    - Parsea instancia
    - Construye matriz de distancias
    - Carga mejor solución previa (si existe)
    - Corre ALNS+2opt
    - Guarda best.json si mejora
    - Guarda también un TXT con las rutas
    - Genera figura VRPTW (rutas, capacidad, ventanas de tiempo) en carpeta aparte
    - Imprime en consola si mejoró o no
    - Devuelve dict con métricas (para el Excel en run_solomon_batch.py)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    instance_path = Path(instance_path)

    instance = parse_solomon_instance(instance_path)
    dist_mat = build_distance_matrix(instance)

    print(f"[SOL] === Resolviendo {instance_path.name} ({instance.name}) ===")

    # Mejor solución previa (para multi-seed)
    best_json_path = out_dir / f"{instance_path.stem}_best.json"
    best_txt_path = out_dir / f"{instance_path.stem}_best_routes.txt"

    # === AQUÍ EL CAMBIO: carpeta separada para figuras VRPTW ===
    fig_dir = out_dir / "vrptw_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"{instance_path.stem}_vrptw.png"

    loaded_routes = None
    loaded_obj = math.inf

    if best_json_path.exists():
        try:
            data = json.loads(best_json_path.read_text())
            routes = data.get("routes")
            if isinstance(routes, list):
                stats_loaded = evaluate_solution(
                    instance,
                    dist_mat,
                    routes,
                    cross_penalty,
                    nested_penalty,
                    route_penalty,
                )
                loaded_routes = routes
                loaded_obj = stats_loaded["objective"]
                print(
                    f"[SOL] {instance.name}: best previo encontrado, "
                    f"obj={loaded_obj:.3f}, num_routes={stats_loaded['num_routes']}"
                )
        except Exception as e:
            print(
                f"[SOL] {instance.name}: error leyendo best previo "
                f"({best_json_path.name}): {e}. Se parte desde cero."
            )
            loaded_routes = None
            loaded_obj = math.inf
    else:
        print(f"[SOL] {instance.name}: sin best previo, se parte desde cero.")

    # Solución inicial greedy
    init_routes = initial_solution_greedy(instance, dist_mat, seed)
    initial_stats = evaluate_solution(
        instance,
        dist_mat,
        init_routes,
        cross_penalty,
        nested_penalty,
        route_penalty,
    )

    print(
        f"[SOL] {instance.name}: solución inicial -> "
        f"obj={initial_stats['objective']:.3f}, "
        f"dist={initial_stats['total_distance']:.3f}, "
        f"routes={initial_stats['num_routes']}"
    )

    # Si la solución guardada es mejor, partir desde ahí
    if loaded_routes is not None and loaded_obj + 1e-9 < initial_stats["objective"]:
        print(
            f"[SOL] {instance.name}: se usa best previo como inicial "
            f"(obj={loaded_obj:.3f} < {initial_stats['objective']:.3f})"
        )
        init_routes = loaded_routes
        initial_stats = evaluate_solution(
            instance,
            dist_mat,
            init_routes,
            cross_penalty,
            nested_penalty,
            route_penalty,
        )

    start_time = time.time()
    best_routes, best_stats = alns_solve(
        instance,
        dist_mat,
        alns_iters=alns_iters,
        time_limit_s=time_limit_s,
        cross_penalty=cross_penalty,
        nested_penalty=nested_penalty,
        route_penalty=route_penalty,
        seed=seed,
        init_routes=init_routes,
    )
    runtime = time.time() - start_time

    final_stats = evaluate_solution(
        instance,
        dist_mat,
        best_routes,
        cross_penalty,
        nested_penalty,
        route_penalty,
    )

    final_obj = final_stats["objective"]

    # Guardar best.json, TXT y FIGURA si mejoró la memoria
    if final_obj + 1e-9 < loaded_obj:
        # Primera vez (no había memoria previa)
        if not math.isfinite(loaded_obj):
            print(
                f"[SOL] {instance.name}: primera mejor solución "
                f"obj={final_obj:.3f}, dist={final_stats['total_distance']:.3f}, "
                f"routes={final_stats['num_routes']}"
            )
        else:
            print(
                f"[SOL] {instance.name}: ¡Mejora! "
                f"{loaded_obj:.3f} -> {final_obj:.3f} "
                f"(dist={final_stats['total_distance']:.3f}, "
                f"routes={final_stats['num_routes']})"
            )

        payload = {
            "instance": instance.name,
            "filename": instance_path.name,
            "routes": best_routes,
            "stats": final_stats,
            "params": {
                "alns_iters": alns_iters,
                "time_limit_s": time_limit_s,
                "cross_penalty": cross_penalty,
                "nested_penalty": nested_penalty,
                "route_penalty": route_penalty,
                "seed": seed,
            },
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        best_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # TXT con rutas legibles
        write_routes_txt(best_txt_path, instance, dist_mat, best_routes, final_stats)
        print(f"[SOL] {instance.name}: rutas best guardadas en {best_txt_path.name}")

        # Figura VRPTW con todas las rutas, capacidad y ventanas de tiempo
        plot_vrptw_figure(instance, dist_mat, best_routes, fig_path)

    else:
        if math.isfinite(loaded_obj):
            print(
                f"[SOL] {instance.name}: no mejora best previo "
                f"(best={loaded_obj:.3f}, actual={final_obj:.3f}), "
                f"routes={final_stats['num_routes']}"
            )
        else:
            # Caso raro: no había best previo pero final_obj no mejora initial_stats
            print(
                f"[SOL] {instance.name}: solución final obj={final_obj:.3f}, "
                f"dist={final_stats['total_distance']:.3f}, "
                f"routes={final_stats['num_routes']} (sin best previo)"
            )

        # Si ya existía una figura previa del best, la dejamos tal cual.

    print(
        f"[SOL] {instance.name}: tiempo de cómputo = {runtime:.2f}s\n"
    )

    result = {
        "instance": instance.name,
        "filename": instance_path.name,
        "num_customers": len(instance.customers) - 1,
        "num_vehicles": instance.num_vehicles,
        "capacity": instance.capacity,
        "initial_distance": float(initial_stats["total_distance"]),
        "best_distance": float(final_stats["total_distance"]),
        "capacity_violation": float(final_stats["capacity_violation"]),
        "time_violation": float(final_stats["time_violation"]),
        "objective": float(final_obj),
        "runtime_seconds": float(runtime),
        "num_crossings": int(final_stats["num_crossings"]),
        "num_nested_pairs": int(final_stats["num_nested_pairs"]),
        "cross_penalty": float(cross_penalty),
        "nested_penalty": float(nested_penalty),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "initial_num_routes": int(initial_stats["num_routes"]),
        "num_routes": int(final_stats["num_routes"]),
        "route_penalty": float(route_penalty),
    }

    return result

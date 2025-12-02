# alns_heuristic.py
from typing import List, Set, Optional
from copy import deepcopy
import math
import random
import time

import numpy as np

from cvrptw_solomon import (
    CVRPTWInstance,
    evaluate_route,
    evaluate_solution,
    count_crossings_global,
    find_crossings_global,
    detect_nested_routes,
    count_nested_routes,
)

# ---------------------------------------------------------
# Utilidades básicas
# ---------------------------------------------------------

def ensure_unique_customers(instance: CVRPTWInstance, routes: List[List[int]]) -> List[List[int]]:
    """
    Asegura que cada cliente (idx > 0) se visite a lo más una vez en todas las rutas.

    - Recorre las rutas en orden.
    - Si un cliente ya apareció en una ruta anterior, se elimina de la ruta actual.
    - El depósito (0) se mantiene siempre al inicio y al final de cada ruta.
    """
    seen = set()
    new_routes: List[List[int]] = []

    for r in routes:
        if not r:
            continue

        new_r = [0]
        for c in r:
            if c == 0:
                continue
            if c not in seen:
                seen.add(c)
                new_r.append(c)

        new_r.append(0)

        # si la ruta tiene al menos un cliente
        if len(new_r) > 2:
            new_routes.append(new_r)

    return new_routes


def count_used_routes(routes: List[List[int]]) -> int:
    """Cuenta cuántas rutas tienen al menos un cliente (0 ... clientes ... 0)."""
    return sum(1 for r in routes if len(r) > 2)


def flatten_customers(routes: List[List[int]]) -> List[int]:
    """Devuelve la lista de clientes (sin incluir el depósito) de todas las rutas."""
    return [c for r in routes for c in r if c != 0]


# ---------------------------------------------------------
# Solución inicial + operadores simples
# ---------------------------------------------------------

def build_greedy_initial_solution(instance: CVRPTWInstance) -> List[List[int]]:
    """
    Construye una solución inicial factible ruta por ruta
    (inserción al final mientras respete capacidad y ventanas).
    """
    n = len(instance.customers)
    unassigned: Set[int] = set(range(1, n))  # sin el depósito
    routes: List[List[int]] = []

    while unassigned and len(routes) < instance.num_vehicles:
        current_route = [0]
        while True:
            best_cust = None
            best_obj = float("inf")

            for cust in list(unassigned):
                trial_route = current_route + [cust, 0]
                _, cap_viol, time_viol, obj_c = evaluate_route(instance, trial_route)
                if cap_viol == 0 and time_viol == 0 and obj_c < best_obj:
                    best_obj = obj_c
                    best_cust = cust

            if best_cust is not None:
                current_route.append(best_cust)
                unassigned.remove(best_cust)
            else:
                current_route.append(0)
                routes.append(current_route)
                break

    # Si por algún motivo quedaron clientes sueltos, los ponemos en rutas individuales
    for cust in sorted(unassigned):
        routes.append([0, cust, 0])

    # Por seguridad, garantizamos unicidad
    routes = ensure_unique_customers(instance, routes)
    return routes


def two_opt_route(
    instance: CVRPTWInstance,
    route: List[int],
    cap_penalty: float = 10000.0,
    time_penalty: float = 1000.0,
) -> List[int]:
    """
    2-opt clásico sobre una ruta (mantiene depósito al inicio y fin).
    """
    best_route = route[:]
    _, _, _, best_obj = evaluate_route(
        instance, best_route, cap_penalty=cap_penalty, time_penalty=time_penalty
    )
    n = len(route)

    improved = True
    while improved:
        improved = False
        for i in range(1, n - 2):
            for k in range(i + 1, n - 1):
                if k - i == 1:
                    continue
                new_route = best_route[:i] + best_route[i : k + 1][::-1] + best_route[k + 1 :]
                _, _, _, new_obj = evaluate_route(
                    instance, new_route, cap_penalty=cap_penalty, time_penalty=time_penalty
                )
                if new_obj < best_obj:
                    best_obj = new_obj
                    best_route = new_route
                    improved = True
    return best_route


def two_opt_solution(instance: CVRPTWInstance, routes: List[List[int]]) -> List[List[int]]:
    """Aplica 2-opt a todas las rutas de la solución."""
    return [two_opt_route(instance, r) for r in routes]


def remove_customers_from_routes(routes: List[List[int]], customers_to_remove: List[int]) -> List[List[int]]:
    """Elimina un conjunto de clientes de las rutas (manteniendo 0 al inicio y fin)."""
    remove_set = set(customers_to_remove)
    new_routes: List[List[int]] = []

    for r in routes:
        new_r = [c for c in r if c not in remove_set]

        if not new_r:
            continue

        if new_r[0] != 0:
            new_r = [0] + new_r
        if new_r[-1] != 0:
            new_r = new_r + [0]

        if len(new_r) <= 2:
            continue

        new_routes.append(new_r)

    return new_routes


def random_removal(instance: CVRPTWInstance, routes: List[List[int]], q: int):
    """Operador de destrucción: remueve q clientes al azar."""
    customers = list(sorted(set(flatten_customers(routes)) - {0}))
    if not customers:
        return routes, []

    if q >= len(customers):
        q = len(customers)

    removed = random.sample(customers, q)
    new_routes = remove_customers_from_routes(routes, removed)
    return new_routes, removed


def shaw_removal(instance: CVRPTWInstance, routes: List[List[int]], q: int, p: float = 2.0):
    """
    Shaw removal muy simplificado, usando solo la distancia espacial como 'relación'.
    """
    customers = list(sorted(set(flatten_customers(routes)) - {0}))
    if not customers:
        return routes, []

    if q >= len(customers):
        q = len(customers)

    removed = []
    seed = random.choice(customers)
    removed.append(seed)
    remaining = set(customers) - {seed}

    dist = instance.dist_matrix

    while len(removed) < q and remaining:
        candidates = list(remaining)
        relatedness = []
        for c in candidates:
            min_d = min(dist[c, r] for r in removed)
            relatedness.append(min_d)

        weights = [1.0 / (d + 1.0) for d in relatedness]
        weights = [w ** p for w in weights]
        total = sum(weights)
        probs = [w / total for w in weights]

        chosen = random.choices(candidates, weights=probs, k=1)[0]
        removed.append(chosen)
        remaining.remove(chosen)

    new_routes = remove_customers_from_routes(routes, removed)
    return new_routes, removed


def greedy_insert(instance: CVRPTWInstance, routes: List[List[int]], removed_customers: List[int]) -> List[List[int]]:
    """
    Inserción golosa: para cada cliente removido, probamos todas las posiciones posibles
    y elegimos la que minimiza el objetivo de la ruta (solo distancia y factibilidad).
    """
    routes = deepcopy(routes)

    for cust in removed_customers:
        best_route_idx = None
        best_pos = None
        best_obj = float("inf")

        for r_idx, r in enumerate(routes):
            for pos in range(1, len(r)):
                trial_route = r[:pos] + [cust] + r[pos:]
                _, _, _, obj_r = evaluate_route(instance, trial_route)
                if obj_r < best_obj:
                    best_obj = obj_r
                    best_route_idx = r_idx
                    best_pos = pos

        if best_route_idx is not None:
            r = routes[best_route_idx]
            routes[best_route_idx] = r[:best_pos] + [cust] + r[best_pos:]
        else:
            routes.append([0, cust, 0])

    # por seguridad, garantizamos unicidad
    routes = ensure_unique_customers(instance, routes)
    return routes


# ---------------------------------------------------------
# Post-proceso: quitar cruces globales
# ---------------------------------------------------------

def _try_uncross_pair(
    instance: CVRPTWInstance,
    routes: List[List[int]],
    r1: int,
    i1: int,
    r2: int,
    i2: int,
) -> Optional[List[List[int]]]:
    """
    Intenta 'descruzar' un par de arcos:
    - Si r1 == r2: 2-opt dentro de la misma ruta.
    - Si r1 != r2: 2-opt* entre rutas.
    """
    new_routes = deepcopy(routes)

    if r1 == r2:
        route = new_routes[r1]
        i, j = sorted((i1, i2))
        if j <= i:
            return None
        route_new = route[: i + 1] + route[i + 1 : j + 1][::-1] + route[j + 1 :]
        new_routes[r1] = route_new
        return new_routes
    else:
        ra = new_routes[r1]
        rb = new_routes[r2]
        i = i1
        j = i2

        new_ra = ra[: i + 1] + rb[j + 1 :]
        new_rb = rb[: j + 1] + ra[i + 1 :]

        if len(new_ra) < 2 or len(new_rb) < 2:
            return None
        if new_ra[0] != 0 or new_ra[-1] != 0 or new_rb[0] != 0 or new_rb[-1] != 0:
            return None

        new_routes[r1] = new_ra
        new_routes[r2] = new_rb

        # por seguridad, garantizamos unicidad tras el swap
        new_routes = ensure_unique_customers(instance, new_routes)
        return new_routes


def uncross_routes_global(
    instance: CVRPTWInstance,
    routes: List[List[int]],
    max_iters: int = 200,
    obj_tolerance: float = 1.02,
) -> List[List[int]]:
    """
    Intenta eliminar cruces globales:
    - Busca cruces (intra e inter-ruta).
    - Aplica 2-opt / 2-opt*.
    - Acepta el cambio solo si:
        * reduce el nº de cruces, y
        * no aumenta el objetivo más de obj_tolerance (según evaluate_solution).
    """
    current = deepcopy(routes)
    _, _, _, base_obj = evaluate_solution(instance, current)

    for _ in range(max_iters):
        crossings = find_crossings_global(instance, current)
        if not crossings:
            break

        improved = False
        cross_before = len(crossings)

        for (r1, i1, r2, i2) in crossings:
            cand_routes = _try_uncross_pair(instance, current, r1, i1, r2, i2)
            if cand_routes is None:
                continue

            _, _, _, cand_obj = evaluate_solution(instance, cand_routes)

            if cand_obj <= base_obj * obj_tolerance:
                new_cross = count_crossings_global(instance, cand_routes)
                if new_cross < cross_before:
                    current = cand_routes
                    base_obj = cand_obj
                    improved = True
                    break

        if not improved:
            break

    # unicidad al final del post-proceso
    current = ensure_unique_customers(instance, current)
    return current


# ---------------------------------------------------------
# Post-proceso: quitar rutas anidadas
# ---------------------------------------------------------

def unnest_routes_global(
    instance: CVRPTWInstance,
    routes: List[List[int]],
    max_iters: int = 100,
    obj_tolerance: float = 1.05,
) -> List[List[int]]:
    """
    Intenta eliminar pares de rutas anidadas:
    - Detecta (inner, outer) donde TODAS las visitas de inner están dentro del polígono outer.
    - Usa 2-opt* entre rutas para romper el encierro.
    """
    current = deepcopy(routes)
    _, _, _, base_obj = evaluate_solution(instance, current)

    for _ in range(max_iters):
        nested_pairs = detect_nested_routes(instance, current)
        if not nested_pairs:
            break

        nested_before = len(nested_pairs)
        improved = False

        for (inner, outer) in nested_pairs:
            ra = current[inner]
            rb = current[outer]

            for i1 in range(1, max(1, len(ra) - 2)):
                for i2 in range(1, max(1, len(rb) - 2)):
                    cand_routes = _try_uncross_pair(instance, current, inner, i1, outer, i2)
                    if cand_routes is None:
                        continue

                    _, _, _, cand_obj = evaluate_solution(instance, cand_routes)
                    if cand_obj > base_obj * obj_tolerance:
                        continue

                    nested_after = count_nested_routes(instance, cand_routes)
                    if nested_after < nested_before:
                        current = cand_routes
                        base_obj = cand_obj
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break

        if not improved:
            break

    current = ensure_unique_customers(instance, current)
    return current


# ---------------------------------------------------------
# ALNS principal
# ---------------------------------------------------------

def alns_solve(
    instance: CVRPTWInstance,
    max_iter: int = 1000,
    removal_fraction: float = 0.1,
    two_opt_every: int = 10,
    seed: int = 0,
    cross_penalty: float = 0.0,
    nested_penalty: float = 0.0,
    route_penalty: float = 0.0,
    initial_solution: Optional[List[List[int]]] = None,
):
    """
    ALNS para CVRPTW con objetivo lexicográfico:

    1) Factibilidad (capacidad/tiempo). Cualquier solución infeasible tiene
       un objetivo enormemente peor que cualquier solución factible.
    2) Minimizar número de rutas (vehículos).
    3) Minimizar distancia total.
    4) Opcionalmente, penalizar cruces y rutas anidadas.

    route_penalty controla cuánto se prioriza el nº de rutas frente a la distancia
    dentro del subconjunto de soluciones factibles.
    """

    random.seed(seed)
    np.random.seed(seed)

    BIG_INF = 1e12
    BIG_CAP = 1e8
    BIG_TIME = 1e8

    def compute_objective(routes: List[List[int]]):
        """
        Devuelve:
            total_dist, cap_viol, time_viol, obj, n_cross, n_nested, num_routes

        Donde obj implementa la jerarquía:
            - todas las soluciones infeasibles tienen obj >= BIG_INF
            - entre las factibles: obj = route_penalty * (#rutas) + distancia
        """
        num_routes = count_used_routes(routes)
        total_dist, cap_viol, time_viol, _ = evaluate_solution(instance, routes)

        # Penalizaciones geométricas
        n_cross = count_crossings_global(instance, routes)
        n_nested = count_nested_routes(instance, routes)

        if cap_viol > 0 or time_viol > 0:
            # Infeasible: muchísimo peor que cualquier factible.
            obj = (
                BIG_INF
                + BIG_CAP * cap_viol
                + BIG_TIME * time_viol
                + total_dist
                + cross_penalty * n_cross
                + nested_penalty * n_nested
            )
        else:
            # Factible: jerarquía rutas -> distancia (+ penalizaciones geométricas si se usan)
            obj = (
                route_penalty * num_routes
                + total_dist
                + cross_penalty * n_cross
                + nested_penalty * n_nested
            )

        return total_dist, cap_viol, time_viol, obj, n_cross, n_nested, num_routes

    n_customers = len(instance.customers) - 1
    q = max(1, int(removal_fraction * n_customers))

    destroy_ops = [random_removal, shaw_removal]
    repair_ops = [greedy_insert]

    w_destroy = [1.0 for _ in destroy_ops]
    w_repair = [1.0 for _ in repair_ops]

    score_destroy = [0.0 for _ in destroy_ops]
    score_repair = [0.0 for _ in repair_ops]

    # ------------------------
    # Solución inicial
    # ------------------------
    if initial_solution is not None:
        current = deepcopy(initial_solution)
    else:
        current = build_greedy_initial_solution(instance)
        current = two_opt_solution(instance, current)

    current = ensure_unique_customers(instance, current)

    (
        cur_dist,
        cur_cap_viol,
        cur_time_viol,
        cur_obj,
        cur_cross,
        cur_nested,
        cur_num_routes,
    ) = compute_objective(current)

    initial_distance = cur_dist
    initial_num_routes = cur_num_routes

    best = deepcopy(current)
    (
        best_dist,
        best_cap_viol,
        best_time_viol,
        best_obj,
        best_cross,
        best_nested,
        best_num_routes,
    ) = (
        cur_dist,
        cur_cap_viol,
        cur_time_viol,
        cur_obj,
        cur_cross,
        cur_nested,
        cur_num_routes,
    )

    # Parámetros de SA / adaptación
    T_init = 100.0
    T = T_init
    cooling = 0.995

    sigma1, sigma2, sigma3 = 5.0, 2.0, 0.5
    lam = 0.8
    update_period = 50

    history: List[float] = []
    t_start = time.time()

    for it in range(1, max_iter + 1):
        d_idx = random.choices(range(len(destroy_ops)), weights=w_destroy, k=1)[0]
        r_idx = random.choices(range(len(repair_ops)), weights=w_repair, k=1)[0]

        destroy = destroy_ops[d_idx]
        repair = repair_ops[r_idx]

        partial, removed = destroy(instance, current, q)
        candidate = repair(instance, partial, removed)

        if two_opt_every and it % two_opt_every == 0:
            candidate = two_opt_solution(instance, candidate)

        candidate = ensure_unique_customers(instance, candidate)

        (
            cand_dist,
            cand_cap_viol,
            cand_time_viol,
            cand_obj,
            cand_cross,
            cand_nested,
            cand_num_routes,
        ) = compute_objective(candidate)

        delta = cand_obj - cur_obj

        accept = False
        if delta < 0:
            accept = True
        else:
            if random.random() < math.exp(-delta / T):
                accept = True

        if accept:
            current = candidate
            cur_obj = cand_obj
            (
                cur_dist,
                cur_cap_viol,
                cur_time_viol,
                cur_cross,
                cur_nested,
                cur_num_routes,
            ) = (
                cand_dist,
                cand_cap_viol,
                cand_time_viol,
                cand_cross,
                cand_nested,
                cand_num_routes,
            )

            if cand_obj < best_obj:
                best = deepcopy(candidate)
                best_obj = cand_obj
                (
                    best_dist,
                    best_cap_viol,
                    best_time_viol,
                    best_cross,
                    best_nested,
                    best_num_routes,
                ) = (
                    cand_dist,
                    cand_cap_viol,
                    cand_time_viol,
                    cand_cross,
                    cand_nested,
                    cand_num_routes,
                )
                score_destroy[d_idx] += sigma1
                score_repair[r_idx] += sigma1
            else:
                score_destroy[d_idx] += sigma2
                score_repair[r_idx] += sigma2
        else:
            score_destroy[d_idx] += sigma3
            score_repair[r_idx] += sigma3

        history.append(best_obj)
        T *= cooling

        if it % update_period == 0:
            for i in range(len(w_destroy)):
                if score_destroy[i] > 0:
                    w_destroy[i] = lam * w_destroy[i] + (1.0 - lam) * (
                        score_destroy[i] / update_period
                    )
                score_destroy[i] = 0.0

            for i in range(len(w_repair)):
                if score_repair[i] > 0:
                    w_repair[i] = lam * w_repair[i] + (1.0 - lam) * (
                        score_repair[i] / update_period
                    )
                score_repair[i] = 0.0

    # -----------------------------------------
    # Post-procesamiento geométrico (opcional)
    # -----------------------------------------
    best = ensure_unique_customers(instance, best)
    best_no_cross = uncross_routes_global(instance, best, max_iters=200, obj_tolerance=1.02)
    best_no_cross = ensure_unique_customers(instance, best_no_cross)

    best_non_nested = unnest_routes_global(instance, best_no_cross, max_iters=100, obj_tolerance=1.05)
    best_non_nested = ensure_unique_customers(instance, best_non_nested)

    best = best_non_nested

    (
        best_dist,
        best_cap_viol,
        best_time_viol,
        best_obj,
        best_cross,
        best_nested,
        best_num_routes,
    ) = compute_objective(best)

    runtime = time.time() - t_start

    return {
        "best_routes": best,
        "best_distance": best_dist,
        "best_capacity_violation": best_cap_viol,
        "best_time_violation": best_time_viol,
        "best_objective": best_obj,
        "runtime": runtime,
        "history": history,
        "initial_distance": initial_distance,
        "initial_num_routes": initial_num_routes,
        "num_routes": best_num_routes,
        "num_crossings": best_cross,
        "num_nested_pairs": best_nested,
        "cross_penalty": cross_penalty,
        "nested_penalty": nested_penalty,
        "route_penalty": route_penalty,
    }

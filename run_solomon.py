# run_solomon.py
import argparse
from pathlib import Path
import datetime
import json

import pandas as pd

from cvrptw_solomon import parse_solomon_instance, plot_solution
from alns_heuristic import alns_solve


def main():
    parser = argparse.ArgumentParser(
        description="Resolver una instancia Solomon CVRPTW con 2-opt + ALNS (objetivo lexicográfico: vehículos, luego distancia)."
    )
    parser.add_argument(
        "--instance",
        type=str,
        default="data/solomon/c101.txt",
        help="Ruta al archivo de la instancia (Solomon)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out",
        help="Directorio base de salida (results/, figures/, solutions/)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=1000,
        help="Número de iteraciones de ALNS",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla aleatoria",
    )
    parser.add_argument(
        "--nocross-penalty",
        type=float,
        default=0.0,
        help="Penalización por cada cruce de segmentos (0 = no considerar cruces)",
    )
    parser.add_argument(
        "--nested-penalty",
        type=float,
        default=0.0,
        help="Penalización por cada par de rutas anidadas",
    )
    parser.add_argument(
        "--route-penalty",
        type=float,
        default=100000.0,
        help="Penalización fija por cada ruta usada (para priorizar #vehículos sobre distancia)",
    )
    args = parser.parse_args()

    instance_path = Path(args.instance)
    out_base = Path(args.out_dir)
    results_dir = out_base / "results"
    figures_dir = out_base / "figures"
    solutions_dir = out_base / "solutions"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    solutions_dir.mkdir(parents=True, exist_ok=True)

    instance = parse_solomon_instance(str(instance_path))

    # ---------------------------------
    # Cargar mejor solución guardada (si existe)
    # ---------------------------------
    best_file = solutions_dir / f"{instance.name}_best.json"
    initial_routes = None
    prev_best_obj = None
    stored_cross_pen = None
    stored_nested_pen = None
    stored_route_pen = None

    if best_file.exists():
        try:
            with open(best_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            initial_routes = data.get("routes", None)
            prev_best_obj = data.get("objective", None)
            stored_cross_pen = data.get("cross_penalty", 0.0)
            stored_nested_pen = data.get("nested_penalty", 0.0)
            stored_route_pen = data.get("route_penalty", 0.0)
            print(f"Se cargó mejor solución previa para {instance.name} desde {best_file}")
            print(f"  Objective previo: {prev_best_obj}")
            print(
                f"  Penalizaciones previas: cross={stored_cross_pen}, "
                f"nested={stored_nested_pen}, route={stored_route_pen}"
            )
        except Exception as e:
            print(f"Advertencia: no se pudo leer {best_file}: {e}")

    # ---------------------------------
    # Resolver con ALNS
    # ---------------------------------
    print(f"Resolviendo instancia {instance.name} con ALNS...")
    res = alns_solve(
        instance,
        max_iter=args.iters,
        removal_fraction=0.1,
        two_opt_every=10,
        seed=args.seed,
        cross_penalty=args.nocross_penalty,
        nested_penalty=args.nested_penalty,
        route_penalty=args.route_penalty,
        initial_solution=initial_routes,
    )

    # Figura de rutas
    fig_path = figures_dir / f"{instance.name}_routes.png"
    plot_solution(instance, res["best_routes"], str(fig_path))
    print(f"Figura guardada en: {fig_path}")

    # ---------------------------------
    # Actualizar mejor solución persistente
    # ---------------------------------
    new_best_obj = res["best_objective"]
    should_save = False

    # Solo comparamos si las penalizaciones son las mismas que las usadas ahora
    if (
        prev_best_obj is None
        or stored_cross_pen != args.nocross_penalty
        or stored_nested_pen != args.nested_penalty
        or stored_route_pen != args.route_penalty
    ):
        should_save = True
    elif new_best_obj < prev_best_obj:
        should_save = True

    if should_save:
        with open(best_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "routes": res["best_routes"],
                    "objective": float(new_best_obj),
                    "num_routes": int(res.get("num_routes", 0)),
                    "num_crossings": int(res.get("num_crossings", 0)),
                    "num_nested_pairs": int(res.get("num_nested_pairs", 0)),
                    "cross_penalty": float(res.get("cross_penalty", 0.0)),
                    "nested_penalty": float(res.get("nested_penalty", 0.0)),
                    "route_penalty": float(res.get("route_penalty", 0.0)),
                },
                f,
                indent=2,
            )
        print(f"Nueva mejor solución guardada en: {best_file}")
    else:
        print("La solución nueva NO mejora a la mejor guardada con las mismas penalizaciones.")

    # ---------------------------------
    # Fila de resultados para Excel
    # ---------------------------------
    row = {
        "instance": instance.name,
        "num_customers": len(instance.customers) - 1,
        "num_vehicles": instance.num_vehicles,
        "capacity": instance.capacity,
        "initial_distance": res["initial_distance"],
        "initial_num_routes": res.get("initial_num_routes", None),
        "best_distance": res["best_distance"],
        "num_routes": res.get("num_routes", None),
        "capacity_violation": res["best_capacity_violation"],
        "time_violation": res["best_time_violation"],
        "objective": res["best_objective"],
        "runtime_seconds": res["runtime"],
        "num_crossings": res.get("num_crossings", None),
        "num_nested_pairs": res.get("num_nested_pairs", None),
        "cross_penalty": res.get("cross_penalty", 0.0),
        "nested_penalty": res.get("nested_penalty", 0.0),
        "route_penalty": res.get("route_penalty", 0.0),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }

    excel_path = results_dir / "solomon_results.xlsx"
    if excel_path.exists():
        df_prev = pd.read_excel(excel_path)
        df = pd.concat([df_prev, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_excel(excel_path, index=False)
    print(f"Resultados guardados/actualizados en: {excel_path}")


if __name__ == "__main__":
    main()

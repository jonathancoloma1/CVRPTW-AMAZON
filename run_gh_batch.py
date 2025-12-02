import argparse
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

from cvrptw_gh import parse_gh_instance, solve_instance


def find_instances(instances_dir: Path):
    instances = []
    for ext in ("*.txt", "*.TXT"):
        instances.extend(instances_dir.rglob(ext))
    instances = sorted(set(instances))
    return instances


def plot_best_routes_for_instance(
    instance_path: Path,
    results_dir: Path,
    fig_dir: Path,
):
    stem = instance_path.stem
    best_json_path = results_dir / f"{stem}_best.json"
    if not best_json_path.exists():
        print(f"[BATCH-GH] {stem}: no se encontró best.json, se omite figura.")
        return

    try:
        payload = json.loads(best_json_path.read_text())
        routes = payload.get("routes", [])
        if not routes:
            print(f"[BATCH-GH] {stem}: best.json sin rutas, se omite figura.")
            return
    except Exception as e:
        print(f"[BATCH-GH] {stem}: error leyendo {best_json_path.name}: {e}")
        return

    inst = parse_gh_instance(instance_path)
    xs = [c.x for c in inst.customers]
    ys = [c.y for c in inst.customers]

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"{stem}_routes.png"

    plt.figure(figsize=(6, 6))
    # depot
    plt.scatter(xs[0], ys[0], marker="s", s=80)
    plt.text(xs[0], ys[0], "0", fontsize=8, ha="right", va="bottom")

    for ridx, r in enumerate(routes, start=1):
        if not r:
            continue
        seq = [0] + r + [0]
        px = [xs[i] for i in seq]
        py = [ys[i] for i in seq]
        plt.plot(px, py, marker="o", linewidth=1)

    plt.title(f"{inst.name} - best routes")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"[BATCH-GH] Figura guardada en: {fig_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch solver for Gehring & Homberger CVRPTW (2-opt + ALNS)."
    )
    parser.add_argument(
        "--instances-dir",
        type=str,
        required=True,
        help="Directorio raíz donde están las instancias GH (por ejemplo data/gh/HG_200).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out/gh",
        help="Directorio base de salida (por defecto out/gh).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=20000,
        help="Número máximo de iteraciones ALNS por instancia.",
    )
    parser.add_argument(
        "--time-limit-s",
        type=float,
        default=60.0,
        help="Límite de tiempo en segundos por instancia.",
    )
    parser.add_argument(
        "--route-penalty",
        type=float,
        default=0.0,
        help="Penalización por cada ruta/vehículo usado.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla base para el generador aleatorio.",
    )
    parser.add_argument(
        "--excel-name",
        type=str,
        default="gh_results.xlsx",
        help="Nombre del archivo Excel de resultados (por defecto gh_results.xlsx).",
    )

    args = parser.parse_args()

    instances_dir = Path(args.instances_dir)
    if not instances_dir.exists():
        raise SystemExit(f"instances-dir no existe: {instances_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    instances = find_instances(instances_dir)
    if not instances:
        raise SystemExit(f"No se encontraron instancias *.txt en {instances_dir}")

    print(f"[BATCH-GH] Se encontraron {len(instances)} instancias en {instances_dir}")
    results = []

    for inst_path in instances:
        res = solve_instance(
            instance_path=inst_path,
            out_dir=out_dir,
            alns_iters=args.iters,
            time_limit_s=args.time_limit_s,
            route_penalty=args.route_penalty,
            seed=args.seed,
        )
        results.append(res)
        plot_best_routes_for_instance(inst_path, out_dir, fig_dir)

    df = pd.DataFrame(results)
    df = df.sort_values(["instance", "filename"]).reset_index(drop=True)

    excel_path = out_dir / args.excel_name
    df.to_excel(excel_path, index=False)
    print(f"[BATCH-GH] Resultados guardados en: {excel_path}")


if __name__ == "__main__":
    main()

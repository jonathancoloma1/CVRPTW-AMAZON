import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd  # Para guardar directamente en .xlsx

from cvrptw_solomon import (
    solve_instance,
    parse_solomon_instance,
)


def plot_routes(instance, routes, out_png: Path):
    """
    Dibuja las rutas de Solomon en 2D y guarda un PNG.
    - instance.customers[0] = depósito
    - routes = lista de rutas (listas de índices de clientes, sin el 0)
    """
    xs = [c.x for c in instance.customers]
    ys = [c.y for c in instance.customers]

    fig, ax = plt.subplots(figsize=(6, 6))

    # clientes
    ax.scatter(xs[1:], ys[1:], s=15, label="Clientes")
    # depósito
    ax.scatter(xs[0], ys[0], s=40, marker="s", label="Depósito")

    # rutas
    for r in routes:
        if not r:
            continue
        prev = 0
        for c in r:
            ax.plot([xs[prev], xs[c]], [ys[prev], ys[c]], linewidth=1)
            prev = c
        # regreso al depósito
        ax.plot([xs[prev], xs[0]], [ys[prev], ys[0]], linewidth=1)

    ax.set_title(f"{instance.name} - {len(routes)} rutas")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.axis("equal")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Ejecuta ALNS+2-opt para todas las instancias de Solomon en una carpeta."
    )
    parser.add_argument(
        "--instances-dir",
        type=str,
        required=True,
        help="Carpeta con instancias de Solomon (.txt)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out/solomon",
        help="Carpeta base de salida (resultados + figuras).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=2000,
        help="Número máximo de iteraciones de ALNS.",
    )
    parser.add_argument(
        "--time-limit-s",
        type=float,
        default=30.0,
        help="Límite de tiempo por instancia en segundos.",
    )
    parser.add_argument(
        "--cross-penalty",
        type=float,
        default=50000.0,
        help="Penalización por cruce de arcos.",
    )
    parser.add_argument(
        "--nested-penalty",
        type=float,
        default=5000.0,
        help="Penalización por rutas anidadas.",
    )
    parser.add_argument(
        "--route-penalty",
        type=float,
        default=5000.0,
        help="Penalización fija por cada ruta (vehículo).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semilla aleatoria.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.txt",
        help="Patrón de archivos a considerar (por defecto *.txt).",
    )

    args = parser.parse_args()

    instances_dir = Path(args.instances_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Carpeta única para JSON de soluciones
    solutions_dir = out_dir / "solutions"
    solutions_dir.mkdir(parents=True, exist_ok=True)

    # Carpeta única para figuras
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    instance_files = sorted(instances_dir.glob(args.pattern))
    if not instance_files:
        print(f"[WARN] No se encontraron instancias en {instances_dir} con patrón {args.pattern}")
        return

    print(f"[INFO] Encontradas {len(instance_files)} instancias en {instances_dir}")

    results = []
    t_global0 = time.time()

    for inst_path in instance_files:
        print(f"\n[INFO] === Resolviendo {inst_path.name} ===")

        # 1) Resolver la instancia y guardar JSON en solutions_dir
        res = solve_instance(
            instance_path=inst_path,
            out_dir=solutions_dir,
            alns_iters=args.iters,
            time_limit_s=args.time_limit_s,
            cross_penalty=args.cross_penalty,
            nested_penalty=args.nested_penalty,
            route_penalty=args.route_penalty,
            seed=args.seed,
        )
        results.append(res)

        # 2) Leer la mejor solución desde solutions_dir para graficar
        best_json_path = solutions_dir / f"{inst_path.stem}_best.json"
        if not best_json_path.exists():
            print(f"[WARN] No se encontró {best_json_path} para graficar rutas.")
            continue

        try:
            data = json.loads(best_json_path.read_text())
            routes = data.get("routes", [])
            # parsear la instancia para obtener coordenadas
            instance = parse_solomon_instance(inst_path)

            # figura en carpeta global de figuras
            fig_path = figures_dir / f"{inst_path.stem}_routes.png"
            plot_routes(instance, routes, fig_path)
            print(f"[INFO] Figura guardada en: {fig_path}")

        except Exception as e:
            print(f"[WARN] No se pudo graficar {inst_path.name}: {e}")

    # 3) Guardar resumen en Excel (.xlsx)
    if results:
        df = pd.DataFrame(results)
        xlsx_path = out_dir / "solomon_results.xlsx"
        df.to_excel(xlsx_path, index=False)
        print(f"\n[INFO] Resumen Excel guardado en: {xlsx_path}")

    t_global = time.time() - t_global0
    print(f"[INFO] Batch terminado en {t_global:.1f} segundos.")


if __name__ == "__main__":
    main()

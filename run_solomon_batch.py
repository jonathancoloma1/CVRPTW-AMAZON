import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cvrptw_solomon import (
    solve_instance,
    parse_solomon_instance,
    SolomonInstance,
)


# ============================================================
#  FIGURA CLÁSICA (solo rutas en el plano)
# ============================================================

def plot_routes_basic(instance: SolomonInstance, routes, out_png: Path) -> None:
    """
    Dibuja las rutas de Solomon en 2D y guarda un PNG.
    - instance.customers[0] = depósito
    - routes = lista de rutas (listas de índices de clientes, sin el 0)
    """
    xs = [c.x for c in instance.customers]
    ys = [c.y for c in instance.customers]

    fig, ax = plt.subplots(figsize=(6, 6))

    # Clientes
    ax.scatter(xs[1:], ys[1:], s=15, label="Clientes")
    # Depósito
    ax.scatter(xs[0], ys[0], s=40, marker="s", label="Depósito")

    # Rutas (todas las rutas completas)
    for r in routes:
        if not r:
            continue
        prev = 0
        for c in r:
            ax.plot([xs[prev], xs[c]], [ys[prev], ys[c]], linewidth=1)
            prev = c
        # Regreso al depósito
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


# ============================================================
#  FIGURA NUEVA: rutas + capacidad + ventanas de tiempo
# ============================================================

def plot_routes_with_tw_and_capacity(
    instance: SolomonInstance, routes, out_png: Path
) -> None:
    """
    Misma solución completa, pero anotando en la figura:
    - Demanda q_i en cada nodo.
    - Ventana de tiempo [ready_time, due_date] en cada nodo.

    Se dibuja todo en un solo plano para que se vea en una sola figura.
    """
    customers = instance.customers
    xs = [c.x for c in customers]
    ys = [c.y for c in customers]

    fig, ax = plt.subplots(figsize=(7, 7))

    # Depósito
    ax.scatter(xs[0], ys[0], s=60, marker="s", label="Depósito", zorder=3)

    # Clientes
    ax.scatter(xs[1:], ys[1:], s=25, label="Clientes", zorder=3)

    # Rutas, cada una en color distinto
    import itertools
    colors = itertools.cycle(plt.cm.tab20.colors)

    for ridx, r in enumerate(routes, start=1):
        if not r:
            continue
        color = next(colors)
        prev = 0
        for c in r:
            ax.plot(
                [xs[prev], xs[c]],
                [ys[prev], ys[c]],
                linewidth=1.0,
                color=color,
                alpha=0.9,
                zorder=2,
            )
            prev = c
        # vuelta al depósito
        ax.plot(
            [xs[prev], xs[0]],
            [ys[prev], ys[0]],
            linewidth=1.0,
            color=color,
            alpha=0.9,
            zorder=2,
        )

    # Anotar demanda y ventanas de tiempo arriba de cada cliente
    for i, c in enumerate(customers):
        if i == 0:
            continue
        label = (
            f"{i}\n"
            f"q={c.demand:.0f}\n"
            f"[{c.ready_time:.0f},{c.due_date:.0f}]"
        )
        ax.text(
            xs[i] + 1.0,
            ys[i] + 1.0,
            label,
            fontsize=5,
            ha="left",
            va="bottom",
            alpha=0.8,
        )

    ax.set_title(
        f"{instance.name} - Rutas, demanda y ventanas de tiempo\n"
        f"Capacidad vehículo Q = {instance.capacity:.0f}"
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.axis("equal")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ============================================================
#  MAIN: batch sobre todas las instancias
# ============================================================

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

    # Carpeta para JSON/TXT de soluciones (memoria de mejores soluciones)
    solutions_dir = out_dir / "solutions"
    solutions_dir.mkdir(parents=True, exist_ok=True)

    # Carpeta con figuras "antiguas" (rutas en el plano)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Carpeta nueva para figuras con demanda + ventanas de tiempo
    figures_tw_dir = out_dir / "figures_tw"
    figures_tw_dir.mkdir(parents=True, exist_ok=True)

    instance_files = sorted(instances_dir.glob(args.pattern))
    if not instance_files:
        print(f"[WARN] No se encontraron instancias en {instances_dir} con patrón {args.pattern}")
        return

    print(f"[INFO] Encontradas {len(instance_files)} instancias en {instances_dir}")

    results = []
    t_global0 = time.time()

    for inst_path in instance_files:
        print(f"\n[INFO] === Resolviendo {inst_path.name} ===")

        # 1) Resolver la instancia usando cvrptw_solomon.solve_instance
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

        # 2) Leer la mejor solución guardada en solutions_dir para graficar
        best_json_path = solutions_dir / f"{inst_path.stem}_best.json"
        if not best_json_path.exists():
            print(f"[WARN] No se encontró {best_json_path} para graficar rutas.")
            continue

        try:
            data = json.loads(best_json_path.read_text(encoding="utf-8"))
            routes = data.get("routes", [])
            instance = parse_solomon_instance(inst_path)

            # Figura clásica (antigua): solo rutas
            fig_path_basic = figures_dir / f"{inst_path.stem}_routes.png"
            plot_routes_basic(instance, routes, fig_path_basic)
            print(f"[INFO] Figura clásica guardada en: {fig_path_basic}")

            # Figura nueva: rutas + capacidad + ventanas de tiempo
            fig_path_tw = figures_tw_dir / f"{inst_path.stem}_routes_tw.png"
            plot_routes_with_tw_and_capacity(instance, routes, fig_path_tw)
            print(f"[INFO] Figura TW+capacidad guardada en: {fig_path_tw}")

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

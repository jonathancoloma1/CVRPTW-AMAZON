import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Helpers de lectura robusta
# -----------------------------

def _read_any_table(path: Path, context: str) -> pd.DataFrame:
    """
    Intenta leer un archivo como Excel; si falla, intenta CSV/TSV.
    Pensado para:
    - out/gh/gh_results.xlsx
    - data/gh/hg_best_known.xlsx (aunque sea TSV renombrado).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"[ERROR] ({context}) No existe el archivo: {path}")

    # 1) Intentar como Excel
    try:
        df = pd.read_excel(path)
        print(f"[INFO] ({context}) Leído como Excel: {path}")
        return df
    except Exception as e_xlsx:
        print(
            f"[WARN] ({context}) No se pudo leer {path} como Excel ({e_xlsx}), "
            "intentando CSV/TSV..."
        )

    # 2) Intentar como CSV "normal"
    try:
        df = pd.read_csv(path)
    except Exception as e_csv:
        raise RuntimeError(
            f"[ERROR] ({context}) No se pudo leer {path} ni como Excel ni como CSV: {e_csv}"
        )

    # 3) Si solo hay una columna y el header parece traer tabs, re-leer como TSV
    if len(df.columns) == 1 and "\t" in str(df.columns[0]):
        print(f"[INFO] ({context}) Detectado header con tabs, releyendo como TSV...")
        df = pd.read_csv(path, sep="\t")

    print(f"[INFO] ({context}) Leído como tabla de texto: {path}")
    return df


# -----------------------------
# Carga y normalización de datos
# -----------------------------

MY_GROUP_COL = "group"          # HG_200 / HG_400
MY_INST_COL = "instance"
MY_DIST_COL = "best_distance"

REF_INST_COL = "instance"
REF_DIST_COL = "best_distance_ref"


def _load_my_results(my_results_path: Path) -> pd.DataFrame:
    """
    Espera un gh_results.xlsx creado, por ejemplo, por gh_build_results.py
    con columnas: group, instance, filename, best_distance, ...
    """
    df = _read_any_table(my_results_path, context="my-results")

    rename = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("group", "grupo"):
            rename[c] = MY_GROUP_COL
        elif cl in ("instance", "instancia", "name"):
            rename[c] = MY_INST_COL
        elif cl in ("best_distance", "distance", "total_distance", "best_dist"):
            rename[c] = MY_DIST_COL

    if rename:
        df = df.rename(columns=rename)

    required = {MY_GROUP_COL, MY_INST_COL, MY_DIST_COL}
    if not required.issubset(df.columns):
        raise RuntimeError(
            f"[ERROR] (my-results) Se esperaban columnas {required} en {my_results_path}. "
            f"Columnas encontradas: {list(df.columns)}"
        )

    df = df[[MY_GROUP_COL, MY_INST_COL, MY_DIST_COL]].copy()
    df[MY_GROUP_COL] = df[MY_GROUP_COL].astype(str).str.strip()
    df[MY_INST_COL] = df[MY_INST_COL].astype(str).str.strip()
    df[MY_DIST_COL] = df[MY_DIST_COL].astype(float)

    return df


def _load_best_known(best_known_path: Path) -> pd.DataFrame:
    df = _read_any_table(best_known_path, context="best-known")

    rename = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("instance", "instancia", "name"):
            rename[c] = REF_INST_COL
        elif cl in ("best_distance_ref", "best_distance", "distance", "distancia"):
            rename[c] = REF_DIST_COL

    if rename:
        df = df.rename(columns=rename)

    if REF_INST_COL not in df.columns or REF_DIST_COL not in df.columns:
        raise RuntimeError(
            f"[ERROR] (best-known) El archivo {best_known_path} debe tener al menos "
            f"dos columnas: instancia y distancia (p.ej. 'instance', 'best_distance_ref'). "
            f"Columnas encontradas: {list(df.columns)}"
        )

    df = df[[REF_INST_COL, REF_DIST_COL]].copy()
    df[REF_INST_COL] = df[REF_INST_COL].astype(str).str.strip()
    df[REF_DIST_COL] = df[REF_DIST_COL].astype(float)

    return df


# -----------------------------
# Gráfico de comparación
# -----------------------------

def _plot_distance_compare_group(df_group: pd.DataFrame, group_name: str, out_png: Path):
    """
    Misma lógica que en Solomon, pero filtrado por grupo (HG_200, HG_400).
    """
    if df_group.empty:
        print(f"[WARN] Grupo {group_name} vacío, no se genera gráfico.")
        return

    df_plot = df_group.sort_values("instance_my").reset_index(drop=True)
    x = np.arange(len(df_plot))
    width = 0.4

    fig, ax = plt.subplots(figsize=(max(6, len(df_plot) * 0.35), 5))

    ax.bar(
        x - width / 2,
        df_plot["best_distance_my"],
        width=width,
        label="Mi modelo",
    )

    ax.bar(
        x + width / 2,
        df_plot["best_distance_ref"],
        width=width,
        label="Mejor conocido",
        hatch="///",
        alpha=0.8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["instance_my"], rotation=90)
    ax.set_ylabel("Distancia total")
    ax.set_title(f"GH {group_name}: distancia total\nMi modelo vs mejor conocido")
    ax.legend()
    ax.grid(axis="y", linestyle="--", linewidth=0.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[INFO] Gráfico (grupo {group_name}) guardado en: {out_png}")


def run_compare(my_results_path: Path, best_known_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    df_my = _load_my_results(my_results_path)
    df_ref = _load_best_known(best_known_path)

    # Renombrar para merge
    df_my = df_my.rename(
        columns={
            MY_GROUP_COL: "group",
            MY_INST_COL: "instance_my",
            MY_DIST_COL: "best_distance_my",
        }
    )
    df_ref = df_ref.rename(
        columns={
            REF_INST_COL: "instance_ref",
            REF_DIST_COL: "best_distance_ref",
        }
    )

    df_my["key"] = df_my["instance_my"].str.upper().str.strip()
    df_ref["key"] = df_ref["instance_ref"].str.upper().str.strip()

    df_merged = pd.merge(df_my, df_ref, on="key", how="inner")

    if df_merged.empty:
        raise RuntimeError(
            "[ERROR] No se logró emparejar ninguna instancia entre "
            f"{my_results_path} y {best_known_path}. Revisa los nombres."
        )

    print(f"[INFO] Instancias emparejadas (GH): {len(df_merged)}")

    df_merged["gap_percent"] = (
        (df_merged["best_distance_my"] - df_merged["best_distance_ref"])
        / df_merged["best_distance_ref"]
        * 100.0
    )

    out_xlsx = out_dir / "gh_compare_merged.xlsx"
    df_merged.to_excel(out_xlsx, index=False)
    print(f"[INFO] Tabla combinada GH guardada en: {out_xlsx}")

    # Un gráfico por grupo (HG_200, HG_400, etc.)
    for group_name, df_g in df_merged.groupby("group"):
        out_png = out_dir / f"gh_distance_compare_{group_name}.png"
        _plot_distance_compare_group(df_g, group_name, out_png)

        mean_gap = df_g["gap_percent"].mean()
        print(f"[INFO] Gap promedio grupo {group_name} = {mean_gap:.2f} %")


def main():
    parser = argparse.ArgumentParser(
        description="Comparación de distancias GH: mi modelo vs mejor conocido."
    )
    parser.add_argument(
        "--my-results",
        type=str,
        required=True,
        help="Ruta a gh_results.xlsx (tu resumen, por ejemplo generado por gh_build_results.py).",
    )
    parser.add_argument(
        "--best-known",
        type=str,
        required=True,
        help="Ruta a hg_best_known.xlsx (o .csv/.tsv con mejores conocidos).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out/gh/compare",
        help="Carpeta de salida para gráficos y merged.xlsx.",
    )

    args = parser.parse_args()

    my_results_path = Path(args.my_results)
    best_known_path = Path(args.best_known)
    out_dir = Path(args.out_dir)

    run_compare(my_results_path, best_known_path, out_dir)


if __name__ == "__main__":
    main()

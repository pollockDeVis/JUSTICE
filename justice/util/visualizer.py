"""
This module contains methods to visualize different kinds of output data from the JUSTICE model.
"""

from __future__ import annotations
from ema_workbench.analysis import plotting, Density, parcoords
from matplotlib.colors import to_rgba
import textwrap
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
import pandas as pd
import numpy as np
import seaborn as sns
from pathlib import Path
import os
from matplotlib.lines import Line2D
from justice.util.model_time import TimeHorizon
from justice.util.enumerations import *
from justice.util.regional_configuration import (
    justice_region_aggregator,
    get_region_mapping,
)
import pickle
from justice.util.data_loader import DataLoader
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler
import json
import pycountry
import plotly.express as px
import plotly.graph_objects as go
import re
from textwrap import fill
from typing import Dict, List
from typing import Iterable
from typing import Sequence, Mapping
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap

import plotly.colors as pc
from matplotlib.patches import PathPatch
import matplotlib.path as mpath
from justice.util.regional_configuration import build_macro_region_mapping
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

# =============================================================================


def load_regional_uncertainty_shares(
    base_dir: str,
    stat: str = "raw",
    model_type: str = "final",
    years: Iterable[int] = (2030, 2050, 2070, 2100),
    FEATURE_ORDER=["Scenario", "Regret", "Welfare", "Optimization", "Sample"],
) -> pd.DataFrame:
    base = Path(base_dir) / "regional" / stat.lower()
    if not base.exists():
        raise FileNotFoundError(f"Directory not found: {base}")

    kind = "shap_full" if model_type == "final" else "shap_cv"
    pattern = re.compile(rf"^(?P<region>.+)_(?P<year>\d{{4}})_{kind}\.csv$")

    records = []
    for csv_path in base.glob("*.csv"):
        m = pattern.match(csv_path.name)
        if not m:
            continue

        region_slug = m.group("region")
        year = int(m.group("year"))
        if year not in years:
            continue

        df = pd.read_csv(csv_path)
        if not {"Feature", "Importance"}.issubset(df.columns):
            print(f"[warn] '{csv_path}' missing required columns. Skipping.")
            continue

        s = df.set_index("Feature")["Importance"]
        s = s.reindex(FEATURE_ORDER, fill_value=0.0)
        total = s.sum()
        if total <= 0:
            continue

        shares = s / total
        records.append(
            {
                "Region": region_slug,
                "Year": year,
                "Normative": float(shares[["Regret", "Welfare", "Optimization"]].sum()),
                "Deep": float(shares["Scenario"]),
                "Stochastic": float(shares["Sample"]),
                "Scenario": float(shares["Scenario"]),
                "Regret": float(shares["Regret"]),
                "Welfare": float(shares["Welfare"]),
                "Optimization": float(shares["Optimization"]),
                "Sample": float(shares["Sample"]),
            }
        )

    shares_df = pd.DataFrame(records)
    if shares_df.empty:
        raise ValueError("No valid regional CSVs found. Check paths/stat/model_type.")
    return shares_df


# =============================================================================
# 2. Ternary background + color mixing
# =============================================================================
def mix_color(
    normative,
    deep,
    stochastic,
    base_colors=np.array(
        [
            [1.0, 0.0, 1.0],  # Normative → magenta
            [1.0, 1.0, 0.0],  # Deep      → yellow
            [0.0, 1.0, 1.0],  # Stochastic→ cyan
        ]
    ),
    as_hex=True,
):
    weights = np.array([normative, deep, stochastic], dtype=float)
    total = weights.sum()
    if total <= 0:
        raise ValueError("Normative + Deep + Stochastic must be positive.")
    weights /= total
    rgb = np.clip(weights @ base_colors, 0, 1)
    return mcolors.to_hex(rgb) if as_hex else rgb


def quantize_simplex(n, d, s, scale=8):
    """Snap (n, d, s) onto a discrete ternary lattice with step size 1/scale."""
    weights = np.array([n, d, s], dtype=float)
    total = weights.sum()
    if total <= 0:
        raise ValueError("Normative + Deep + Stochastic must be positive.")
    weights /= total

    scaled = weights * scale
    base = np.floor(scaled)
    remainder = scale - int(base.sum())

    if remainder > 0:
        frac = scaled - base
        for idx in np.argsort(-frac):
            if remainder == 0:
                break
            base[idx] += 1
            remainder -= 1
    elif remainder < 0:
        frac = scaled - base
        for idx in np.argsort(frac):
            if remainder == 0:
                break
            base[idx] -= 1
            remainder += 1

    snapped = base / scale
    snapped /= snapped.sum()
    return snapped


def barycentric_to_cartesian(normative, deep, stochastic):
    x = stochastic + 0.5 * normative
    y = (np.sqrt(3) / 2.0) * normative
    return x, y


def build_triangular_mesh(scale):
    bary_coords = []
    cart_coords = []
    idx_lookup = {}
    idx = 0
    for i in range(scale + 1):
        for j in range(scale + 1 - i):
            k = scale - i - j
            n = i / scale
            d = j / scale
            s = k / scale
            bary_coords.append(np.array([n, d, s]))
            cart_coords.append(barycentric_to_cartesian(n, d, s))
            idx_lookup[(i, j)] = idx
            idx += 1

    triangles = []
    for i in range(scale):
        for j in range(scale - i):
            p0 = idx_lookup[(i, j)]
            p1 = idx_lookup[(i + 1, j)]
            p2 = idx_lookup[(i, j + 1)]
            triangles.append((p0, p1, p2))
            if i + j < scale - 1:
                p3 = idx_lookup[(i + 1, j + 1)]
                triangles.append((p1, p3, p2))
    return bary_coords, cart_coords, triangles


def draw_ternary_background(
    scale=8,
    base_colors=np.array(
        [
            [1.0, 0.0, 1.0],  # Normative → magenta
            [1.0, 1.0, 0.0],  # Deep      → yellow
            [0.0, 1.0, 1.0],  # Stochastic→ cyan
        ]
    ),
    ax=None,
    annotate=False,
):
    bary_coords, cart_coords, triangles = build_triangular_mesh(scale)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 6))
    else:
        fig = ax.figure

    patches = []
    colors = []
    for tri in triangles:
        verts = [cart_coords[idx] for idx in tri]
        centroid = np.mean([bary_coords[idx] for idx in tri], axis=0)
        face_color = mix_color(*centroid, base_colors=base_colors, as_hex=False)
        patches.append(Polygon(verts))
        colors.append(face_color)

        if annotate:
            cx, cy = barycentric_to_cartesian(*centroid)
            ax.text(
                cx,
                cy,
                f"{centroid[0]:.2f}\n{centroid[1]:.2f}\n{centroid[2]:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="black",
            )

    pcoll = PatchCollection(patches, facecolors=colors, edgecolors="k", linewidths=0.3)
    ax.add_collection(pcoll)

    boundary = np.array(
        [
            barycentric_to_cartesian(0, 0, 1),
            barycentric_to_cartesian(0, 1, 0),
            barycentric_to_cartesian(1, 0, 0),
            barycentric_to_cartesian(0, 0, 1),
        ]
    )
    ax.plot(boundary[:, 0], boundary[:, 1], color="black", linewidth=1.25)

    for i in range(1, scale):
        t = i / scale
        p1 = barycentric_to_cartesian(t, 0, 1 - t)
        p2 = barycentric_to_cartesian(t, 1 - t, 0)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="white", alpha=0.6, linewidth=0.8)
        p1 = barycentric_to_cartesian(0, t, 1 - t)
        p2 = barycentric_to_cartesian(1 - t, t, 0)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="white", alpha=0.6, linewidth=0.8)
        p1 = barycentric_to_cartesian(0, 1 - t, t)
        p2 = barycentric_to_cartesian(1 - t, 0, t)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="white", alpha=0.6, linewidth=0.8)

    ax.text(
        0.5, np.sqrt(3) / 2 + 0.04, "Normative", ha="center", va="bottom", fontsize=12
    )
    ax.text(-0.04, -0.03, "Deep", ha="right", va="top", fontsize=12)
    ax.text(1.04, -0.03, "Stochastic", ha="left", va="top", fontsize=12)

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, np.sqrt(3) / 2 + 0.08)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def add_regions_to_ternary(
    ax,
    df_year: pd.DataFrame,
    scale: int = 8,
    quantize: bool = True,
    annotate: bool = False,
    marker_size: float = 18,
    jitter_strength: float = 0.02,
    random_state: int = 0,
):
    rng = np.random.default_rng(random_state) if jitter_strength > 0 else None

    for _, row in df_year.iterrows():
        n, d, s = row["Normative"], row["Deep"], row["Stochastic"]
        if quantize:
            n, d, s = quantize_simplex(n, d, s, scale=scale)

        weights = np.array([n, d, s], dtype=float)
        if jitter_strength > 0:
            noise = rng.normal(scale=jitter_strength, size=3)
            weights = np.clip(weights + noise, 1e-6, None)
            weights /= weights.sum()

        x, y = barycentric_to_cartesian(*weights)
        ax.scatter(
            x,
            y,
            s=marker_size,
            marker="X",
            color="black",
            edgecolor="none",
        )

        if annotate:
            label = row["Region"].replace("_", " ")
            ax.text(
                x, y, label, fontsize=4, ha="left", va="top"
            )  # ha and va mean horizontalalignment and verticalalignment


# =============================================================================
# 3. Choropleth helpers
# =============================================================================
def hex_to_rgb(hex_color: str) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgb({r},{g},{b})"


def build_choropleth(
    df_year: pd.DataFrame,
    region_to_iso_path: str,
    scale: int = 8,
    quantize: bool = True,
    projection_type: str = "equal earth",
) -> go.Figure:
    with open(region_to_iso_path, "r", encoding="utf-8") as f:
        region_to_iso = json.load(f)

    rows = []
    missing_regions = []

    for _, row in df_year.iterrows():
        label = row["Region"].replace("_", " ")
        if label not in region_to_iso:
            missing_regions.append(label)
            continue

        n, d, s = row["Normative"], row["Deep"], row["Stochastic"]
        if quantize:
            n, d, s = quantize_simplex(n, d, s, scale=scale)
        color_hex = mix_color(n, d, s, as_hex=True)

        for iso3 in region_to_iso[label]:
            if iso3 == "ATA":
                continue  # skip Antarctica
            rows.append(
                {
                    "iso_a3": iso3,
                    "macro_region": label,
                    "Normative": n,
                    "Deep": d,
                    "Stochastic": s,
                    "color_hex": color_hex,
                }
            )

    if missing_regions:
        print("[warn] Regions missing in JSON:", ", ".join(missing_regions))

    map_df = pd.DataFrame(rows)
    if map_df.empty:
        raise ValueError("No regions found for this year that match the JSON mapping.")

    unique_regions = map_df["macro_region"].unique()
    region_to_idx = {reg: idx for idx, reg in enumerate(unique_regions)}
    map_df["region_idx"] = map_df["macro_region"].map(region_to_idx)

    n_regions = len(unique_regions)
    colorscale = []
    for region in unique_regions:
        idx = region_to_idx[region]
        start = idx / n_regions
        end = (idx + 1) / n_regions
        color_rgb = hex_to_rgb(
            map_df.loc[map_df["macro_region"] == region, "color_hex"].iloc[0]
        )
        colorscale.append([start, color_rgb])
        colorscale.append([end, color_rgb])

    choropleth = go.Choropleth(
        locations=map_df["iso_a3"],
        z=map_df["region_idx"],
        text=map_df["macro_region"],
        hovertemplate="<b>%{text}</b><extra></extra>",
        colorscale=colorscale,
        showscale=False,
        marker=dict(line=dict(color="rgba(255,255,255,0.7)", width=0.4)),
    )

    fig = go.Figure(data=choropleth)
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="#f8f8f8",
        plot_bgcolor="#f8f8f8",
        margin=dict(l=0, r=0, t=0, b=0),
        geo=dict(
            projection=dict(type=projection_type),
            showframe=False,
            showcoastlines=False,
            bgcolor="#f8f8f8",
            landcolor="#f8f8f8",
        ),
    )
    return fig


# =============================================================================
# 4. Master routine
# =============================================================================
def generate_uncertainty_visualizations(
    base_dir: str,
    region_mapping_path: str,
    stat: str = "raw",
    model_type: str = "final",
    years: Iterable[int] = (2030, 2050, 2070, 2100),
    ternary_scale: int = 8,
    quantize: bool = True,
    annotate_points: bool = False,
    marker_size: float = 18,
    jitter_strength: float = 0.02,
    random_state: int = 0,
    output_dir: str = "fig_ternary_choropleth",
):
    shares_df = load_regional_uncertainty_shares(
        base_dir=base_dir,
        stat=stat,
        model_type=model_type,
        years=years,
    )

    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="white")

    results = {}
    last_map = None
    for yr in years:
        df_year = shares_df[shares_df["Year"] == yr]
        if df_year.empty:
            print(f"[warn] No data for year {yr}. Skipping.")
            continue

        fig_tern, ax_tern = draw_ternary_background(scale=ternary_scale)
        add_regions_to_ternary(
            ax_tern,
            df_year,
            scale=ternary_scale,
            quantize=quantize,
            annotate=annotate_points,
            marker_size=marker_size,
            jitter_strength=jitter_strength,
            random_state=random_state,
        )
        ax_tern.set_title(f"Regional Uncertainty Composition — {yr}")
        ternary_path = output_base / f"ternary_{yr}.svg"
        fig_tern.savefig(ternary_path, dpi=300, bbox_inches="tight")
        plt.close(fig_tern)

        fig_map = build_choropleth(
            df_year,
            region_to_iso_path=region_mapping_path,
            scale=ternary_scale,
            quantize=quantize,
        )
        svg_map_path = output_base / f"choropleth_{yr}.svg"
        fig_map.write_image(str(svg_map_path), format="svg", width=800, height=600)

        results[yr] = {"ternary": ternary_path, "choropleth": svg_map_path}
        last_map = fig_map

    return last_map, results


def plot_grouped_stacked_feature_importance_from_csvs(
    base_dir,
    scope="global",
    stat="mean",
    model_type="final",
    years=(2030, 2050, 2070, 2100),
    region=None,
    output_file=None,
    normalized=True,
    figsize=(9, 4),
    bar_width=1.0,
    legend_fontsize=9,
    feature_colors=None,
    feature_order=None,
    group_map: Dict[str, List[str]] = None,
    group_colors: Dict[str, str] = None,
    # Default feature order and colors if no grouping is provided
    FEATURE_ORDER=["Scenario", "Regret", "Welfare", "Optimization", "Sample"],
    FEATURE_COLORS={
        "Scenario": "#8da0cb",
        "Regret": "#b2e2e2",
        "Welfare": "#66c2a4",
        "Optimization": "#238b45",
        "Sample": "#fc8d62",
    },
    # Default colors for grouped bars; feel free to tweak
    GROUP_COLORS={
        "Deep Uncertainty": "#8da0cb",
        "Normative Uncertainty": "#238b45",
        "Stochastic Uncertainty": "#fc8d62",
    },
):
    """
    Builds a stacked bar chart with one bar per year from saved SHAP CSVs.
    If `group_map` is provided, features are aggregated by group and the legend
    shows entries like "Deep Uncertainty (Scenario)".
    """
    # Ensure years are integers and not floats
    years = [int(yr) for yr in years]

    year_order = list(years)
    feature_order = feature_order if feature_order is not None else FEATURE_ORDER
    feature_colors = feature_colors if feature_colors is not None else FEATURE_COLORS

    kind = "shap_full" if model_type == "final" else "shap_cv"
    root = Path(base_dir) / scope.lower() / stat.lower()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    def read_importance_csv(path: Path):
        if not path.exists():
            return None
        df = pd.read_csv(path)
        if not {"Feature", "Importance"}.issubset(df.columns):
            raise ValueError(f"{path} must contain 'Feature' and 'Importance' columns")
        s = df.set_index("Feature")["Importance"]
        return s.reindex(feature_order, fill_value=0.0)

    sns.set_theme(style="white")

    if group_map:
        # Reverse map: feature → group name
        feat_to_group = {
            feat: group for group, feats in group_map.items() for feat in feats
        }
        group_feat_counts = {group: len(feats) for group, feats in group_map.items()}

        # Preserve feature_order for stacking; use feature_colors for exact colors
        sub_feature_order = [f for f in feature_order if f in feat_to_group]
        sub_feature_colors = {
            feat: feature_colors.get(feat, "#999999") for feat in sub_feature_order
        }
        sub_legend_labels = {
            feat: (
                f"{feat_to_group[feat]} — {feat}"
                if group_feat_counts[feat_to_group[feat]] > 1
                else feat_to_group[feat]
            )
            for feat in sub_feature_order
        }

        def transform_df(df_plot):
            return (
                df_plot,
                sub_feature_order,
                sub_feature_colors,
                sub_legend_labels,
                group_map,
            )

    else:

        def transform_df(df_plot):
            return df_plot, feature_order, feature_colors, None, None

    def plot_df(raw_df, title=None, outfile=None):
        df_plot = raw_df.copy()
        df_plot["Year"] = pd.Categorical(
            df_plot["Year"], categories=year_order, ordered=True
        )
        df_plot = df_plot.sort_values("Year")

        df_stack, stack_order, colors_map, legend_labels, legend_features = (
            transform_df(df_plot)
        )

        fig, ax = plt.subplots(figsize=figsize)
        x_pos = np.arange(len(df_stack))
        bottoms = np.zeros(len(df_stack))

        for key in stack_order:
            values = df_stack[key].to_numpy()
            ax.bar(
                x_pos,
                values,
                width=bar_width,
                bottom=bottoms,
                color=colors_map.get(key, "#999999"),
                label=legend_labels[key] if legend_labels else key,
                align="center",
            )
            bottoms += values

        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(y) for y in df_stack["Year"]])
        ax.set_xlim(-0.5, len(df_stack) - 0.5)
        ax.margins(x=0)
        sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
        ax.set_xlabel("")
        ax.set_ylabel("Importance" + (" (normalized)" if normalized else ""))
        if title:
            ax.set_title(title)

        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ordered_handles = [unique[lbl] for lbl in labels if lbl in unique]
        ax.legend(
            ordered_handles,
            [lbl for lbl in labels if lbl in unique],
            frameon=False,
            fontsize=legend_fontsize,
            ncol=1,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
        )

        if outfile:
            print(f"[info] Saving figure to {outfile}")
            Path(outfile).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(outfile, dpi=300, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()

        return fig

    if scope.lower() == "global":
        rows = []
        for yr in year_order:
            fpath = root / f"global_{yr}_{kind}.csv"
            s = read_importance_csv(fpath)
            if s is None:
                continue
            rows.append(
                {"Year": yr, **{feat: float(s[feat]) for feat in feature_order}}
            )

        if not rows:
            raise FileNotFoundError(
                f"No CSVs found for scope=global, stat={stat}, kind={kind} in {root}"
            )

        df_plot = pd.DataFrame(rows)
        fig = plot_df(df_plot, outfile=output_file)
        return {"data": df_plot, "figure": fig}

    pattern = re.compile(rf"^(?P<region>.+)_(?P<year>\d{{4}})_{kind}\.csv$")
    files = [p for p in root.glob("*.csv") if p.is_file()]
    region_set = set()
    for p in files:
        m = pattern.match(p.name)
        if not m:
            continue
        yy = int(m.group("year"))
        if yy in years:
            region_set.add(m.group("region"))

    region_list = [region] if region else sorted(region_set)
    if not region_list:
        raise FileNotFoundError(
            f"No regional CSVs found for stat={stat}, kind={kind} in {root}"
        )

    figs = {}
    all_rows = []

    for rgn in region_list:
        rows = []
        for yr in year_order:
            fpath = root / f"{rgn}_{yr}_{kind}.csv"
            s = read_importance_csv(fpath)
            if s is None:
                continue
            rows.append(
                {
                    "Region": rgn,
                    "Year": yr,
                    **{feat: float(s[feat]) for feat in feature_order},
                }
            )
        if not rows:
            continue

        df_plot = pd.DataFrame(rows)
        title = rgn.replace("_", " ")
        out = None
        if output_file:
            outpath = Path(output_file)
            out = str(Path(outpath.parent) / f"{outpath.stem}_{rgn}{outpath.suffix}")

        fig = plot_df(df_plot, title=title, outfile=out)
        figs[rgn] = fig
        all_rows.append(df_plot)

    df_all = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    return {"data": df_all, "figure": figs}


def render_all_grouped_stacked_charts(
    base_dir,
    scope="global",
    stat="mean",
    model_type="final",
    years=(2030, 2050, 2070, 2100),
    output_dir=None,
    normalized=True,
    figsize=(9, 6),
    legend_fontsize=9,
    bar_width=1.0,
    group_map: Dict[str, List[str]] = None,
):
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    kwargs = dict(
        base_dir=base_dir,
        stat=stat,
        model_type=model_type,
        years=years,
        output_file=None if output_dir is None else "",
        normalized=normalized,
        figsize=figsize,
        legend_fontsize=legend_fontsize,
        bar_width=bar_width,
        group_map=group_map,
    )
    if scope.lower() == "global":
        outfile = (
            None
            if output_dir is None
            else str(Path(output_dir) / f"global_{stat}_{model_type}_stacked.svg")
        )
        kwargs["scope"] = "global"
        kwargs["output_file"] = outfile
        return plot_grouped_stacked_feature_importance_from_csvs(**kwargs)
    else:
        outfile = (
            None
            if output_dir is None
            else str(Path(output_dir) / f"regional_{stat}_{model_type}_stacked.svg")
        )
        kwargs["scope"] = "regional"
        kwargs["output_file"] = outfile
        return plot_grouped_stacked_feature_importance_from_csvs(**kwargs)


def plot_emission_control_rate(
    data_files,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    viz_end_year=2100,
    variable_name="constrained_emission_control",
    output_path=None,
    saving=False,
    show_max_line=False,
    show_top_10_regions=False,
    region_dict_path="data/input/9_regions.json",
    rice_50_region_dict_path="data/input/rice50_regions_dict.json",
    rice_50_names_path="data/input/rice50_region_names.json",
):
    """
    Plots the emission control rate for the given list of data files.

    Args:
        data_files (list): List of paths to the numpy files containing the data.
        start_year (int): The start year for the model time horizon.
        end_year (int): The end year for the model time horizon.
        data_timestep (int): The data time step, default is 5.
        timestep (int): The time step for year-to-timestep conversion, default is 1.
    """

    with open(region_dict_path, "r") as f:
        region_dict = json.load(f)

    with open(rice_50_region_dict_path, "r") as f:
        rice_50_region_dict = json.load(f)

    with open(rice_50_names_path, "r") as f:
        rice_50_names = json.load(f)

    for idx, data_file in enumerate(data_files):
        print("Loading data from: ", data_file)
        # Load the data
        data = np.load(data_file)

        # Check shape of data
        if len(data.shape) == 3:
            print("Average across the last dimension")
            data = np.mean(data, axis=2)

        # Initialize TimeHorizon and DataLoader
        time_horizon = TimeHorizon(
            start_year=start_year,
            end_year=end_year,
            data_timestep=data_timestep,
            timestep=timestep,
        )
        list_of_years = time_horizon.model_time_horizon

        data_loader = DataLoader()
        region_list = data_loader.REGION_LIST

        # Convert the data to a dataframe with list_of_years as columns and region_list as index
        data = pd.DataFrame(data, columns=list_of_years, index=region_list)

        data = process_data_for_stacked_area_plot(
            data,
            variable_name=variable_name,
            visualization_start_year=2015,
            visualization_end_year=2100,
            start_year=2015,
            end_year=2300,
            data_timestep=5,
            timestep=1,
            region_dict=region_dict,
            rice_50_names=rice_50_names,
            rice_50_region_dict=rice_50_region_dict,
        )

        fig = px.line(data, x="Year", y=variable_name, color="RICE50_Region_Names")

        # # Update layout for better visualization
        fig.update_layout(
            title=" ",
            xaxis_title="Year",
            yaxis_title="Emission Control Rate",
            template="plotly_white",
            height=600,
            width=1200,
        )

        # Hide the legend
        fig.update_layout(showlegend=False)

        if show_max_line:
            # Query the emission control
            query_string = f"Year == {viz_end_year}"
            sorted_data = data.query(query_string)
            # Sort regions based on the emission control rate in descending order
            sorted_data = sorted_data.sort_values(by=variable_name, ascending=False)

            # Get the maximum value of the emission control rate from sorted data
            max_value = sorted_data[variable_name].max()

        if show_top_10_regions:

            # extract the top 10 region from RICE50_Region_Names columns
            top_10_regions = sorted_data["RICE50_Region_Names"].head(10)

            # Convert the top 10 regions to a list
            top_10_regions = top_10_regions.tolist()

            # Add annotations for the top 10 regions
            for idx, region in enumerate(reversed(top_10_regions)):
                fig.add_annotation(
                    x=2110, y=(idx / 10 + 0.1), text=region, showarrow=False
                )

            # Show the max value as an annotation and draw a horizontal line
            fig.add_shape(
                type="line",
                x0=2015,
                y0=max_value,
                x1=2100,
                y1=max_value,
                line=dict(color="red", width=1, dash="dash"),
            )

            # Add annotation for the max value
            fig.add_annotation(
                x=2110,
                y=1.1,
                text="Top 10 Regions",
                # Update the font color
                font=dict(color="red"),
                showarrow=False,
            )

            fig.add_annotation(
                x=2020, y=1.03, text=f"Max EC: {max_value:.2f}", showarrow=False
            )

        if saving:
            # Save the plot as a png file
            fig.write_image(
                output_path + f"/{data_file.split('/')[-1].split('.')[0]}.svg"
            )
            # Save it as html file
            # fig.write_html(
            #     output_path + f"/{data_file.split('/')[-1].split('.')[0]}.html"
            # )

        fig.show()
    return fig, data


def plot_emissions_comparison_with_boxplots(
    data_paths,  # List of paths for the data
    start_year,
    end_year,
    data_timestep,
    timestep,
    visualization_start_year,
    visualization_end_year,
    yaxis_range,
    opacity,
    plot_title,
    xaxis_title,
    yaxis_title,
    template,
    width,
    height,
    baseline_path=None,
    colors=["coral", "lightgreen"],
    median_colors=["red", "green"],
    baseline_color="gray",
    fontsize=18,
    column_widths=[0.8, 0.2],
    output_path=None,
    saving=False,
    show_min_max=True,
):

    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    # Load baseline data if provided
    if baseline_path:
        baseline = np.load(baseline_path)
        if len(baseline.shape) == 3:
            baseline = np.sum(baseline, axis=0)
        baseline = pd.DataFrame(baseline.T, columns=list_of_years)
        baseline = baseline.loc[:, visualization_start_year:visualization_end_year]
        baseline = baseline.T
        baseline = baseline.mean(axis=1)

    # Load the data and create dataframes
    data_frames = []
    for path in data_paths:
        filetype = os.path.splitext(path)[1]
        if filetype == ".npy":
            data = np.load(path)
        elif filetype == ".pkl":
            with open(path, "rb") as f:
                data = pickle.load(f)
        elif filetype == ".csv":
            data = pd.read_csv(path)

        # Only sum over regions if the data is 3D
        if len(data.shape) == 3:
            data = np.sum(data, axis=0)

        data = data.T
        df = pd.DataFrame(data, columns=list_of_years).loc[
            :, visualization_start_year:visualization_end_year
        ]
        data_frames.append(df.T)

    # Create subplots: 1 row, 2 columns
    fig = make_subplots(
        rows=1, cols=2, column_widths=column_widths, subplot_titles=[plot_title, " "]
    )

    # Loop through data frames and add subplots for each
    for idx, emissions in enumerate(data_frames):
        color = colors[idx]
        median_color = median_colors[idx]

        # Calculate the percentiles
        max_percentile = np.percentile(emissions, 100, axis=1)
        min_percentile = np.percentile(emissions, 0, axis=1)
        p75 = np.percentile(emissions, 75, axis=1)
        p25 = np.percentile(emissions, 25, axis=1)

        # Add traces for the envelopes
        if show_min_max:
            fig.add_trace(
                go.Scatter(
                    x=emissions.index,
                    y=max_percentile,
                    mode="lines",
                    line=dict(color=color, width=0.5),
                    fill=None,
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

            fig.add_trace(
                go.Scatter(
                    x=emissions.index,
                    y=min_percentile,
                    mode="lines",
                    line=dict(color=color, width=0.5),
                    fill="tonexty",
                    opacity=opacity * 0.01,  # make it more transparent
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

        # Add traces for the 25th to 75th percentile envelope
        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=p75,
                mode="lines",
                line=dict(color=color, width=0.5),
                fill=None,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=p25,
                mode="lines",
                line=dict(color=color, width=0.5),
                fill="tonexty",
                opacity=opacity,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        # Add trace for the median emissions
        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=emissions.median(axis=1),
                mode="lines",
                line=dict(color=median_color, width=2),
                name=f"Median {idx+1}",
            ),
            row=1,
            col=1,
        )

        # Add box plot for the last year's data
        last_year_data = emissions.iloc[-1]
        filename = data_paths[idx].split("/")[-1].split(".")[0]
        # Now split the "_" and take the first part
        filename = filename.split("_")[0]
        fig.add_trace(
            go.Box(
                y=last_year_data,
                name=filename,
                marker=dict(color=median_color),
                width=0.1,
            ),
            row=1,
            col=2,
        )

    # Add baseline if provided
    if baseline_path:
        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=baseline,
                mode="lines",
                line=dict(color=baseline_color, width=2, dash="dash"),
                name="Baseline",
            ),
            row=1,
            col=1,
        )

    # Styling the box plots
    fig.update_traces(
        marker=dict(line=dict(width=0.3, color=baseline_color)), row=1, col=2
    )

    # Update layout
    fig.update_layout(
        title=plot_title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template=template,
        height=height,
        width=width,
    )

    # Align the y-axes for both subplots
    fig.update_yaxes(
        title_text=yaxis_title, range=yaxis_range, showgrid=False, row=1, col=1
    )
    fig.update_yaxes(
        range=yaxis_range, showticklabels=False, showgrid=False, row=1, col=2
    )

    # Update x-axis for the line plot
    fig.update_xaxes(title_text=xaxis_title, showgrid=False, row=1, col=1)

    # Update font size
    fig.update_layout(font=dict(size=fontsize))

    # Adjust the width of the first subplot (column=1) to be more than the second subplot (column=2)
    fig.update_layout(
        xaxis=dict(domain=[0, 0.8]),  # First subplot takes 80% of the width
        xaxis2=dict(
            domain=[0.95, 1]
        ),  # Second subplot takes the remaining 10% of the width
    )

    fig.update_xaxes(
        showline=True, linewidth=1, linecolor="black", ticks="outside", row=1, col=1
    )
    fig.update_yaxes(
        showline=True, linewidth=1, linecolor="black", ticks="outside", row=1, col=1
    )

    if saving:
        filename = "_".join(
            [os.path.splitext(os.path.basename(path))[0] for path in data_paths]
        )
        # Save the plot
        fig.write_image(f"{output_path}/{filename}.svg")

    return fig


def plot_median_emission_comparison_with_baseline(
    data_paths=[],
    labels=[],
    fill=["none", "none", "tozeroy"],
    path_to_output="./data/plots",
    xaxis_title=None,
    yaxis_title=None,
    linewidth=3,
    colour_palette=px.colors.qualitative.Dark2,
    template="plotly_white",
    yaxis_upper_limit=0.7,
    visualization_start_year=2025,
    visualization_end_year=2100,
    title_x=0.5,
    width=1000,
    height=800,
    fontsize=15,
    saving=False,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
):

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    data_frames = []
    for idx, path in enumerate(data_paths):
        filetype = os.path.splitext(path)[1]
        if filetype == ".npy":
            data = np.load(path)
        elif filetype == ".pkl":
            with open(path, "rb") as f:
                data = pickle.load(f)
        elif filetype == ".csv":
            data = pd.read_csv(path)

        # Check if data is 3D. Then take the mean across the first dimension
        if len(data.shape) == 3:
            data = np.sum(data, axis=0)

        data = data.T
        df = pd.DataFrame(data, columns=list_of_years).loc[
            :, visualization_start_year:visualization_end_year
        ]

        # Calculate the median across the rows
        median = df.median()

        data_frames.append(median)

    fig = go.Figure()
    # Enumerate through the data_frames and plot the line plots in the same figure
    for idx, median in enumerate(data_frames):
        line_dash = "dash" if idx == 0 else "solid"
        fig.add_trace(
            go.Scatter(
                x=median.index,
                y=median.values,
                fill=fill[idx],
                mode="lines",
                line=dict(
                    color=colour_palette[idx % len(colour_palette)],
                    width=linewidth,
                    dash=line_dash,
                ),
                name=labels[idx],
            )
        )

    # Set the chart title and axis labels
    fig.update_layout(
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        width=width,
        height=height,
        template=template,
        yaxis_range=[
            0.01,
            yaxis_upper_limit,
        ],  # 0.01 is purely cosmetic to avoid the y-axis starting at 0
        title_x=title_x,
        font=dict(size=fontsize),
    )

    # get rid of gridlines
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)

    # Show x and y axis line with ticks outside
    fig.update_xaxes(showline=True, linewidth=1, linecolor="black", ticks="outside")
    fig.update_yaxes(showline=True, linewidth=1, linecolor="black", ticks="outside")

    if saving:
        if not os.path.exists(path_to_output):
            os.makedirs(path_to_output)

        # Loop through labels and append them to the output file name
        output_file_name = "emission_comparison_" + "_".join(labels)
        fig.write_image(path_to_output + "/" + output_file_name + "colorblind" + ".svg")

    return fig, data_frames


def plot_comparison_with_boxplots(
    data_paths,
    labels,
    start_year,
    end_year,
    data_timestep,
    timestep,
    visualization_start_year,
    visualization_end_year,
    yaxis_range,
    plot_title,
    output_path,
    xaxis_title,
    yaxis_title,
    template,
    width,
    height,
    linecolors=["red", "green", "blue", "orange"],
    colors=[
        "rgba(255, 0, 0, 0.2)",
        "rgba(0, 128, 0, 0.2)",
        "rgba(0, 0, 255, 0.2)",
        "rgba(255, 165, 0, 0.2)",
    ],
    show_red_dashed_line=False,
    saving=False,
    fontsize=18,
    show_interquartile_range=True,
    first_plot_proportion=[0, 0.8],
    second_plot_proportion=[0.95, 1],
    transpose_data=True,
    show_min_max=True,
    dtick=1,  # Make Y axis label for every 1 unit
    output_name_suffix="",
):
    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    # Load the data and create dataframes
    data_frames = []
    for path in data_paths:
        filetype = os.path.splitext(path)[1]
        if filetype == ".npy":
            data = np.load(path)
        elif filetype == ".pkl":
            with open(path, "rb") as f:
                data = pickle.load(f)
        elif filetype == ".csv":
            data = pd.read_csv(path)
        # Check if data is 3D. Then take the mean across the first dimension
        if len(data.shape) == 3:
            print("Data is 3D")
            # Print shape of data
            print("Shape of data: ", data.shape)
            data = np.sum(data, axis=0)
            print("Shape of data after summing: ", data.shape)

        if transpose_data:
            data = data.T
        df = pd.DataFrame(data, columns=list_of_years).loc[
            :, visualization_start_year:visualization_end_year
        ]
        data_frames.append(df)

    # Function to calculate statistics
    def calc_stats(df):
        median = df.median(axis=0)
        min_vals = df.min(axis=0)
        max_vals = df.max(axis=0)
        percentile_25 = df.quantile(0.25, axis=0)
        percentile_75 = df.quantile(0.75, axis=0)
        return median, min_vals, max_vals, percentile_25, percentile_75

    # Calculate statistics for each dataframe
    stats = [calc_stats(df) for df in data_frames]

    # Create subplots: 1 row, 2 columns
    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.7, 0.3], subplot_titles=[plot_title, " "]
    )

    # Function to create traces for the line plot, including 25-75 envelope
    def add_traces(
        fig, median, min_vals, max_vals, p25, p75, name, color, linecolor, col
    ):
        fig.add_trace(
            go.Scatter(
                x=median.index,
                y=median.values,
                mode="lines",
                name=name,
                line=dict(color=linecolor),
            ),
            row=1,
            col=col,
        )
        if show_min_max:
            fig.add_trace(
                go.Scatter(
                    x=median.index,
                    y=max_vals.values,
                    mode="lines",
                    line=dict(width=0),
                    fillcolor=color,
                    showlegend=False,
                ),
                row=1,
                col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=median.index,
                    y=min_vals.values,
                    mode="lines",
                    fill="tonexty",
                    fillcolor=color,
                    line=dict(width=0),
                    showlegend=False,
                ),
                row=1,
                col=col,
            )

        if show_interquartile_range:
            # Add traces for the 25-75 percentile envelope
            fig.add_trace(
                go.Scatter(
                    x=median.index,
                    y=p75.values,
                    mode="lines",
                    line=dict(width=0),
                    fillcolor=color.replace("0.2", "0.5"),  # Make 25-75 more visible
                    showlegend=False,
                ),
                row=1,
                col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=median.index,
                    y=p25.values,
                    mode="lines",
                    fill="tonexty",
                    fillcolor=color.replace("0.2", "0.5"),
                    line=dict(width=0),
                    showlegend=False,
                ),
                row=1,
                col=col,
            )

    for i, (median, min_vals, max_vals, p25, p75) in enumerate(stats):
        add_traces(
            fig,
            median,
            min_vals,
            max_vals,
            p25,
            p75,
            labels[i],
            colors[i % len(colors)],
            linecolors[i % len(linecolors)],
            col=1,
        )

    # Extract the last column data for each dataframe
    last_year_data = [df.iloc[:, -1] for df in data_frames]

    # Add box plots as a second subplot
    for i, data in enumerate(last_year_data):
        fig.add_trace(
            go.Box(
                y=data,
                name=labels[i],
                marker=dict(
                    color=linecolors[i % len(linecolors)]
                ),  # Use corresponding color from linecolors
                width=0.2,  # Adjust width
            ),
            row=1,
            col=2,
        )

    # Add marker borders
    fig.update_traces(marker=dict(line=dict(width=0.3, color="gray")), row=1, col=2)

    # Add styling and labels for the box plot
    fig.update_yaxes(title_text=" ", range=yaxis_range, row=1, col=2)

    fig.update_yaxes(title_text=yaxis_title, range=yaxis_range, row=1, col=1)

    # Remove y axis labels for the box plot
    fig.update_yaxes(showticklabels=False, row=1, col=2)

    # Remove vertical gridlines for first subplot
    fig.update_xaxes(showgrid=False, title_text=xaxis_title, row=1, col=1)

    # Make Y axis label for every 1 unit
    fig.update_yaxes(tick0=0, dtick=dtick, row=1, col=1)

    if show_red_dashed_line:
        # Add a red dashed line at 2°C for reference
        fig.add_shape(
            dict(
                type="line",
                x0=-1,
                y0=2,
                x1=3.1,
                y1=2,
                line=dict(color="red", width=1, dash="dash"),
            ),
            row=1,
            col=2,
        )

        # Add red dashed line annotation to the first subplot
        fig.add_shape(
            dict(
                type="line",
                x0=2025,
                y0=2,
                x1=2100,
                y1=2,
                line=dict(color="red", width=1, dash="dash"),
            ),
            row=1,
            col=1,
        )

    # Update layout
    fig.update_layout(template=template, width=width, height=height)

    # Adjust the width of the first subplot (column=1) to be more than the second subplot (column=2)
    fig.update_layout(
        xaxis=dict(
            domain=first_plot_proportion
        ),  # First subplot takes 70% of the width first_plot_proportion=[0, 0.8]second_plot_proportion=[0.95, 1]
        xaxis2=dict(
            domain=second_plot_proportion  #
        ),  # Second subplot takes the remaining 25% of the width
    )

    # Update font size
    fig.update_layout(font=dict(size=fontsize))

    # Remove gridlines
    fig.update_xaxes(showgrid=False, row=1, col=1)
    fig.update_xaxes(showgrid=False, row=1, col=2)
    fig.update_yaxes(showgrid=False, row=1, col=1)
    fig.update_yaxes(showgrid=False, row=1, col=2)

    # Ticks
    fig.update_xaxes(
        showline=True, linewidth=1, linecolor="black", ticks="outside", row=1, col=1
    )
    fig.update_yaxes(
        showline=True, linewidth=1, linecolor="black", ticks="outside", row=1, col=1
    )

    if saving:
        filename = data_paths[0].split("/")[-1].split(".")[0] + "_" + output_name_suffix
        # Check if output path exists
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        # Save the plot
        fig.write_image(f"{output_path}/{filename}.svg")

    return fig


def plot_reevaluated_welfare(
    prioritarian_data_path,
    utilitarian_data_path,
    output_path,
    reevaluation="UTIL_PRIOR",
    scaling=False,
    saving=False,
):
    # Load the data
    prioritarian_data = pd.read_csv(prioritarian_data_path)
    utilitarian_data = pd.read_csv(utilitarian_data_path)

    prioritarian_pareto_set = prioritarian_data[
        ["welfare_utilitarian", "welfare_prioritarian"]
    ]
    utilitarian_pareto_set = utilitarian_data[
        ["welfare_utilitarian", "welfare_prioritarian"]
    ]

    # Combine the two dataframes for scaling. Essential to get the global min and max values
    combined_data = pd.concat([prioritarian_pareto_set, utilitarian_pareto_set])

    if scaling:
        # Normalize the columns based on the min and max values
        scaler = MinMaxScaler()
        # Fit the scaler on the data
        scaler.fit(combined_data)
        prioritarian_pareto_set = scaler.transform(prioritarian_pareto_set)
        utilitarian_pareto_set = scaler.transform(utilitarian_pareto_set)

        # Adjust the direction of the welfare columns
        prioritarian_pareto_set[:, 0] = 1 - prioritarian_pareto_set[:, 0]
        utilitarian_pareto_set[:, 0] = 1 - utilitarian_pareto_set[:, 0]

        prioritarian_pareto_set[:, 1] = 1 - prioritarian_pareto_set[:, 1]
        utilitarian_pareto_set[:, 1] = 1 - utilitarian_pareto_set[:, 1]

    else:
        prioritarian_pareto_set = prioritarian_pareto_set.values
        utilitarian_pareto_set = utilitarian_pareto_set.values

    fig = go.Figure()

    # Add traces for Prioritarian
    fig.add_trace(
        go.Scatter(
            x=prioritarian_pareto_set[:, 0],
            y=prioritarian_pareto_set[:, 1],
            mode="markers",
            name="Prioritarian",
            marker=dict(color="#8da0cb"),
        )
    )

    # Add traces for Utilitarian
    fig.add_trace(
        go.Scatter(
            x=utilitarian_pareto_set[:, 0],
            y=utilitarian_pareto_set[:, 1],
            mode="markers",
            name="Utilitarian",
            marker=dict(color="#fc8d62"),
        )
    )

    # Update layout
    fig.update_layout(
        title=" ",
        xaxis_title="Utilitarian Welfare",
        yaxis_title="Prioritarian Welfare",
        template="plotly_white",
        width=700,
        height=700,
    )
    # Remove the gridlines
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)

    # Add axis line with ticks
    fig.update_xaxes(
        showline=True,
        showticklabels=True,
        linewidth=1,
        linecolor="black",
        ticks="outside",
    )
    fig.update_yaxes(
        showline=True,
        showticklabels=True,
        linewidth=1,
        linecolor="black",
        ticks="outside",
    )

    if scaling:
        # Make x and y axis start from 0
        fig.update_xaxes(range=[0, 1])
        fig.update_yaxes(range=[0, 1])

    if saving:
        filename = (
            "REEVAL_"
            + reevaluation
            + "_"
            + utilitarian_data_path.split("/")[-1].split(".")[0]
            + "_vs_"
            + prioritarian_data_path.split("/")[-1].split(".")[0]
        )
        # Save the plot
        fig.write_image(f"{output_path}/{filename}.svg")

    # Show the figure
    fig.show()

    return utilitarian_data, prioritarian_data


def plot_sunburst(
    variable_name=None,
    path_to_data="data/reevaluation",
    path_to_output="./data/plots",
    input_data=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    output_titles=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    scenario_list=[],
    path=["Selected Year", "Region", "RICE50_Region_Names"],
    year_to_visualize=2100,
    height=800,
    width=800,
    visualization_start_year=2015,
    visualization_end_year=2300,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    region_dict_filepath="data/input/9_regions.json",
    saving=False,
    filetype=".pkl",
    color_discrete_map={
        "(?)": "rgb(255,255,255)",
        "Rest of the World": "rgb(153,153,153)",
        "Europe": "rgb(247,129,191)",
        "Gulf Countries": "rgb(166,86,40)",
        "South and Southeast Asia": "rgb(255,255,51)",
        "Other High Income": "rgb(255,127,0)",
        "Sub-Saharan Africa": "rgb(152,78,163)",
        "China": "rgb(77,175,74)",
        "India": "rgb(55,126,184)",
        "United States": "rgb(228,26,28)",
    },
):

    # Assert if input_data list, scenario_list and output_titles list is None
    assert input_data, "No input data provided for visualization."
    assert output_titles, "No output titles provided for visualization."
    assert scenario_list, "No scenario list provided for visualization."
    assert region_dict_filepath, "No region dictionary provided for visualization."

    pd.options.mode.copy_on_write = True

    # Load the dictionary from the json file
    with open(region_dict_filepath, "r") as f:
        region_dict = json.load(f)

    with open("data/input/rice50_regions_dict.json", "r") as f:
        rice_50_region_dict = json.load(f)

    with open("data/input/rice50_region_names.json", "r") as f:
        rice_50_names = json.load(f)

    # Enumerate through the input data and load the data
    for idx, file in enumerate(input_data):
        for scenario in scenario_list:
            print("Loading data for: ", scenario, " - ", file)

            # Search for file in the path
            filename = path_to_data + "/" + file + "_" + scenario + "_" + variable_name

            # Check if the file is pickle or numpy
            if filetype == ".npy":
                data = np.load(filename + ".npy")
            else:
                with open(
                    filename + ".pkl",
                    "rb",
                ) as f:
                    data = pickle.load(f)

            # Check shape of data
            if len(data.shape) == 3:
                data = np.mean(data, axis=2)

            data = process_data_for_stacked_area_plot(
                data,
                variable_name,
                visualization_start_year,
                visualization_end_year,
                start_year,
                end_year,
                data_timestep,
                timestep,
                region_dict,
                rice_50_names,
                rice_50_region_dict,
            )

            # Get all the keys of region_dict
            aggregated_region_dict_keys = list(region_dict.keys())

            # data query for the selected year
            query_string = "Year == " + str(year_to_visualize)
            data = data.query(query_string)

            # Add a column to the dataframe with the selected year
            data.loc[:, "Selected Year"] = str(year_to_visualize)

            fig = px.sunburst(
                data,
                path=path,
                values=variable_name,  # 'abatement_cost'
                color="Region",
                color_discrete_map=color_discrete_map,
            )

            # Update the size of the figure
            fig.update_layout(width=width, height=height)

            if saving:
                # Save the figure
                if not os.path.exists(path_to_output):
                    os.makedirs(path_to_output)

                output_file_name = (
                    variable_name
                    + "_"
                    + output_titles[idx]
                    + "_"
                    + scenario
                    + "_"
                    + str(year_to_visualize)
                )
                print("Saving plot for: ", scenario, " - ", output_file_name)
                fig.write_image(path_to_output + "/" + output_file_name + ".png")

    return fig, data


def process_data_for_stacked_area_plot(
    data,
    variable_name,
    visualization_start_year,
    visualization_end_year,
    start_year,
    end_year,
    data_timestep,
    timestep,
    region_dict,
    rice_50_names,
    rice_50_region_dict,
):
    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    data_loader = DataLoader()

    region_list = data_loader.REGION_LIST

    # Create a DataFrame from the data
    data = pd.DataFrame(data, index=region_list, columns=list_of_years)

    # Slice the data according to visualization years
    data = data.loc[:, visualization_start_year:visualization_end_year]

    # Pivot the data so that all years are in one column
    data = data.reset_index().melt(
        id_vars="index", var_name="Year", value_name=variable_name
    )

    # Sort the data by regions and years
    data.sort_values(by=["index", "Year"], inplace=True)

    # Rename index to RICE50_Region
    data.rename(columns={"index": "RICE50_Region"}, inplace=True)

    # Create a new column with RICE50_Region names using vectorized operations
    data["RICE50_Region_Names"] = data["RICE50_Region"].map(
        lambda x: rice_50_names.get(x, [x])[0]
    )

    # Get the mapping dictionary
    mapping_dictionary = get_region_mapping(
        aggregated_region_dict=region_dict,
        disaggregated_region_dict=rice_50_region_dict,
        similarity_threshold=0.01,
    )

    # Create a reverse mapping for efficient lookup
    reverse_mapping = {v: k for k, values in mapping_dictionary.items() for v in values}

    # Map the RICE50_Region to Region using the reverse mapping
    data["Region"] = data["RICE50_Region"].map(reverse_mapping)

    return data


def plot_stacked_area_chart_v2(
    variable_name=None,
    path_to_data="data/reevaluation",
    path_to_output="./data/plots",
    input_data=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    output_titles=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    scenario_list=[],
    title=None,
    title_x=0.5,
    xaxis_label=None,
    yaxis_label=None,
    legend_label=None,
    colour_palette=px.colors.qualitative.Set1_r,
    height=800,
    width=1200,
    visualization_start_year=2015,
    visualization_end_year=2300,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    template="plotly_white",
    plot_title=None,
    groupnorm=None,
    region_dict_filepath="data/input/9_regions.json",
    saving=False,
    fontsize=15,
    yaxis_lower_limit=0,
    yaxis_upper_limit=25,
    show_legend=True,
    filetype=".pkl",
    regional_order=None,
):

    # Assert if input_data list, scenario_list and output_titles list is None
    assert input_data, "No input data provided for visualization."
    assert output_titles, "No output titles provided for visualization."
    assert scenario_list, "No scenario list provided for visualization."
    assert region_dict_filepath, "No region dictionary provided for visualization."

    # Load the dictionary from the json file
    with open(region_dict_filepath, "r") as f:
        region_dict = json.load(f)

    with open("data/input/rice50_regions_dict.json", "r") as f:
        rice_50_region_dict = json.load(f)

    with open("data/input/rice50_region_names.json", "r") as f:
        rice_50_names = json.load(f)

    # Enumerate through the input data and load the data
    for idx, file in enumerate(input_data):
        for scenario in scenario_list:
            print("Loading data for: ", scenario, " - ", file)

            # Search for file in the path
            filename = path_to_data + "/" + file + "_" + scenario + "_" + variable_name

            # Check if the file is pickle or numpy
            if filetype == ".npy":
                data = np.load(filename + ".npy")
            else:
                with open(
                    filename + ".pkl",
                    "rb",
                ) as f:
                    data = pickle.load(f)

            # Check shape of data
            if len(data.shape) == 3:
                data = np.mean(data, axis=2)

            data = process_data_for_stacked_area_plot(
                data,
                variable_name,
                visualization_start_year,
                visualization_end_year,
                start_year,
                end_year,
                data_timestep,
                timestep,
                region_dict,
                rice_50_names,
                rice_50_region_dict,
            )

            # Get all the keys of region_dict
            aggregated_region_dict_keys = list(region_dict.keys())

            # Compare the regional_order with the aggregated_region_dict_keys
            if regional_order:
                assert set(regional_order) == set(
                    aggregated_region_dict_keys
                ), "Regional order does not match the aggregated region dictionary keys."

            # Create plotly figure
            fig = px.area(
                data,
                x="Year",
                y=variable_name,
                color="Region",
                line_group="RICE50_Region_Names",
                title=plot_title,
                template=template,
                height=height,
                width=width,
                color_discrete_sequence=colour_palette,
                groupnorm=groupnorm,
                category_orders={"Region": regional_order},
            )

            if groupnorm is None:
                fig.update_layout(yaxis_range=[yaxis_lower_limit, yaxis_upper_limit])

            # Update layout
            fig.update_layout(
                legend_title_text=legend_label,
                # X-axis label
                xaxis_title=xaxis_label,
                # Y-axis label
                yaxis_title=yaxis_label,
                title_text=title,
                title_x=title_x,
                font=dict(size=fontsize),
                legend_traceorder="reversed",
            )

            # Check if display legend is True
            if show_legend == False:
                fig.update_layout(showlegend=False)

            # Remove gridlines
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(showgrid=False)

            if saving:
                # Save the figure
                if not os.path.exists(path_to_output):
                    os.makedirs(path_to_output)

                output_file_name = (
                    variable_name + "_" + output_titles[idx] + "_" + scenario
                )
                print("Saving plot for: ", scenario, " - ", output_file_name)
                fig.write_image(path_to_output + "/" + output_file_name + ".svg")

    return fig, data


def visualize_tradeoffs_with_annotations(
    input_data=[],
    figsize=(15, 10),
    set_style="whitegrid",
    font_scale=1.8,
    colourmap="bright",
    linewidth=0.4,
    alpha=0.1,
    path_to_data="data/reevaluation/",
    path_to_output="./data/plots/only_welfare_temp",
    scaling=True,
    feature_range=(0, 1),
    column_labels=None,
    legend_labels=None,
    show_legend=True,
    axis_rotation=30,
    fontsize=12,
    list_of_objectives=[
        "welfare_utilitarian",
        "years_above_temperature_threshold",
        "damage_cost_per_capita_utilitarian",
        "abatement_cost_per_capita_utilitarian",
    ],
    direction_of_optimization=[
        "min",
        "min",
        "max",
        "max",
    ],
    pretty_labels=[
        "Welfare",
        "Years Above Temp Threshold",
        "Welfare Loss Damage",
        "Welfare Loss Abatement",
    ],
    default_colors=["red", "blue"],
    top_percentage=0.1,
    objective_of_interest="welfare_utilitarian",
    show_best_solutions=False,
    temperature_filter=False,
    saving=False,
    # New parameter: annotation values. For example, we will annotate only the first three axes.
    annotate_values=[103.76, 413.44, 85.2],
):

    sns.set_theme(font_scale=font_scale)
    sns.set_style(set_style)
    sns.set_theme(rc={"figure.figsize": figsize})

    # Assertions
    assert input_data, "Input data not provided"
    assert path_to_data, "Path to reference set is not provided"
    assert len(list_of_objectives) == len(
        direction_of_optimization
    ), "Length of objectives and direction of optimization not equal"

    color_mapping = {
        file: default_colors[i % len(default_colors)]
        for i, file in enumerate(input_data)
    }

    if column_labels:
        assert len(column_labels) == len(
            list_of_objectives
        ), "Length of column labels and objectives not equal"

    concatenated_df = pd.DataFrame()

    for file in input_data:
        data = pd.read_csv(os.path.join(path_to_data, file))
        data = data[list_of_objectives]
        data = np.abs(data)

        # Add a column to track the data type
        data["type"] = file

        concatenated_df = pd.concat([concatenated_df, data], axis=0)

    # Reset index for concatenated_df
    concatenated_df.reset_index(drop=True, inplace=True)

    # Determine top 10% indices for the objective of interest if needed
    top_indices = {}
    if show_best_solutions:
        for file in input_data:
            df_type = concatenated_df[concatenated_df["type"] == file]
            top_indices[file] = (
                df_type[objective_of_interest]
                .nsmallest(int(df_type.shape[0] * top_percentage))
                .index
            )
            print(file, len(top_indices[file]))

            # If using temperature_filter, further filter indices.
            if temperature_filter:
                index = df_type.loc[top_indices[file]][
                    "years_above_temperature_threshold"
                ].idxmin()
                print(index)
                top_indices[file] = [index]

    # Save the raw min and max values of the objectives before scaling.
    raw_min = concatenated_df[list_of_objectives].min()
    raw_max = concatenated_df[list_of_objectives].max()

    if scaling:
        print("Min and Max values of the objectives", list_of_objectives)
        print(raw_min)
        print(raw_max)

        # Scale the data
        scaler = MinMaxScaler(feature_range=feature_range)
        concatenated_df[list_of_objectives] = scaler.fit_transform(
            concatenated_df[list_of_objectives]
        )

        for i, direction in enumerate(direction_of_optimization):
            if direction == "min":
                concatenated_df[list_of_objectives[i]] = (
                    1 - concatenated_df[list_of_objectives[i]]
                )

    # Create the parallel axes plot.
    limits = parcoords.get_limits(concatenated_df[list_of_objectives])
    limits.columns = pretty_labels
    axes_obj = parcoords.ParallelAxes(limits, rot=axis_rotation, fontsize=fontsize)
    # Notice that axes_obj.axes is a list of subplot axes corresponding to segments.

    adjusted_linewidth = linewidth
    # Plot each row with its corresponding color.
    for idx, row in concatenated_df.iterrows():
        if show_best_solutions:
            file_color = "gray"
            adjusted_linewidth = linewidth
            for _type, indices in top_indices.items():
                if idx in indices:
                    file_color = color_mapping[_type]
                    if temperature_filter:
                        adjusted_linewidth = linewidth * 5
                    break
        else:
            file_color = color_mapping.get(
                row["type"], "green"
            )  # Default to 'green' if not specified.

        _sliced_data = pd.DataFrame(row[list_of_objectives].values).T
        _sliced_data.columns = pretty_labels
        if show_best_solutions or temperature_filter:
            axes_obj.plot(
                _sliced_data,
                color=file_color,
                linewidth=adjusted_linewidth,
                alpha=alpha if (show_best_solutions and file_color == "gray") else 1.0,
            )
        else:
            axes_obj.plot(
                _sliced_data,
                color=file_color,
                linewidth=adjusted_linewidth,
                alpha=alpha,
            )

    # Now add annotations.
    # The drawing of segments uses the following:
    #   j starts at -1 and then in each segment:
    #     x coordinates = [j+1, j+2]
    # So, if you have 4 objectives, the vertical axes (boundaries) are at global x:
    #   1, 2, 3, and 4.
    # We want to annotate (for example) the first three axes, i.e. global x = 1, 2, 3.
    #
    # Since the subplots (axes) are separate, we need to annotate on the proper Axes:
    #   - For a global x value of 1 or 2, annotate on subplot 0 (axes_obj.axes[0]).
    #   - For a global x value of 3, annotate on subplot 1 (which has xlim [2,3]).
    # (If you had more, you’d follow the same logic.)
    for i, dot_value in enumerate(annotate_values):
        # Only annotate if within the number of objectives
        if i >= len(list_of_objectives):
            break

        # Get the corresponding objective key and compute the normalized value.
        objective_key = list_of_objectives[i]
        min_val = raw_min[objective_key]
        max_val = raw_max[objective_key]
        if max_val - min_val == 0:
            normalized_val = 0.5
        else:
            normalized_val = (dot_value - min_val) / (max_val - min_val)
        if direction_of_optimization[i] == "min":
            normalized_val = 1 - normalized_val

        # Global x coordinate for the vertical axis is i+1.
        global_x = i + 1

        # Determine which subplot (Axes instance) holds this vertical axis.
        # For our simple case:
        # - If global_x is 1 or 2, use the first subplot: axes_obj.axes[0]
        # - Otherwise, use subplot index = global_x - 2.
        if global_x <= 2:
            ax_to_use = axes_obj.axes[0]
        else:
            # Make sure we don't go out of bounds.
            index = global_x - 2
            if index < len(axes_obj.axes):
                ax_to_use = axes_obj.axes[index]
            else:
                # Fall back to the last subplot if necessary.
                ax_to_use = axes_obj.axes[-1]

        # Now annotate on this Axes instance.
        # Note: The x coordinates in the subplot are in data coordinates.
        # x = global_x should lie on its boundary; we disable clipping to ensure visibility.
        ax_to_use.scatter(
            global_x,
            normalized_val,
            marker="*",
            edgecolor="black",
            color="red",
            s=100,
            zorder=10,
            clip_on=False,
            label=f"Annotation: {pretty_labels[i]}" if i == 0 else None,
        )

    # Creating a legend if needed.
    if show_legend:
        if legend_labels is None:
            legend_labels = list(color_mapping.keys())
            legend_labels = [label.split("_")[0] for label in legend_labels]
            unique_colors = list(color_mapping.values())
            legend_elements = [
                Line2D([0], [0], color=unique_colors[i], lw=2, label=legend_labels[i])
                for i in range(len(unique_colors))
            ]
            plt.legend(
                handles=legend_elements,
                loc="upper right",
                fontsize="small",
                bbox_to_anchor=(1.1, 1.1),
            )

    if saving:
        output_file_name = (
            "tradeoffs_"
            + "_".join([file.split("_")[0] for file in input_data])
            + "_"
            + ".svg"
        )
        if not os.path.exists(path_to_output):
            os.makedirs(path_to_output)
        plt.savefig(os.path.join(path_to_output, output_file_name), dpi=300)
        print(f"Figure saved at {os.path.join(path_to_output, output_file_name)}")

    plt.show()
    return concatenated_df


def visualize_tradeoffs(
    input_data=[],
    figsize=(15, 10),
    set_style="whitegrid",
    font_scale=1.8,
    colourmap="bright",
    linewidth=0.4,
    alpha=0.1,
    path_to_data="data/reevaluation/",
    path_to_output="./data/plots/only_welfare_temp",
    scaling=True,
    feature_range=(0, 1),
    column_labels=None,
    legend_labels=None,
    show_legend=True,
    axis_rotation=30,
    fontsize=12,
    list_of_objectives=[
        "welfare_utilitarian",
        "years_above_temperature_threshold",
        "damage_cost_per_capita_utilitarian",
        "abatement_cost_per_capita_utilitarian",
    ],
    direction_of_optimization=[
        "min",
        "min",
        "max",
        "max",
    ],
    pretty_labels=[
        "Welfare",
        "Years Above Temp Threshold",
        "Welfare Loss Damage",
        "Welfare Loss Abatement",
    ],
    default_colors=["red", "blue"],
    top_percentage=0.1,
    objective_of_interest="welfare_utilitarian",
    show_best_solutions=False,
    highlight_indices=None,  # ← new: list of row‐indices you want to highlight
    highlight_factor=3,  # ← new: how many× thicker for highlighted rows
    # temperature_filter=False,
    saving=False,
):

    sns.set_theme(font_scale=font_scale)
    sns.set_style(set_style)
    sns.set_theme(rc={"figure.figsize": figsize})

    # Assertions
    assert input_data, "Input data not provided"
    assert path_to_data, "Path to reference set is not provided"
    assert len(list_of_objectives) == len(
        direction_of_optimization
    ), "Length of objectives and direction of optimization not equal"

    color_mapping = {
        file: default_colors[i % len(default_colors)]
        for i, file in enumerate(input_data)
    }

    if column_labels:
        assert len(column_labels) == len(
            list_of_objectives
        ), "Length of column labels and objectives not equal"

    concatenated_df = pd.DataFrame()

    for file in input_data:
        data = pd.read_csv(path_to_data + "/" + file)
        data = data[list_of_objectives]
        data = np.abs(data)

        # Add a column to track the data type
        data["type"] = file

        concatenated_df = pd.concat([concatenated_df, data], axis=0)

    # Reset index for concatenated_df
    concatenated_df.reset_index(drop=True, inplace=True)

    top_indices = {}
    if show_best_solutions:
        top_indices = highlight_indices.copy()
        print("Top indices:", top_indices)
        # Adjust top_indices because the files were merged and indices were reset.
        size_of_first_file = concatenated_df[
            concatenated_df["type"] == input_data[0]
        ].shape[0]
        # Print the size of the first file
        print("Size of first file:", size_of_first_file)
        for file in input_data[1:]:
            # Adjust the indices for the subsequent files
            top_indices[file] = [
                index + size_of_first_file for index in top_indices[file]
            ]
            size_of_first_file += concatenated_df[
                concatenated_df["type"] == file
            ].shape[0]
        print("Adjusted top indices:", top_indices)

    if scaling:
        # Printing min max values of the objectives
        print("Min and Max values of the objectives", list_of_objectives)
        print(concatenated_df[list_of_objectives].min())
        print(concatenated_df[list_of_objectives].max())

        # Scale the data
        scaler = MinMaxScaler(feature_range=feature_range)
        concatenated_df[list_of_objectives] = scaler.fit_transform(
            concatenated_df[list_of_objectives]
        )

        for i, direction in enumerate(direction_of_optimization):
            if direction == "min":
                concatenated_df[list_of_objectives[i]] = (
                    1 - concatenated_df[list_of_objectives[i]]
                )

    limits = parcoords.get_limits(concatenated_df[list_of_objectives])
    limits.columns = pretty_labels
    axes = parcoords.ParallelAxes(limits, rot=axis_rotation, fontsize=fontsize)

    adjusted_linewidth = linewidth
    # Plot each row with its corresponding color
    for idx, row in concatenated_df.iterrows():
        if show_best_solutions:
            # default to gray
            file_color = "gray"
            # start with the base linewidth
            lw = linewidth
            for _type, indices in top_indices.items():
                if idx in indices:
                    # this is one of your highlighted solutions:
                    file_color = color_mapping[_type]
                    # make it thicker
                    lw = linewidth * highlight_factor  # or whatever factor you like
                    break

            # gray lines at half‐opacity, best ones fully opaque
            alpha_here = alpha if file_color == "gray" else 1.0

        else:
            file_color = color_mapping.get(row["type"], "green")
            lw = linewidth
            alpha_here = alpha

        _sliced_data = pd.DataFrame(row[list_of_objectives].values).T
        _sliced_data.columns = pretty_labels

        axes.plot(
            _sliced_data,
            color=file_color,
            linewidth=lw,
            alpha=alpha_here,
        )

    # Creating a legend
    if show_legend:  # Only show legend when not highlighting best solutions
        if legend_labels is None:
            legend_labels = list(color_mapping.keys())
            # Split the legend labels by '_' and keep the first part
            legend_labels = [label.split("_")[0] for label in legend_labels]

            unique_colors = list(color_mapping.values())
            legend_elements = [
                Line2D([0], [0], color=unique_colors[i], lw=2, label=legend_labels[i])
                for i in range(len(unique_colors))
            ]

            plt.legend(
                handles=legend_elements,
                loc="upper right",
                fontsize="small",
                bbox_to_anchor=(1.1, 1.1),
            )

    if saving:
        output_file_name = (
            "tradeoffs_"
            + "_".join([file.split("_")[0] for file in input_data])
            + "_"
            + ".svg"
        )
        # Save the figure
        if not os.path.exists(path_to_output):
            os.makedirs(path_to_output)
        # Save the plot as svg
        plt.savefig(path_to_output + "/" + output_file_name, dpi=300)

    # Show the plot
    plt.show()
    return concatenated_df


def plot_timeseries(
    figsize=(15, 10),
    set_style="white",
    colourmap="bright",
    path_to_data="data/reevaluation",
    path_to_output="./data/plots",
    fontsize=15,
    x_label="Years",
    y_label="Temperature Rise (°C)",
    variable_name="global_temperature",
    no_of_ensembles=1001,
    input_data=[],
    output_titles=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    main_title="Global Temperature Rise - ",
    show_title=True,
    yaxis_lower_limit=0,
    yaxis_upper_limit=10,
    alpha=0.1,
    linewidth=2.5,
    lower_percentile=0,
    upper_percentile=100,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    visualization_start_year=2015,
    visualization_end_year=2300,
    saving=False,
    scenario_list=[],
):
    """
    @param figsize: Tuple, default=(15, 10)
    @param set_style: String, default="white"
    @param colourmap: String, default="bright"
    @param path_to_data: String, default="data/reevaluation"
    @param path_to_output: String, default="./data/plots"
    @param fontsize: Integer, default=15
    @param x_label: String, default="Years"
    @param y_label: String, default="Temperature Rise (°C)"
    @param variable_name: String, default="global_temperature"
    @param no_of_ensembles: Integer, default=1001
    @param input_data: List, default=[]
    @param output_titles: List, default=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"]
    @param main_title: String, default="Global Temperature Rise - "
    @param show_title: Boolean, default=True
    @param yaxis_lower_limit: Integer, default=0
    @param yaxis_upper_limit: Integer, default=10
    @param alpha: Float, default=0.1
    @param linewidth: Float, default=2.5
    @param lower_percentile: Integer, default=0
    @param upper_percentile: Integer, default=100
    @param start_year: Integer, default=2015
    @param end_year: Integer, default=2300
    @param data_timestep: Integer, default=5
    @param timestep: Integer, default=1
    @param visualization_start_year: Integer, default=2015
    @param visualization_end_year: Integer, default=2300
    @param saving: Boolean, default=False
    @param scenario_list: List, default=[], Accepted values: ['SSP119', 'SSP126', 'SSP245', 'SSP370', 'SSP434', 'SSP460', 'SSP534', 'SSP585']

    """

    # Assert if input_data list is empty
    assert input_data, "No input data provided for visualization."

    # Set color palette
    color_palette = sns.color_palette(colourmap)

    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )

    list_of_years = time_horizon.model_time_horizon

    data_scenario = np.zeros((len(scenario_list), len(list_of_years), no_of_ensembles))

    # Loop through the input data and plot the timeseries
    for plotting_idx, file in enumerate(input_data):
        # Load the scenario data from the pickle file
        with open(path_to_data + "/" + file, "rb") as f:
            scenario_data = pickle.load(f)

        # Loop through the scenarios
        for idx, scenarios in enumerate(scenario_list):

            data_scenario[idx, :, :] = scenario_data[scenarios][variable_name]

        # Select list of years for visualization
        list_of_years_sliced = list_of_years[
            time_horizon.year_to_timestep(
                visualization_start_year, timestep=timestep
            ) : (
                time_horizon.year_to_timestep(visualization_end_year, timestep=timestep)
                + timestep
            )
        ]

        median_data = np.zeros((len(scenario_list), len(list_of_years_sliced)))

        sns.set_style(set_style)
        fig, ax = plt.subplots(
            1, 2, figsize=figsize, gridspec_kw={"width_ratios": [3, 0.5]}
        )

        # Set y-axis limits
        plt.ylim(yaxis_lower_limit, yaxis_upper_limit)

        label_list = []
        for idx, scenarios in enumerate(scenario_list):

            temp_df = pd.DataFrame(data_scenario[idx, :, :].T, columns=list_of_years)
            # Select temp_df for visualization
            temp_df = temp_df.loc[:, list_of_years_sliced]

            label = Scenario[scenarios].value[-1]
            color = color_palette[idx]

            # Calculate the percentiles
            p_l = np.percentile(temp_df, lower_percentile, axis=0)
            p_h = np.percentile(temp_df, upper_percentile, axis=0)

            # Calculate the median
            median_data[idx, :] = np.median(temp_df, axis=0)

            label = Scenario[scenarios].value[-1]  # ssp_rcp_string_list[idx]
            label_list.append(label)
            color = color_palette[idx]

            # Plot percentiles as bands
            ax[0].fill_between(list_of_years_sliced, p_l, p_h, color=color, alpha=alpha)

            # Select the last year of the data for the KDE plot
            temp_df_last_year = temp_df.iloc[:, -1]

            # Plot the boxplot on the second subplot
            sns.boxplot(
                x=idx,
                y=temp_df_last_year,
                color=color,
                ax=ax[1],
                width=0.5,
                showfliers=False,
            )
            # Plot the KDE plot
            # sns.kdeplot(
            #     y=temp_df_last_year, color=color, ax=ax[1], fill=True, alpha=alpha
            # )

        # Convert the mean_data to a dataframe
        median_data = pd.DataFrame(median_data, columns=list_of_years_sliced)

        for i in range(median_data.shape[0]):
            label = label_list[i]
            color = color_palette[i]
            sns.lineplot(
                data=median_data.iloc[i],
                color=color,
                alpha=alpha * 10,
                linewidth=linewidth,
                label=label,
                ax=ax[0],
            )
            ax[0].legend(loc="upper left", fontsize=fontsize)

        # Set the x-axis limit to end at the last year
        ax[0].set_xlim(visualization_start_year, visualization_end_year)

        # Set y-axis limits
        ax[0].set_ylim(yaxis_lower_limit, yaxis_upper_limit)

        # Adjust the space between subplots
        plt.subplots_adjust(wspace=0.1)

        # Remove top and right border for both plots
        ax[0].spines["right"].set_visible(False)
        ax[0].spines["top"].set_visible(False)
        ax[1].spines["right"].set_visible(False)
        ax[1].spines["top"].set_visible(False)

        # Remove top and right ticks
        ax[0].xaxis.set_ticks_position("bottom")
        ax[0].yaxis.set_ticks_position("left")
        ax[1].xaxis.set_ticks_position("bottom")
        ax[1].yaxis.set_ticks_position("left")

        # Remove ticks for the second plot
        # ax[1].set_yticks([])

        # Set the labels
        ax[0].set_xlabel(x_label, fontsize=fontsize)
        ax[0].set_ylabel(y_label, fontsize=fontsize)
        ax[1].set_xlabel("Distribution", fontsize=fontsize)
        ax[1].set_ylabel(" ", fontsize=fontsize)

        # Set the font size of the tick labels
        ax[0].tick_params(axis="both", which="major", labelsize=fontsize)
        ax[1].tick_params(axis="both", which="major", labelsize=fontsize)

        if show_title:
            plt.suptitle(main_title, fontsize=fontsize)

        if saving:
            # Save the figure
            if not os.path.exists(path_to_output):
                os.makedirs(path_to_output)

            # Getting the input file's policy index number

            filename = file.split(".")[0]
            # Split filename based on the underscore and select the last element
            filename = filename.split("_")[-1]

            output_file_name = variable_name + "_" + filename

            plt.savefig(
                path_to_output
                + "/"
                + output_file_name
                + "_"
                + output_titles[plotting_idx],
                dpi=300,
                bbox_inches="tight",
            )

    return fig


def process_country_data_for_choropleth_plot(
    region_list=None,
    data=None,
    list_of_years=None,
    axis_to_average=2,
    year_to_visualize=2100,
    data_label="Emission Control Rate",
    ssp_scenario=0,
    region_to_country_mapping="data/input/rice50_regions_dict.json",
    scaler=False,
    feature_scale=(0, 1),
    data_correction=True,
):
    # Assert if region list, data, and list of years are None
    assert region_list is not None, "Region list is not provided."
    assert data is not None, "Data is not provided."
    assert list_of_years is not None, "List of years is not provided."

    # Convert the region list, a numpy array, to a list
    regions_str = region_list.tolist()

    # Selecting data for the specific scenario
    data_scenario = data[ssp_scenario, :, :, :]

    # Take the mean of ensembles on the last column
    data_scenario = np.mean(data_scenario, axis=axis_to_average)
    data_scenario = pd.DataFrame(
        data_scenario, index=region_list, columns=list_of_years
    )

    # Select the year to visualize
    data_scenario_year = data_scenario[year_to_visualize]

    # Convert the index of data_scenario_year from byte string to normal string
    data_scenario_year.index = regions_str

    # Convert the data_scenario_year to a dataframe
    data_scenario_year = pd.DataFrame(data_scenario_year)

    # Change the index name to 'Region'
    data_scenario_year.index.name = "Region"

    # load region to country mapping from JSON file
    with open(region_to_country_mapping) as json_file:
        region_to_country = json.load(json_file)

    # Create a new dataframe from the mapping
    mapping_df = pd.DataFrame(
        list(region_to_country.items()), columns=["Region", "CountryCode"]
    )

    # Merge the mapping dataframe with the dataframe
    data_scenario_year = pd.merge(
        mapping_df,
        data_scenario_year.reset_index().rename(
            columns={"index": "Region", 0: data_label}
        ),
        on="Region",
    )

    data_scenario_year.columns = [
        "Region",
        "CountryCode",
        data_label,
    ]  # redundant

    # Create a new dataframe from the mapping
    data_scenario_year_by_country = []

    for idx, row in data_scenario_year.iterrows():
        for country in row["CountryCode"]:
            data_scenario_year_by_country.append([country, row[data_label]])

    # Convert list of lists to DataFrame
    data_scenario_year_by_country = pd.DataFrame(
        data_scenario_year_by_country, columns=["CountryCode", data_label]
    )

    if scaler:
        # Scale the data
        data_scenario_year_by_country[data_label] = MinMaxScaler(
            feature_scale
        ).fit_transform(data_scenario_year_by_country[data_label].values.reshape(-1, 1))

    # Create a new column 'CountryName' in data_scenario_year_by_country
    data_scenario_year_by_country["CountryName"] = data_scenario_year_by_country[
        "CountryCode"
    ].apply(
        lambda x: (
            pycountry.countries.get(alpha_3=x).name
            if pycountry.countries.get(alpha_3=x)
            else None
        )
    )

    if data_correction:
        # Check for the country code 'ATA' in the dataframe and set it to 0
        data_scenario_year_by_country.loc[
            data_scenario_year_by_country["CountryCode"] == "ATA", data_label
        ] = np.nan  # 0

        # Check for the CountryCode 'KSV' and set the 'CountryName' to 'Kosovo'
        data_scenario_year_by_country.loc[
            data_scenario_year_by_country["CountryCode"] == "KSV", "CountryName"
        ] = "Kosovo"

    return data_scenario_year_by_country


def process_2D_regional_data_for_choropleth_plot_v2_opt(  # OUTPUT dataset VALIDATED with the previous version
    region_list=None,
    data=None,
    list_of_years=None,
    year_to_visualize=2100,
    data_label="Emission Control Rate",
    region_to_country_mapping=None,
    # scaler=False,
    feature_scale=(0, 1),
    data_correction=True,
):
    # Assert if region list, data, and list of years are None
    assert region_list is not None, "Region list is not provided."
    assert data is not None, "Data is not provided."
    assert list_of_years is not None, "List of years is not provided."
    assert (
        region_to_country_mapping is not None
    ), "Region to country mapping is not provided."

    # Convert the region list, a numpy array, to a list
    regions_str = region_list.tolist()

    # Create DataFrame for the specific scenario
    data_scenario = pd.DataFrame(data, index=regions_str, columns=list_of_years)

    # Select the year to visualize
    data_scenario_year = data_scenario[year_to_visualize].reset_index()
    data_scenario_year.columns = ["Region", data_label]

    # Load region to country mapping from JSON file
    with open(region_to_country_mapping) as json_file:
        region_to_country = json.load(json_file)

    # Create a DataFrame from the mapping
    mapping_df = pd.DataFrame(
        list(region_to_country.items()), columns=["Region", "CountryCode"]
    )

    # Ensure 'Region' column exists in both DataFrames
    if "Region" not in data_scenario_year.columns or "Region" not in mapping_df.columns:
        raise KeyError("The 'Region' column is missing from one of the DataFrames.")

    # Merge the mapping DataFrame with the data
    data_scenario_year = pd.merge(
        mapping_df, data_scenario_year, on="Region", how="inner"
    )

    # Explode the CountryCode if it's a list
    data_scenario_year = data_scenario_year.explode("CountryCode")

    # Precompute country code to name mapping
    country_code_to_name = {
        country.alpha_3: country.name for country in pycountry.countries
    }

    # Map CountryCode to CountryName
    data_scenario_year["CountryName"] = data_scenario_year["CountryCode"].map(
        country_code_to_name
    )

    if data_correction:
        # Apply data corrections
        data_scenario_year.loc[
            data_scenario_year["CountryCode"] == "ATA", data_label
        ] = np.nan
        data_scenario_year.loc[
            data_scenario_year["CountryCode"] == "KSV", "CountryName"
        ] = "Kosovo"

    return data_scenario_year[["CountryCode", data_label, "CountryName"]]


def min_max_scaler(X, global_min, global_max):

    # Check if data is a numpy array
    if not isinstance(X, np.ndarray):
        print("Data is not a numpy array.")
        X = np.array(X)

    # print(np.nanmin(X), np.nanmax(X))

    X_std = (X - np.nanmin(X)) / (np.nanmax(X) - np.nanmin(X))

    X_scaled = X_std * (global_max - global_min) + global_min

    return X_scaled


def plot_choropleth(
    variable_name="constrained_emission_control_rate",
    path_to_data="data/reevaluation/",
    path_to_output="./data/plots",
    year_to_visualize=2100,
    input_data=None,
    output_titles=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    title="Mitigation Burden Distribution in ",
    data_label="Emission Control Rate",
    legend_label="% Mitigation\n",
    colourmap="matter",
    projection="natural earth",
    scope="world",
    height=700,
    width=1200,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    no_of_ensembles=1001,
    saving=False,
    scenario_list=[],
    feature_scale=(0, 1),
    choropleth_data_length=3,
    data_normalization=True,
    show_colorbar=True,
    show_title=True,
):

    # Assert if input_data list and output_titles list is None
    assert input_data, "No input data provided for visualization."
    assert output_titles, "No output titles provided for visualization."
    assert scenario_list, "No scenario list provided for visualization."

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon
    data_loader = DataLoader()

    region_list = data_loader.REGION_LIST
    columns = list_of_years

    data_scenario_year_by_country_dict = {}

    # Loop through the input data and plot the choropleth
    for plotting_idx, file in enumerate(input_data):
        # Load the scenario data from the pickle file
        with open(path_to_data + file, "rb") as f:
            scenario_data = pickle.load(f)

        data_scenario = np.zeros(
            (len(scenario_list), len(region_list), len(list_of_years), no_of_ensembles)
        )

        # Loop through all the scenarios and store the data in a 4D numpy array
        for idx, scenarios in enumerate(
            scenario_list
        ):  # list(Scenario.__members__.keys())
            data_scenario[idx, :, :, :] = scenario_data[scenarios][variable_name]

            # Process the data for choropleth plot
            # TODO: Make this an array
            data_scenario_year_by_country = process_country_data_for_choropleth_plot(
                region_list=region_list,
                data=data_scenario,
                list_of_years=list_of_years,
                year_to_visualize=year_to_visualize,
                data_label=data_label,
                ssp_scenario=idx,
                scaler=False,
            )

            data_scenario_year_by_country_dict[(plotting_idx, scenarios)] = (
                data_scenario_year_by_country
            )

    if data_normalization:
        # Find the global minimum and maximum
        global_min = min(
            df[data_label].min() for df in data_scenario_year_by_country_dict.values()
        )

        global_max = max(
            df[data_label].max() for df in data_scenario_year_by_country_dict.values()
        )

        print("Global Min & Max", global_min, global_max)

        # Loop over the keys in the dictionary
        for key in data_scenario_year_by_country_dict.keys():
            print(key)
            # Reshape the 'data' column to fit the scaler
            normalized_data = data_scenario_year_by_country_dict[key][
                data_label
            ].values.reshape(-1, 1)

            # Transform the 'data' column
            data_scenario_year_by_country_dict[key][data_label] = min_max_scaler(
                normalized_data, global_min, global_max
            )

    # Loop through the input data and plot the choropleth
    for plotting_idx, file in enumerate(input_data):

        # Loop through all the scenarios and store the data in a 4D numpy array
        for idx, scenarios in enumerate(scenario_list):
            # TODO: Separate the the loops and carry normalization here
            choropleth_title = (
                title
                + str(year_to_visualize)
                + "-"
                + Scenario[scenarios].value[-1]  # Scenario.get_ssp_rcp_strings()[idx]
            )

            fig = px.choropleth(
                data_scenario_year_by_country_dict[(plotting_idx, scenarios)],
                locations="CountryCode",
                color=data_label,
                hover_name="CountryName",
                scope=scope,
                projection=projection,
                title=choropleth_title,
                height=height,
                width=width,
                color_continuous_scale=colourmap,
            )

            if show_colorbar == False:
                fig.update_layout(coloraxis_showscale=False)

            if show_title:
                # Update the layout
                fig.update_layout(
                    title={
                        "text": choropleth_title,
                        "xanchor": "center",
                        "yanchor": "top",
                        "x": 0.5,
                        "y": 0.95,
                    },
                    coloraxis_colorbar=dict(title=legend_label),
                    # coloraxis_colorbar_x=-0.1,
                )
            else:
                fig.update_layout(title_text="")

            # Policy index number
            filename = file.split(".")[0]
            # Split filename based on the underscore and select the last element
            filename = filename.split("_")[-1]

            output_file_name = (
                variable_name
                + "_"
                + filename
                + "_"
                + output_titles[plotting_idx]
                + "_"
                + Scenario[scenarios].value[-1]
            )
            if saving:
                # Save the plot as a png file
                # print("Saving plot for: ", scenarios, " - ", output_file_name)
                fig.write_image(path_to_output + "/" + output_file_name + ".svg")

    return fig, data_scenario_year_by_country


def plot_choropleth_2D_data(
    path_to_data="data/reevaluation/",
    path_to_output="./data/plots",
    year_to_visualize=2050,
    input_data_path_list=None,
    region_to_country_mapping="data/input/rice50_regions_dict.json",
    title=None,
    output_titles=None,
    data_label="Emission Control Rate",
    legend_label=" ",
    colourmap=px.colors.sequential.Reds,
    projection="natural earth",
    scope="world",
    height=700,
    width=1200,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    saving=False,
    data_normalization=True,
    show_colorbar=True,
    normalized_colorbar=False,
    tickvals=[0, 0.25, 0.5, 0.75, 1],
    ticktext=["0%", "25%", "50%", "75%", "100%"],
    plot_saving_format="svg",
    show_frame=False,
):

    # Assert if input_data list and output_titles list is None
    assert input_data_path_list, "No input data provided for visualization."

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon
    data_loader = DataLoader()

    region_list = data_loader.REGION_LIST

    processed_data_dict = {}

    # Loop through the input data and plot the choropleth
    for plotting_idx, file in enumerate(input_data_path_list):

        # Load the data
        data = np.load(path_to_data + file)

        # Check if data is 3D
        if len(data.shape) == 3:
            print("Taking average over the last dimension.")
            data = np.mean(data, axis=2)

        processed_country_data = process_2D_regional_data_for_choropleth_plot_v2_opt(
            region_list=region_list,
            data=data,
            list_of_years=list_of_years,
            year_to_visualize=year_to_visualize,
            data_label=data_label,
            region_to_country_mapping=region_to_country_mapping,
        )

        processed_data_dict[(plotting_idx)] = processed_country_data

    if data_normalization:
        # Find the global minimum and maximum
        global_min = min(df[data_label].min() for df in processed_data_dict.values())

        global_max = max(df[data_label].max() for df in processed_data_dict.values())

        # print("Global Min & Max", global_min, global_max)

        # Loop over the keys in the dictionary
        for idx in processed_data_dict.keys():
            print(idx)
            # Reshape the 'data' column to fit the scaler
            dataframe_to_normalize = processed_data_dict[(idx)]
            dataframe_to_normalize = dataframe_to_normalize[data_label].values.reshape(
                -1, 1
            )

            # Transform the 'data' column
            processed_data_dict[(idx)][data_label] = min_max_scaler(
                dataframe_to_normalize, global_min, global_max
            )

    # Loop through the input data and plot the choropleth
    for plotting_idx, file in enumerate(input_data_path_list):

        fig = px.choropleth(
            processed_data_dict[(plotting_idx)],
            locations="CountryCode",
            color=data_label,
            hover_name="CountryName",
            scope=scope,
            projection=projection,
            height=height,
            width=width,
            color_continuous_scale=colourmap,
        )

        # Set the discrete color scale and discrete legend
        if normalized_colorbar:
            n_colors = len(colourmap)
            discrete_values = [(i / (n_colors - 1)) for i in range(n_colors)]
            color_values = [
                (value, colourmap[i]) for i, value in enumerate(discrete_values)
            ]
            fig.update_layout(
                coloraxis=dict(
                    colorscale=color_values,
                    cmin=0,
                    cmax=1,
                    colorbar=dict(
                        title=legend_label,
                        tickvals=tickvals,
                        ticktext=ticktext,
                        lenmode="pixels",  # Fixed length for discrete ticks
                        ticks="inside",
                        tickmode="array",
                    ),
                )
            )

        if not show_colorbar:
            fig.update_layout(coloraxis_showscale=False)

        if title:
            # Assert if len of input_data_path_list is not equal to len of output_titles
            assert len(input_data_path_list) == len(
                output_titles
            ), "Input data path list and output titles list are not equal."

            choropleth_title = title + output_titles[plotting_idx]

            fig.update_layout(
                title={
                    "text": choropleth_title,
                    "xanchor": "center",
                    "yanchor": "top",
                    "x": 0.5,
                    "y": 0.95,
                },
                # Remove the frame around the map
                geo=dict(showframe=False),
            )

            if show_frame:
                fig.update_layout(
                    geo=dict(showframe=True, framecolor="black", framewidth=1)
                )
        else:
            fig.update_layout(
                title_text="",
                geo=dict(showframe=False),
            )

            if show_frame:
                fig.update_layout(
                    geo=dict(showframe=True, framecolor="black", framewidth=1)
                )

        # Policy index number
        filename = file.split(".")[0]

        # TODO: This is a hotfix - change this later
        # filename = filename.split("_")
        # # Keep index 0 to 5 and the last element and combine them to create the new filename string
        # filename = "_".join(filename[0:6] + [filename[11]] + [filename[-1]])
        # print("Saving file: ", filename)

        output_file_name = filename
        if saving:
            # Check if path to output exists
            if not os.path.exists(path_to_output):
                os.makedirs(path_to_output)

            if plot_saving_format == "png":
                fig.write_image(
                    path_to_output
                    + "/"
                    + output_file_name
                    + str(year_to_visualize)
                    + ".png"
                )
            else:
                fig.write_image(
                    path_to_output
                    + "/"
                    + output_file_name
                    + str(year_to_visualize)
                    + ".svg"
                )

    return fig, processed_data_dict


def process_economic_data_for_abated_emissions(
    input_data_arrays,
    region_mapping_path,
    rice_region_dict_path,
    start_year,
    end_year,
    splice_start_year,
    splice_end_year,
    data_timestep=5,
    timestep=1,
):

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    data_loader = DataLoader()

    # Load the region mapping from the JSON file
    with open(region_mapping_path, "r") as f:
        region_mapping_json = json.load(f)

    # Load the rice region dictionary from the JSON file
    with open(rice_region_dict_path, "r") as f:
        rice_50_dict_ISO3 = json.load(f)

    # Prepare the data container
    aggregated_dataframes = []

    # Iterate over each input data array to process data
    for economic_data in input_data_arrays:
        # Aggregate the regions
        region_list, economic_data_aggregated = justice_region_aggregator(
            data_loader, region_mapping_json, economic_data
        )

        # Get year to time step
        start_time_step = time_horizon.year_to_timestep(
            splice_start_year, timestep=timestep
        )
        end_time_step = time_horizon.year_to_timestep(
            splice_end_year, timestep=timestep
        )

        # Slice the data
        economic_data_aggregated = economic_data_aggregated[
            :, start_time_step:end_time_step
        ]

        # Sum up over the years
        economic_data_aggregated = np.sum(economic_data_aggregated, axis=1)

        # Convert to DataFrame with region_list as columns
        economic_data_df = pd.DataFrame(economic_data_aggregated.T, columns=region_list)

        # Add to result list
        aggregated_dataframes.append(economic_data_df)

    return aggregated_dataframes


def plot_violin_comparison_sorted(
    baseline_path,
    utilitarian_path,
    prioritarian_path,
    region_mapping_path,
    rice_region_dict_path,
    start_year,
    end_year,
    splice_start_year,
    splice_end_year,
    plot_height=8,
    plot_width=10,
    color_palette=["salmon", "lightblue", "lightgreen", "orange", "purple"],
    datanames=["Utilitarian", "Prioritarian"],
    plot_title=None,
    x_axis_title=None,
    y_axis_title=None,
    path_to_output=None,
    output_file_name=None,
    saving=False,
):
    # Load baseline emissions
    baseline_emissions = np.load(baseline_path)

    # Load UTILITARIAN and PRIORITARIAN emissions data
    utilitarian_emissions_data = np.load(utilitarian_path)
    prioritarian_emissions_data = np.load(prioritarian_path)

    # Calculate abated emissions
    abated_emissions_utilitarian = baseline_emissions - utilitarian_emissions_data
    abated_emissions_prioritarian = baseline_emissions - prioritarian_emissions_data

    # Process economic data
    economic_dataframes = process_economic_data_for_abated_emissions(
        input_data_arrays=[abated_emissions_utilitarian, abated_emissions_prioritarian],
        region_mapping_path=region_mapping_path,
        rice_region_dict_path=rice_region_dict_path,
        start_year=start_year,
        end_year=end_year,
        splice_start_year=splice_start_year,
        splice_end_year=splice_end_year,
    )

    # Calculate medians for each dataframe
    medians = [df.median(axis=0) for df in economic_dataframes]

    # Define the regions
    regions = medians[0].index

    # Calculate the differences for sorting
    max_medians = np.max([median.values for median in medians], axis=0)
    sorted_indices = np.argsort(-max_medians)
    sorted_regions = regions[sorted_indices]

    # Sort medians and economic dataframes
    sorted_medians = [median.iloc[sorted_indices] for median in medians]
    sorted_economic_dataframes = [
        df.iloc[:, sorted_indices] for df in economic_dataframes
    ]

    # Prepare data for Seaborn
    data_list = []
    for dataname, df in zip(datanames, sorted_economic_dataframes):
        df_sorted = df.iloc[:, sorted_indices]
        df_melted = df_sorted.melt(var_name="Region", value_name="Value")
        df_melted["DataType"] = dataname
        data_list.append(df_melted)

    # Concatenate all data
    plot_df = pd.concat(data_list, ignore_index=True)

    # Ensure the 'Region' column is a categorical type with the desired order
    plot_df["Region"] = pd.Categorical(
        plot_df["Region"], categories=sorted_regions, ordered=True
    )

    # Initialize the matplotlib figure
    plt.figure(figsize=(plot_width, plot_height))

    # Create the violin plot
    sns.violinplot(
        data=plot_df,
        x="Region",
        y="Value",
        hue="DataType",
        split=True,
        inner="quartile",
        palette=color_palette,
        scale="width",
        linewidth=1,
    )

    # Overlay median bars
    median_df = pd.DataFrame({"Region": sorted_regions})
    for idx, dataname in enumerate(datanames):
        median_df[dataname] = sorted_medians[idx].values

    # Remove the extra legend that barplot adds
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[: len(datanames)], labels[: len(datanames)], title=None)

    # Set titles and labels
    if plot_title:
        plt.title(plot_title)
    if x_axis_title:
        plt.xlabel(x_axis_title)
    if y_axis_title:
        plt.ylabel(y_axis_title)

    # Rotate x-axis labels if needed
    plt.xticks(rotation=45)

    # Improve layout
    plt.tight_layout()

    # Despine the plot
    sns.despine()

    # Save the plot if required
    if saving and path_to_output and output_file_name:
        plt.savefig(f"{path_to_output}/{output_file_name}.svg", format="svg")

    return plt, economic_dataframes


def plot_violin_comparison_sorted_all_SSPs(
    baseline_path,
    utilitarian_path,
    prioritarian_path,
    region_mapping_path,
    rice_region_dict_path,
    start_year,
    end_year,
    splice_start_year,
    splice_end_year,
    plot_height=12,  # Swapped default width/height for portrait
    plot_width=6,
    color_palette=["salmon", "lightblue", "lightgreen", "orange", "purple"],
    datanames=["Utilitarian", "Prioritarian"],
    plot_title=None,
    x_axis_title=None,
    y_axis_title=None,
    path_to_output=None,
    output_file_name=None,
    saving=False,
    scenario_list=None,
    scenario_index=None,
    data_range=(0, 1200),
    legend=False,
    region_order=None,
):
    # Load baseline emissions
    baseline_emissions = np.load(baseline_path)

    # Select the scenario based on the index provided
    if scenario_list and scenario_index is not None:
        if scenario_index < 0 or scenario_index >= len(scenario_list):
            raise ValueError(
                "Scenario index is out of bounds for the provided scenario list."
            )
        scenario = scenario_list[scenario_index]
        print(f"Selected Scenario: {scenario}")

    baseline_emissions = baseline_emissions[:, :, scenario_index]
    # Expand dimensions to match the shape of utilitarian and prioritarian emissions
    baseline_emissions = np.expand_dims(baseline_emissions, axis=-1)

    # Load UTILITARIAN and PRIORITARIAN emissions data
    utilitarian_emissions_data = np.load(utilitarian_path)
    prioritarian_emissions_data = np.load(prioritarian_path)

    # Calculate abated emissions
    abated_emissions_utilitarian = baseline_emissions - utilitarian_emissions_data
    abated_emissions_prioritarian = baseline_emissions - prioritarian_emissions_data

    # Process economic data
    economic_dataframes = process_economic_data_for_abated_emissions(
        input_data_arrays=[abated_emissions_utilitarian, abated_emissions_prioritarian],
        region_mapping_path=region_mapping_path,
        rice_region_dict_path=rice_region_dict_path,
        start_year=start_year,
        end_year=end_year,
        splice_start_year=splice_start_year,
        splice_end_year=splice_end_year,
    )

    # Calculate medians for each dataframe
    medians = [df.median(axis=0) for df in economic_dataframes]

    # Define the regions
    regions = medians[0].index

    # Calculate the differences for sorting
    max_medians = np.max([median.values for median in medians], axis=0)
    sorted_indices = np.argsort(-max_medians)
    sorted_regions = regions[sorted_indices]

    # Sort medians and economic dataframes
    sorted_medians = [median.iloc[sorted_indices] for median in medians]
    sorted_economic_dataframes = [
        df.iloc[:, sorted_indices] for df in economic_dataframes
    ]

    # Prepare data for Seaborn
    data_list = []
    for dataname, df in zip(datanames, sorted_economic_dataframes):
        df_sorted = df.iloc[:, sorted_indices]
        df_melted = df_sorted.melt(var_name="Region", value_name="Value")
        df_melted["DataType"] = dataname
        data_list.append(df_melted)

    # Concatenate all data
    plot_df = pd.concat(data_list, ignore_index=True)

    if region_order is not None:
        # If a specific order is provided, use it
        plot_df["Region"] = pd.Categorical(
            plot_df["Region"], categories=region_order, ordered=True
        )
        sorted_regions = region_order
    else:
        # Otherwise, use the sorted regions from the median values
        plot_df["Region"] = pd.Categorical(
            plot_df["Region"], categories=sorted_regions, ordered=True
        )
    # Initialize the matplotlib figure (portrait orientation)
    plt.figure(figsize=(plot_width, plot_height))

    # Create the violin plot, swapping x <-> y
    ax = sns.violinplot(
        data=plot_df,
        y="Region",
        x="Value",
        hue="DataType",
        split=True,
        inner="quartile",
        palette=color_palette,
        scale="width",
        linewidth=1,
        order=sorted_regions,
    )

    # Make outline color match fill for all violins
    for artist in ax.collections:
        if hasattr(artist, "set_edgecolor"):
            artist.set_edgecolor(artist.get_facecolor())
            artist.set_linewidth(1)

    # Set the x-axis from 0 to 1000
    plt.xlim(data_range)

    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[: len(datanames)], labels[: len(datanames)], title=None)

    # Set titles and labels -- swap axis titles!
    if plot_title:
        plt.title(plot_title)
    if x_axis_title:
        plt.xlabel(x_axis_title)
    if y_axis_title:
        plt.ylabel(y_axis_title)

    # Rotate y-axis labels if needed
    plt.yticks(rotation=0)

    # Remove small ticks on the Y axis
    plt.tick_params(
        axis="y",
        which="both",
        left=False,
        right=False,
        labelleft=True,
        labelright=False,
    )

    # Add gray lines for each region to separate the violins with alpha 0.5
    for region in sorted_regions:
        plt.axhline(y=region, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)

    # Add a vertical line at x=0 for reference
    # plt.axvline(x=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Improve layout
    plt.tight_layout()
    sns.despine()
    plt.legend().set_visible(legend)

    # Save the plot if required
    if saving and path_to_output and output_file_name:
        plt.savefig(f"{path_to_output}/{output_file_name}.svg", format="svg")

    return plt, economic_dataframes


def process_economic_data_for_barchart(
    input_data_paths,
    region_mapping_path,
    rice_region_dict_path,
    start_year,
    end_year,
    splice_start_year,
    splice_end_year,
    data_timestep=5,
    timestep=1,
):
    """
    Process economic data for barchart by aggregating regional economic damages over a specified time horizon.

    Args:
        input_data_paths (list): List of file paths for different economic data to be loaded as numpy arrays.
        region_mapping_path (str): File path for the region mapping JSON.
        rice_region_dict_path (str): File path for the rice region dictionary JSON.
        start_year (int): The start year for the model time horizon.
        end_year (int): The end year for the model time horizon.
        splice_start_year (int): The start year for splicing the data.
        splice_end_year (int): The end year for splicing the data.
        data_timestep (int): The data time step, default is 5.
        timestep (int): The time step for year-to-timestep conversion, default is 1.

    Returns:
        list: A list of pandas DataFrames containing the aggregated economic data for each input data path.
    """

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    data_loader = DataLoader()

    # Load the region mapping from the JSON file
    with open(region_mapping_path, "r") as f:
        region_mapping_json = json.load(f)

    # Load the rice region dictionary from the JSON file
    with open(rice_region_dict_path, "r") as f:
        rice_50_dict_ISO3 = json.load(f)

    # Prepare the data container
    aggregated_dataframes = []

    # Iterate over each input data path to load and process data
    for data_path in input_data_paths:
        economic_data = np.load(data_path)

        # Aggregate the regions
        region_list, economic_data_aggregated = justice_region_aggregator(
            data_loader, region_mapping_json, economic_data
        )

        # Get year to time step
        start_time_step = time_horizon.year_to_timestep(
            splice_start_year, timestep=timestep
        )
        end_time_step = time_horizon.year_to_timestep(
            splice_end_year, timestep=timestep
        )

        # Slice the data
        economic_data_aggregated = economic_data_aggregated[
            :, start_time_step:end_time_step
        ]

        # Sum up over the years
        economic_data_aggregated = np.sum(economic_data_aggregated, axis=1)

        # Convert to DataFrame with region_list as columns
        economic_data_df = pd.DataFrame(economic_data_aggregated.T, columns=region_list)

        # Add to result list
        aggregated_dataframes.append(economic_data_df)

    return aggregated_dataframes


def plot_comparison_bar_chart_sorted(
    input_data_paths,
    path_to_output,
    output_file_name,
    region_mapping_path,
    rice_region_dict_path,
    start_year,
    end_year,
    splice_start_year,
    splice_end_year,
    data_timestep=5,
    timestep=1,
    bar_width=0.35,
    plot_height=600,
    plot_width=1200,
    color_palette=["salmon", "lightblue", "lightgreen", "orange", "purple"],
    datanames=["Utilitarian", "Prioritarian", "Egalitarian", "Sufficientarian"],
    plot_title=None,
    x_axis_title=None,
    y_axis_title=None,
    saving=False,
):
    """
    Plot a comparison bar chart for economic data between two different scenarios.

    Args:
        economic_dataframes (list): List of pandas DataFrames containing the economic data for each scenario.
        region_mapping_path (str): File path for the region mapping JSON.
        rice_region_dict_path (str): File path for the rice region dictionary JSON.
        start_year (int): The start year for the model time horizon.
        end_year (int): The end year for the model time horizon.
        splice_start_year (int): The start year for splicing the data.
        splice_end_year (int): The end year for splicing the data.
        data_timestep (int): The data time step, default is 5.
        timestep (int): The time step for year-to-timestep conversion, default is 1.
    """

    economic_dataframes = process_economic_data_for_barchart(
        input_data_paths=input_data_paths,
        region_mapping_path=region_mapping_path,
        rice_region_dict_path=rice_region_dict_path,
        start_year=start_year,
        end_year=end_year,
        splice_start_year=splice_start_year,
        splice_end_year=splice_end_year,
    )

    # Loop through the economic dataframes to calculate means and standard deviations
    means = []
    stds = []

    for idx, economic_data in enumerate(economic_dataframes):
        # Calculate mean and standard deviation for each region
        mean = economic_data.mean(axis=0)
        std = economic_data.std(axis=0)

        # Append to the lists
        means.append(mean)
        stds.append(std)

    # Define the regions
    regions = means[0].index

    # Calculate the differences for sorting
    max_min_diffs = np.max(means, axis=0) - np.min(means, axis=0)
    sorted_indices = np.argsort(-max_min_diffs)
    sorted_regions = regions[sorted_indices]

    # Sort means and stds according to the sorted region indices
    sorted_means = [mean.iloc[sorted_indices] for mean in means]
    sorted_stds = [std.iloc[sorted_indices] for std in stds]

    # Create the figure by looping through the dataframes and add_trace for each formulation
    fig = go.Figure()

    for idx, sorted_mean in enumerate(sorted_means):
        # Add bars for the mean
        fig.add_trace(
            go.Bar(
                x=sorted_regions,
                y=sorted_mean,
                error_y=dict(type="data", array=sorted_stds[idx]),
                name=datanames[idx],
                marker_color=color_palette[idx],
            )
        )

    # Update layout
    fig.update_layout(
        title=plot_title,
        xaxis_title=x_axis_title,
        yaxis_title=y_axis_title,
        barmode="group",
        xaxis_tickangle=-45,
        template="plotly_white",
    )
    # Remove gridlines
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)

    # Show y axis with out ticks
    fig.update_yaxes(
        showticklabels=True,
        showline=True,
        linewidth=1,
        linecolor="black",
        ticks="outside",
    )
    # Set the figure size
    fig.update_layout(width=plot_width, height=plot_height)

    # Save the plot
    if saving:
        # Assert if path_to_output and output_file_name is None
        assert path_to_output, "No path to output provided for saving."
        assert output_file_name, "No output file name provided for saving."

        fig.write_image(path_to_output + "/" + output_file_name + ".svg")

    return fig


def plot_comparison_bar_chart(
    input_data_paths,
    region_mapping_path,
    rice_region_dict_path,
    start_year,
    end_year,
    splice_start_year,
    splice_end_year,
    data_timestep=5,
    timestep=1,
    bar_width=0.35,
    plot_height=600,
    plot_width=1200,
    color_palette=["salmon", "lightblue", "lightgreen", "orange", "purple"],
    datanames=["Utilitarian", "Prioritarian", "Egalitarian", "Sufficientarian"],
    plot_title=None,
    x_axis_title=None,
    y_axis_title=None,
):
    """
    Plot a comparison bar chart for economic data between two different scenarios.

    Args:
        economic_dataframes (list): List of pandas DataFrames containing the economic data for each scenario.
        region_mapping_path (str): File path for the region mapping JSON.
        rice_region_dict_path (str): File path for the rice region dictionary JSON.
        start_year (int): The start year for the model time horizon.
        end_year (int): The end year for the model time horizon.
        splice_start_year (int): The start year for splicing the data.
        splice_end_year (int): The end year for splicing the data.
        data_timestep (int): The data time step, default is 5.
        timestep (int): The time step for year-to-timestep conversion, default is 1.
    """

    economic_dataframes = process_economic_data_for_barchart(
        input_data_paths=input_data_paths,
        region_mapping_path=region_mapping_path,
        rice_region_dict_path=rice_region_dict_path,
        start_year=start_year,
        end_year=end_year,
        splice_start_year=splice_start_year,
        splice_end_year=splice_end_year,
    )

    # Loop through the economic dataframes to calculate means and standard deviations
    means = []
    stds = []

    for idx, economic_data in enumerate(economic_dataframes):
        # Calculate mean and standard deviation for each region
        mean = economic_data.mean(axis=0)
        std = economic_data.std(axis=0)

        # Append to the lists
        means.append(mean)
        stds.append(std)

    # Define the regions
    regions = means[0].index

    # Create the figure by looping through the dataframes and add_trace for each formulation
    fig = go.Figure()

    for idx, mean in enumerate(means):
        # Add bars for the mean
        fig.add_trace(
            go.Bar(
                x=regions,
                y=mean,
                error_y=dict(type="data", array=stds[idx]),
                name=datanames[idx],
                marker_color=color_palette[idx],
            )
        )

    # Update layout
    fig.update_layout(
        title=plot_title,
        xaxis_title=x_axis_title,
        yaxis_title=y_axis_title,
        barmode="group",
        xaxis_tickangle=-45,
        template="plotly_white",
    )
    # Remove gridlines
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    # Set the figure size
    fig.update_layout(width=plot_width, height=plot_height)

    return fig


# TODO: Under Construction
def plot_ssp_rcp_subplots(
    path_to_data="data/reevaluation",
    path_to_output="data/reevaluation",
    variable_name="global_temperature",
    scenario_list=[],
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    output_file_names=[],
    colourmap="bright",
    data_loader=None,
    sns_set_style="white",
    figsize=(50, 24),
    font_scale=3,
    subplot_rows=2,
    subplot_columns=4,
    alpha=0.07,
    lower_percentile_value=5,
    upper_percentile_value=95,
    title_font_size=20,
    main_title="",
    yaxis_lower_limit=0,
    yaxis_upper_limit=8,
):

    # Assert if scenario list, output file names, and data loader is None
    assert scenario_list, "No scenario list provided for visualization."
    assert output_file_names, "No output file names provided for visualization."
    assert data_loader, "Data loader is not provided."

    # region_list = data_loader.REGION_LIST
    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )

    list_of_years = time_horizon.model_time_horizon
    # columns = list_of_years

    sns.set_style(sns_set_style)

    # Create subplots in grid of 4 rows and 2 columns
    fig, axs = plt.subplots(subplot_rows, subplot_columns, figsize=figsize)

    sns.set_theme(font_scale=font_scale)

    # Reshape axs to 1D for easy iteration
    axs = axs.ravel()

    lines = []

    # colors = ["red", "orange", "green", "blue"]
    color_palette = sns.color_palette(colourmap)
    # Iterate through each scenario list and iterate through each output file name to read the pickle file
    for scenario_idx, scenario in enumerate(scenario_list):
        for pf_idx, output_file_name in enumerate(output_file_names):
            with open(
                f"{path_to_data}/{output_file_name}_{scenario}_{variable_name}.pkl",
                "rb",
            ) as f:
                loaded_data = pickle.load(f)

                # Check if the data is a 3D array
                if len(loaded_data.shape) == 3:
                    # Sum up all the regions
                    loaded_data = np.sum(loaded_data, axis=0)
                elif len(loaded_data.shape) == 2:
                    loaded_data = loaded_data.T

                # Calculate the 5th and 95th percentile
                lower_percentile = np.percentile(
                    loaded_data, lower_percentile_value, axis=1
                )
                upper_percentile = np.percentile(
                    loaded_data, upper_percentile_value, axis=1
                )

                # Fill between the 5th and 95th percentile
                axs[scenario_idx].fill_between(
                    list_of_years,
                    lower_percentile,
                    upper_percentile,
                    alpha=alpha,
                    color=color_palette[pf_idx],
                )

                # Mean across ensemble members
                loaded_data = np.mean(loaded_data, axis=1)

                # Plot the data
                line = sns.lineplot(
                    x=list_of_years,
                    y=loaded_data,
                    ax=axs[scenario_idx],
                    color=color_palette[pf_idx],
                    label=output_file_name,
                )  #
                lines.append(line)
                # Set the title and axis labels
                axs[scenario_idx].title.set_fontsize(title_font_size)

                axs[scenario_idx].set_title(scenario)

                # Set font size for tick labels
                axs[scenario_idx].tick_params(
                    axis="both", which="major", labelsize=title_font_size
                )
                # axs[scenario_idx].set_xlabel('Year')
                axs[scenario_idx].set_ylabel("")
                # Styling each subplot
                axs[scenario_idx].spines["right"].set_visible(False)
                axs[scenario_idx].spines["top"].set_visible(False)
                axs[scenario_idx].xaxis.set_ticks_position("bottom")
                axs[scenario_idx].yaxis.set_ticks_position("left")
                axs[scenario_idx].set_ylim(yaxis_lower_limit, yaxis_upper_limit)

    # Remove the unused subplots
    for i in range(len(scenario_list), len(axs)):
        fig.delaxes(axs[i])

    # Add title to the figure
    fig.suptitle(main_title, fontsize=title_font_size * 2)
    # Adjust the layout and spacing
    fig.tight_layout()

    # Save the figure
    if not os.path.exists(path_to_output):
        os.makedirs(path_to_output)

    plt.savefig(f"{path_to_output}/{variable_name}_subplots.png", dpi=300)

    return fig


def plot_stacked_area_chart_with_baseline_emissions(
    variable_name=None,
    region_name_path="data/input/rice50_region_names.json",
    path_to_data="data/temporary",
    path_to_output="./data/plots",
    baseline_emissions_path="data/temporary/baseline_emissions_16.npy",
    input_data=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    output_titles=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    scenario_list=[],
    title=None,
    title_x=0.5,
    xaxis_label=None,
    yaxis_label=None,
    legend_label=None,
    colour_palette=px.colors.qualitative.Light24,
    height=800,
    width=1200,
    visualization_start_year=2015,
    visualization_end_year=2300,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    template="plotly_white",
    plot_title=None,
    groupnorm=None,
    region_aggegation=True,
    region_dict=None,
    saving=False,
    fontsize=16,
    yaxis_lower_limit=0,
    yaxis_upper_limit=25,
    show_legend=True,
    filetype=".pkl",
    regional_order=None,
):

    # Assert if input_data list, scenario_list and output_titles list is None
    assert input_data, "No input data provided for visualization."
    assert output_titles, "No output titles provided for visualization."
    assert scenario_list, "No scenario list provided for visualization."

    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    data_loader = DataLoader()

    region_list = data_loader.REGION_LIST

    if region_aggegation == True:
        assert region_dict, "Region dictionary is not provided."
        # region_list = list(region_dict.keys())
    else:
        with open(region_name_path, "r") as f:
            region_names = json.load(f)

        # Use region list to get the region names using the region names dictionary
        region_list = [region_names[region] for region in region_list]
        # Convert into a flat list
        region_list = [item for sublist in region_list for item in sublist]

    # print(region_list)

    # Load the data
    # Enumerate through the input data and load the data
    for idx, file in enumerate(input_data):
        for scenario in scenario_list:
            print("Loading data for: ", scenario, " - ", file)
            # Check if the file is pickle or numpy
            if ".npy" in filetype:
                data = np.load(
                    path_to_data
                    + "/"
                    + file
                    + "_"
                    + scenario
                    + "_"
                    + variable_name
                    + ".npy"
                )
            else:
                with open(
                    path_to_data
                    + "/"
                    + file
                    + "_"
                    + scenario
                    + "_"
                    + variable_name
                    + ".pkl",
                    "rb",
                ) as f:
                    data = pickle.load(f)

            if baseline_emissions_path:
                baseline_emissions = np.load(baseline_emissions_path)

                print("Baseline emissions shape: ", baseline_emissions.shape)
                print("Data shape: ", data.shape)

            # Check if region_aggegation is True
            if region_aggegation:
                # Aggregated Input Data
                region_list, data = justice_region_aggregator(
                    data_loader=data_loader, region_config=region_dict, data=data
                )

                if baseline_emissions_path:

                    region_list, baseline_emissions = justice_region_aggregator(
                        data_loader=data_loader,
                        region_config=region_dict,
                        data=baseline_emissions,
                    )
                    # Take mean over the ensemble dimension
                    baseline_emissions = np.mean(baseline_emissions, axis=2)

                    # Convert to dataframe
                    baseline_emissions = pd.DataFrame(
                        baseline_emissions, index=region_list, columns=list_of_years
                    )

                    # Create the slice according to visualization years
                    baseline_emissions = baseline_emissions.loc[
                        :, visualization_start_year:visualization_end_year
                    ]

            # Check shape of data
            if len(data.shape) == 3:
                data = np.mean(data, axis=2)

            # Create a dataframe from the data
            data = pd.DataFrame(data, index=region_list, columns=list_of_years)

            # Create the slice according to visualization years
            data = data.loc[:, visualization_start_year:visualization_end_year]

            if baseline_emissions_path:
                abated_emissions = baseline_emissions - data

                # Update the name of regions in the abated_emissions dataframe by adding _abated
                abated_emissions.index = [
                    region + "_abated" for region in abated_emissions.index
                ]

                # Concatenate the dataframes abaated_emissions and data but keep the similar region names together
                data = pd.concat([data, abated_emissions])

                # Shape of the data

            print("Region list: ", region_list)

            if regional_order is not None:
                region_list = regional_order

            # Create plotly figure
            fig = px.area(
                data.T,
                x=data.columns,
                y=data.index,
                title=plot_title,
                template=template,
                labels={"value": variable_name, "variable": "Region", "x": "Year"},
                height=height,
                width=width,
                color_discrete_sequence=colour_palette,
                groupnorm=groupnorm,
                category_orders={"variable": region_list},
            )
            if groupnorm is None:
                fig.update_layout(yaxis_range=[yaxis_lower_limit, yaxis_upper_limit])

            # Update layout
            fig.update_layout(
                legend_title_text=legend_label,
                # X-axis label
                xaxis_title=xaxis_label,
                # Y-axis label
                yaxis_title=yaxis_label,
                title_text=title,
                title_x=title_x,
                font=dict(size=fontsize),
                legend_traceorder="reversed",
                # legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
            )
            # Check if display legend is True
            if show_legend == False:
                fig.update_layout(showlegend=False)

            # Remove gridlines
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(showgrid=False)

            # Show ticks on x and y axes with axis lines
            fig.update_xaxes(
                showline=True, linewidth=1, linecolor="black", ticks="outside"
            )
            fig.update_yaxes(
                showline=True, linewidth=1, linecolor="black", ticks="outside"
            )

            # Set fontsize for tick labels
            fig.update_xaxes(tickfont=dict(size=fontsize))

            if saving:
                # Save the figure
                if not os.path.exists(path_to_output):
                    os.makedirs(path_to_output)

                output_file_name = (
                    variable_name + "_" + output_titles[idx] + "_" + scenario
                )
                print(
                    "Saving plot for: ",
                    scenario,
                    " - ",
                    output_file_name,
                    " at ",
                    path_to_output,
                )
                fig.write_image(
                    path_to_output + "/" + output_file_name + "_v2_with_abated" + ".svg"
                )

    return fig, data, abated_emissions


def plot_stacked_area_chart_with_baseline_emissions_v2(
    variable_name=None,
    region_name_path="data/input/rice50_region_names.json",
    path_to_data="data/temporary",
    path_to_output="./data/plots",
    baseline_emissions=None,
    input_data=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    output_titles=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    scenario_list=[],
    title=None,
    title_x=0.5,
    xaxis_label=None,
    yaxis_label=None,
    legend_label=None,
    colour_palette=px.colors.qualitative.Light24,
    height=800,
    width=1200,
    visualization_start_year=2015,
    visualization_end_year=2300,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    template="plotly_white",
    plot_title=None,
    groupnorm=None,
    region_aggegation=True,
    region_dict=None,
    saving=False,
    fontsize=16,
    yaxis_lower_limit=0,
    yaxis_upper_limit=25,
    show_legend=True,
    filetype=".pkl",
    regional_order=None,
):

    # Assert if input_data list, scenario_list and output_titles list is None
    assert input_data, "No input data provided for visualization."
    assert output_titles, "No output titles provided for visualization."
    assert scenario_list, "No scenario list provided for visualization."

    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    data_loader = DataLoader()

    region_list = data_loader.REGION_LIST

    if region_aggegation == True:
        assert region_dict, "Region dictionary is not provided."

    else:
        with open(region_name_path, "r") as f:
            region_names = json.load(f)

        # Use region list to get the region names using the region names dictionary
        region_list = [region_names[region] for region in region_list]
        # Convert into a flat list
        region_list = [item for sublist in region_list for item in sublist]

    # Load the data
    # Enumerate through the input data and load the data
    for idx, file in enumerate(input_data):
        for scenario in scenario_list:
            print("Loading data for: ", scenario, " - ", file)
            # Check if the file is pickle or numpy
            if ".npy" in filetype:
                data = np.load(
                    path_to_data
                    + "/"
                    + file
                    + "_"
                    + scenario
                    + "_"
                    + variable_name
                    + ".npy"
                )
            else:
                with open(
                    path_to_data
                    + "/"
                    + file
                    + "_"
                    + scenario
                    + "_"
                    + variable_name
                    + ".pkl",
                    "rb",
                ) as f:
                    data = pickle.load(f)

            if baseline_emissions is not None:

                print("Baseline emissions shape: ", baseline_emissions.shape)
                # if shape is 2, tile it to 3
                if len(baseline_emissions.shape) == 2:
                    baseline_emissions = np.tile(
                        baseline_emissions[:, :, np.newaxis], (1, 1, 1001)
                    )

                print("New Shape: ", baseline_emissions.shape)

            # Check if region_aggegation is True
            if region_aggegation:
                # Aggregated Input Data
                region_list, data = justice_region_aggregator(
                    data_loader=data_loader, region_config=region_dict, data=data
                )

                if baseline_emissions is not None:

                    region_list, baseline_emissions = justice_region_aggregator(
                        data_loader=data_loader,
                        region_config=region_dict,
                        data=baseline_emissions,
                    )
                    # Take mean over the ensemble dimension
                    baseline_emissions = np.mean(baseline_emissions, axis=2)

                    # Convert to dataframe
                    baseline_emissions = pd.DataFrame(
                        baseline_emissions, index=region_list, columns=list_of_years
                    )

                    # Create the slice according to visualization years
                    baseline_emissions = baseline_emissions.loc[
                        :, visualization_start_year:visualization_end_year
                    ]

            # Check shape of data
            if len(data.shape) == 3:
                data = np.mean(data, axis=2)

            # Create a dataframe from the data
            data = pd.DataFrame(data, index=region_list, columns=list_of_years)

            # Create the slice according to visualization years
            data = data.loc[:, visualization_start_year:visualization_end_year]

            if baseline_emissions is not None:
                abated_emissions = baseline_emissions - data
                # Make sure no negative values
                abated_emissions[abated_emissions < 0] = 0

                # Update the name of regions in the abated_emissions dataframe by adding _abated
                abated_emissions.index = [
                    region + "_abated" for region in abated_emissions.index
                ]

                # Concatenate the dataframes abaated_emissions and data but keep the similar region names together
                data = pd.concat([data, abated_emissions])

            print("Region list: ", region_list)

            if regional_order is not None:
                region_list = regional_order

            # Create plotly figure
            fig = px.area(
                data.T,
                x=data.columns,
                y=data.index,
                title=plot_title,
                template=template,
                labels={"value": variable_name, "variable": "Region", "x": "Year"},
                height=height,
                width=width,
                color_discrete_sequence=colour_palette,
                groupnorm=groupnorm,
                category_orders={"variable": region_list},
            )
            if groupnorm is None:
                fig.update_layout(yaxis_range=[yaxis_lower_limit, yaxis_upper_limit])

            # Update layout
            fig.update_layout(
                legend_title_text=legend_label,
                # X-axis label
                xaxis_title=xaxis_label,
                # Y-axis label
                yaxis_title=yaxis_label,
                title_text=title,
                title_x=title_x,
                font=dict(size=fontsize),
                legend_traceorder="reversed",
                # legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
            )
            # Check if display legend is True
            if show_legend == False:
                fig.update_layout(showlegend=False)

            # Remove gridlines
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(showgrid=False)

            # Show ticks on x and y axes with axis lines
            fig.update_xaxes(
                showline=True, linewidth=1, linecolor="black", ticks="outside"
            )
            fig.update_yaxes(
                showline=True, linewidth=1, linecolor="black", ticks="outside"
            )

            # Set fontsize for tick labels
            fig.update_xaxes(tickfont=dict(size=fontsize))

            if saving:
                # Save the figure
                if not os.path.exists(path_to_output):
                    os.makedirs(path_to_output)

                output_file_name = (
                    variable_name + "_" + output_titles[idx] + "_" + scenario
                )
                print("Saving plot for: ", scenario, " - ", output_file_name)
                fig.write_image(
                    path_to_output + "/" + output_file_name + "_v2_with_abated" + ".svg"
                )

    return fig, data, abated_emissions


def plot_stacked_area_chart(
    variable_name=None,
    region_name_path="data/input/rice50_region_names.json",
    path_to_data="data/reevaluation",
    path_to_output="./data/plots",
    input_data=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    output_titles=["Utilitarian", "Egalitarian", "Prioritarian", "Sufficientarian"],
    scenario_list=[],
    title=None,
    title_x=0.5,
    xaxis_label=None,
    yaxis_label=None,
    legend_label=None,
    colour_palette=px.colors.qualitative.Light24,
    height=800,
    width=1200,
    visualization_start_year=2015,
    visualization_end_year=2300,
    start_year=2015,
    end_year=2300,
    data_timestep=5,
    timestep=1,
    template="plotly_white",
    plot_title=None,
    groupnorm=None,
    region_aggegation=True,
    region_dict=None,
    saving=False,
    fontsize=16,
    yaxis_lower_limit=0,
    yaxis_upper_limit=25,
    show_legend=True,
    filetype=".pkl",
    regional_order=None,
):

    # Assert if input_data list, scenario_list and output_titles list is None
    assert input_data, "No input data provided for visualization."
    assert output_titles, "No output titles provided for visualization."
    assert scenario_list, "No scenario list provided for visualization."

    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    data_loader = DataLoader()

    region_list = data_loader.REGION_LIST

    if region_aggegation == True:
        assert region_dict, "Region dictionary is not provided."
        # region_list = list(region_dict.keys())
    else:
        with open(region_name_path, "r") as f:
            region_names = json.load(f)

        # Use region list to get the region names using the region names dictionary
        region_list = [region_names[region] for region in region_list]
        # Convert into a flat list
        region_list = [item for sublist in region_list for item in sublist]

    # print(region_list)

    # Load the data
    # Enumerate through the input data and load the data
    for idx, file in enumerate(input_data):
        for scenario in scenario_list:
            print("Loading data for: ", scenario, " - ", file)
            # Check if the file is pickle or numpy
            if ".npy" in filetype:
                data = np.load(
                    path_to_data
                    + "/"
                    + file
                    + "_"
                    + scenario
                    + "_"
                    + variable_name
                    + ".npy"
                )
            else:
                with open(
                    path_to_data
                    + "/"
                    + file
                    + "_"
                    + scenario
                    + "_"
                    + variable_name
                    + ".pkl",
                    "rb",
                ) as f:
                    data = pickle.load(f)

            # Check if region_aggegation is True
            if region_aggegation:
                # Aggregated Input Data
                region_list, data = justice_region_aggregator(
                    data_loader=data_loader, region_config=region_dict, data=data
                )

            # Check shape of data
            if len(data.shape) == 3:
                data = np.mean(data, axis=2)

            # Create a dataframe from the data
            data = pd.DataFrame(data, index=region_list, columns=list_of_years)

            # Create the slice according to visualization years
            data = data.loc[:, visualization_start_year:visualization_end_year]

            print("Region list: ", region_list)

            if regional_order is not None:
                region_list = regional_order

            # Create plotly figure
            fig = px.area(
                data.T,
                x=data.columns,
                y=data.index,
                title=plot_title,
                template=template,
                labels={"value": variable_name, "variable": "Region", "x": "Year"},
                height=height,
                width=width,
                color_discrete_sequence=colour_palette,
                groupnorm=groupnorm,
                category_orders={"variable": region_list},
            )
            if groupnorm is None:
                fig.update_layout(yaxis_range=[yaxis_lower_limit, yaxis_upper_limit])

            # Update layout
            fig.update_layout(
                legend_title_text=legend_label,
                # X-axis label
                xaxis_title=xaxis_label,
                # Y-axis label
                yaxis_title=yaxis_label,
                title_text=title,
                title_x=title_x,
                font=dict(size=fontsize),
                legend_traceorder="reversed",
                # legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
            )
            # Check if display legend is True
            if show_legend == False:
                fig.update_layout(showlegend=False)

            # Remove gridlines
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(showgrid=False)

            # Show ticks on x and y axes with axis lines
            fig.update_xaxes(
                showline=True, linewidth=1, linecolor="black", ticks="outside"
            )
            fig.update_yaxes(
                showline=True, linewidth=1, linecolor="black", ticks="outside"
            )

            # Set fontsize for tick labels
            fig.update_xaxes(tickfont=dict(size=fontsize))

            if saving:
                # Save the figure
                if not os.path.exists(path_to_output):
                    os.makedirs(path_to_output)

                output_file_name = (
                    variable_name + "_" + output_titles[idx] + "_" + scenario
                )
                print("Saving plot for: ", scenario, " - ", output_file_name)
                fig.write_image(
                    path_to_output + "/" + output_file_name + "_v1" + ".svg"
                )

    return fig


def plot_hypervolume(
    path_to_data="data/convergence_metrics",
    path_to_output="./data/plots/convergence_plots",
    input_data={},  # Dictionary with input data types as keys and lists of seed files as values
    xaxis_title="Number of Function Evaluations",
    yaxis_title="Hypervolume",
    linewidth=3,
    colour_palette=px.colors.qualitative.Dark24,
    template="plotly_white",
    yaxis_upper_limit=0.7,
    title_x=0.5,
    width=1000,
    height=800,
    fontsize=15,
    saving=False,
):
    # Assert if input_data dictionary is empty
    assert input_data, "No input data provided for visualization."

    # Loop through the input data dictionary
    for idx, (data_type, seed_files) in enumerate(input_data.items()):
        fig = go.Figure()

        for seed_idx, file in enumerate(seed_files):
            data = pd.read_csv(path_to_data + "/" + file)
            # Keep only nfe and hypervolume columns
            data = data[["nfe", "hypervolume"]]
            data = data.sort_values(by="nfe")

            seed_number = file.split("_")[-2].split(".")[0]
            # Add the seed data to the plot
            fig.add_trace(
                go.Scatter(
                    x=data["nfe"],
                    y=data["hypervolume"],
                    fill="none",
                    mode="lines",
                    line=dict(
                        color=colour_palette[seed_idx % len(colour_palette)],
                        width=linewidth,
                    ),
                    name=f"Seed {seed_idx + 1} ({seed_number})",
                )
            )

        # Convert the data_type from all uppercase to title case
        titletext = data_type.title()

        # Set the chart title and axis labels
        fig.update_layout(
            title=dict(text=titletext),
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            width=width,
            height=height,
            template=template,
            yaxis_range=[0, yaxis_upper_limit],
            title_x=title_x,
            font=dict(size=fontsize),
        )

        # Avoid zero tick in the y-axis - minor cosmetic change
        fig.update_yaxes(tickvals=(np.arange(0, yaxis_upper_limit, 0.1))[1:])

        # Get rid of gridlines
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False)

        # Show x and y axis with black lines and ticks
        fig.update_xaxes(showline=True, linewidth=2, linecolor="black", ticks="outside")
        fig.update_yaxes(showline=True, linewidth=2, linecolor="black", ticks="outside")

        # Set fontsize for tick labels
        fig.update_xaxes(tickfont=dict(size=fontsize))
        fig.update_yaxes(tickfont=dict(size=fontsize))
        # Save the figure
        if not os.path.exists(path_to_output):
            os.makedirs(path_to_output)

        if saving:
            output_file_name = f"{titletext}_hypervolume_plot"
            fig.write_image(path_to_output + "/" + output_file_name + ".svg")

    return fig


def plot_regional_emissions_with_boxplots(
    utilitarian_path,
    prioritarian_path,
    start_year,
    end_year,
    data_timestep,
    timestep,
    visualization_start_year,
    visualization_end_year,
    region_index,
    yaxis_range,
    opacity,
    plot_title,
    xaxis_title,
    yaxis_title,
    template,
    width,
    height,
    color_palette=["#fc8d62", "#8da0cb"],
    saving=False,
    output_path=None,
):
    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon
    data_loader = DataLoader()
    region_list = data_loader.REGION_LIST

    # Load Region Names
    with open("data/input/rice50_region_names.json", "r") as f:
        region_mapping = json.load(f)

    region_list = [region_mapping[region] for region in region_list]
    region_name = region_list[region_index]
    region_name = region_name[0]

    # Load as npy
    emissions_utilitarian = np.load(utilitarian_path)
    emissions_prioritarian = np.load(prioritarian_path)

    # Select region
    emissions_utilitarian = emissions_utilitarian[region_index, :, :]
    emissions_prioritarian = emissions_prioritarian[region_index, :, :]

    # Convert to dataframe with years as columns
    emissions_utilitarian = pd.DataFrame(emissions_utilitarian.T, columns=list_of_years)
    emissions_prioritarian = pd.DataFrame(
        emissions_prioritarian.T, columns=list_of_years
    )

    # Only select up to visualization_end_year columns
    emissions_utilitarian = emissions_utilitarian.loc[
        :, visualization_start_year:visualization_end_year
    ]
    emissions_prioritarian = emissions_prioritarian.loc[
        :, visualization_start_year:visualization_end_year
    ]

    # Transpose the dataframes
    emissions_utilitarian = emissions_utilitarian.T
    emissions_prioritarian = emissions_prioritarian.T

    # Create subplots: 1 row, 2 columns
    fig = make_subplots(rows=1, cols=2, column_widths=[0.7, 0.3])

    # Add traces for utilitarian emissions
    for i in range(emissions_utilitarian.shape[1]):
        fig.add_trace(
            go.Scatter(
                x=emissions_utilitarian.index,
                y=emissions_utilitarian.iloc[:, i],
                mode="lines",
                line=dict(color=color_palette[0], width=0.5),
                opacity=opacity,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # Add traces for prioritarian emissions
    for i in range(emissions_prioritarian.shape[1]):
        fig.add_trace(
            go.Scatter(
                x=emissions_prioritarian.index,
                y=emissions_prioritarian.iloc[:, i],
                mode="lines",
                line=dict(color=color_palette[1], width=0.5),
                opacity=opacity,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # Add box plots for the last year
    utilitarian_last_year_data = emissions_utilitarian.iloc[-1]
    prioritarian_last_year_data = emissions_prioritarian.iloc[-1]

    fig.add_trace(
        go.Box(
            y=utilitarian_last_year_data,
            name="Utilitarian",
            marker=dict(color=color_palette[0]),
            width=0.2,
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Box(
            y=prioritarian_last_year_data,
            name="Prioritarian",
            marker=dict(color=color_palette[1]),
            width=0.2,
        ),
        row=1,
        col=2,
    )

    # Styling the box plot
    fig.update_traces(marker=dict(line=dict(width=0.3, color="gray")), row=1, col=2)

    # Update layout
    fig.update_layout(
        title=plot_title + f" for {region_name}",
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template=template,
        height=height,
        width=width,
    )

    # Adjust subplot layouts
    fig.update_yaxes(
        title_text=yaxis_title, range=yaxis_range, showgrid=False, row=1, col=1
    )
    fig.update_yaxes(
        showticklabels=False, range=yaxis_range, showgrid=False, row=1, col=2
    )
    fig.update_xaxes(title_text=xaxis_title, showgrid=False, row=1, col=1)

    # Show y axis line on the first y-axis with ticks
    fig.update_yaxes(
        showline=True,
        showticklabels=True,
        row=1,
        col=1,
        linewidth=1,
        linecolor="black",
        ticks="outside",
    )
    # Show x axis line on the first x-axis with ticks
    fig.update_xaxes(
        showline=True,
        showticklabels=True,
        row=1,
        col=1,
        linewidth=1,
        linecolor="black",
        ticks="outside",
    )

    # Adjust the width of the first subplot (column=1) to be more than the second subplot (column=2)
    fig.update_layout(
        xaxis=dict(domain=[0, 0.8]),  # First subplot takes 80% of the width
        xaxis2=dict(
            domain=[0.90, 1]
        ),  # Second subplot takes the remaining 10% of the width
    )

    if saving:
        # Save the figure as svg
        fig.write_image(f"{output_path}/emission_pathways_{region_name}_emissions.svg")

    # Show the figure
    return fig


def plot_regret_heatmap(
    data,
    figsize=(15, 10),
    font_scale=1.5,
    set_style="white",
    cmap="vlag",
    center=0,
    square=False,
    linewidths=0,
    cbar_shrink=0.8,
    cbar_label="",
    title="",
    xlabel="Scenario",
    ylabel="Policy Index",
    show_values=False,
    fmt=".2f",
    annot_kws=None,
    save_path=None,
    show=True,
    xtick_labelsize=None,
    ytick_labelsize=None,
    scaling=False,  # ← new flag: if True, min–max scale to [-1,1]
):
    """
    Plot a seaborn heatmap of `data` (DataFrame).
    If scaling=True, data is min–max scaled into [-1,1] before plotting.
    """
    sns.set_theme(font_scale=font_scale)
    sns.set_style(set_style)
    plt.figure(figsize=figsize)

    # 1) optionally scale the data into [-1,1]
    if scaling:
        d = data.astype(float)
        mn, mx = d.values.min(), d.values.max()
        if mx != mn:
            plot_data = (d - mn) / (mx - mn) * 2 - 1
        else:
            plot_data = d * 0.0
        vmin, vmax = -1, 1
    else:
        plot_data = data
        vmin = vmax = None

    # 2) draw the heatmap
    ax = sns.heatmap(
        plot_data,
        cmap=cmap,
        center=center,
        square=square,
        linewidths=linewidths,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"shrink": cbar_shrink, "label": cbar_label},
        annot=show_values,
        fmt=fmt,
        annot_kws=annot_kws or {},
        xticklabels=True,
        yticklabels=True,
    )
    ax.set_aspect("auto")

    # 3) adjust tick label sizes
    if xtick_labelsize is not None:
        ax.tick_params(axis="x", labelsize=xtick_labelsize)
    if ytick_labelsize is not None:
        ax.tick_params(axis="y", labelsize=ytick_labelsize)

    # 4) titles and labels
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()

    # 5) save or show
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=300)
    if show:
        plt.show()

    return ax


def plot_regional_emissions_comparison_with_boxplots(
    data_paths,  # List of paths for the data
    start_year,
    end_year,
    data_timestep,
    timestep,
    visualization_start_year,
    visualization_end_year,
    yaxis_range,
    opacity,
    plot_title,
    xaxis_title,
    yaxis_title,
    template,
    width,
    height,
    baseline_path=None,
    colors=[
        "rgba(252, 141, 98, 0.8)",
        "rgba(93, 105, 177, 0.8)",
        "rgba(218, 165, 27, 0.8)",
        "rgba(47, 138, 196, 0.8)",
        "rgba(153, 201, 69, 0.8)",
    ],
    median_colors=[
        "rgba(252, 141, 98, 1)",
        "rgba(93, 105, 177, 1)",
        "rgba(218, 165, 27, 1)",
        "rgba(47, 138, 196, 1)",
        "rgba(153, 201, 69, 1)",
    ],
    baseline_color="gray",
    fontsize=18,
    column_widths=[0.8, 0.2],
    output_path=None,
    saving=False,
    show_min_max=True,
    region_dict=None,  # NEW
    region_name=None,  # NEW
    region_aggregation=False,  # NEW
    output_filename=None,
):

    # Set the time horizon
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    list_of_years = time_horizon.model_time_horizon

    data_loader = DataLoader()

    # ---------------------------
    # Baseline (regional optional)
    # ---------------------------
    if baseline_path:
        baseline = np.load(baseline_path)

        if region_aggregation:
            assert (
                region_dict is not None
            ), "region_dict required if region_aggregation=True"
            region_list, baseline = justice_region_aggregator(
                data_loader=data_loader, region_config=region_dict, data=baseline
            )
            # baseline shape: (regions, years, ensemble) or (regions, years)
            if baseline.ndim == 3:
                baseline = baseline.mean(axis=2)

            # select one region
            if region_name is not None:
                r_idx = region_list.index(region_name)
                baseline = baseline[r_idx]

        # --- make sure baseline is 2D (years x ensemble) ---
        baseline = np.asarray(baseline)
        if baseline.ndim == 1:
            baseline = baseline[:, None]  # (years, 1)
        elif baseline.shape[0] != len(list_of_years) and baseline.shape[1] == len(
            list_of_years
        ):
            baseline = baseline.T

        # same as before
        baseline = pd.DataFrame(baseline.T, columns=list_of_years)
        baseline = baseline.loc[:, visualization_start_year:visualization_end_year]
        baseline = baseline.T
        baseline = baseline.mean(axis=1)

    # ---------------------------
    # Load the data and create dataframes
    # ---------------------------
    data_frames = []
    for path in data_paths:
        filetype = os.path.splitext(path)[1]
        if filetype == ".npy":
            data = np.load(path)
        elif filetype == ".pkl":
            with open(path, "rb") as f:
                data = pickle.load(f)
        elif filetype == ".csv":
            data = pd.read_csv(path)

        if region_aggregation:
            assert (
                region_dict is not None
            ), "region_dict required if region_aggregation=True"
            region_list, data = justice_region_aggregator(
                data_loader=data_loader, region_config=region_dict, data=data
            )

            # data shape: (regions, years, ensemble)
            if region_name is not None:
                r_idx = region_list.index(region_name)
                data = data[r_idx]

        # original behaviour
        if len(data.shape) == 3:
            data = np.sum(data, axis=0)

        data = data.T
        df = pd.DataFrame(data, columns=list_of_years).loc[
            :, visualization_start_year:visualization_end_year
        ]
        data_frames.append(df.T)

    # ---- rest of your code unchanged ----
    fig = make_subplots(
        rows=1, cols=2, column_widths=column_widths, subplot_titles=[plot_title, " "]
    )

    for idx, emissions in enumerate(data_frames):
        color = colors[idx]
        median_color = median_colors[idx]

        max_percentile = np.percentile(emissions, 100, axis=1)
        min_percentile = np.percentile(emissions, 0, axis=1)
        p75 = np.percentile(emissions, 75, axis=1)
        p25 = np.percentile(emissions, 25, axis=1)

        if show_min_max:
            fig.add_trace(
                go.Scatter(
                    x=emissions.index,
                    y=max_percentile,
                    mode="lines",
                    line=dict(color=color, width=0.5),
                    fill=None,
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

            fig.add_trace(
                go.Scatter(
                    x=emissions.index,
                    y=min_percentile,
                    mode="lines",
                    line=dict(color=color, width=0.5),
                    fill="tonexty",
                    opacity=opacity * 0.01,
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=p75,
                mode="lines",
                line=dict(color=color, width=0.5),
                fill=None,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=p25,
                mode="lines",
                line=dict(color=color, width=0.5),
                fill="tonexty",
                opacity=opacity,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=emissions.median(axis=1),
                mode="lines",
                line=dict(color=median_color, width=2),
                name=f"Median {idx+1}",
            ),
            row=1,
            col=1,
        )

        last_year_data = emissions.iloc[-1]
        filename = data_paths[idx].split("/")[-1].split(".")[0]
        filename = filename.split("_")[0]
        fig.add_trace(
            go.Box(
                y=last_year_data,
                name=filename,
                marker=dict(color=median_color),
                width=0.1,
            ),
            row=1,
            col=2,
        )

    if baseline_path:
        fig.add_trace(
            go.Scatter(
                x=emissions.index,
                y=baseline,
                mode="lines",
                line=dict(color=baseline_color, width=2, dash="dash"),
                name="Baseline",
            ),
            row=1,
            col=1,
        )

    fig.update_traces(
        marker=dict(line=dict(width=0.3, color=baseline_color)), row=1, col=2
    )

    fig.update_layout(
        title=plot_title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template=template,
        height=height,
        width=width,
    )

    fig.update_yaxes(
        title_text=yaxis_title, range=yaxis_range, showgrid=False, row=1, col=1
    )
    fig.update_yaxes(
        range=yaxis_range, showticklabels=False, showgrid=False, row=1, col=2
    )
    fig.update_xaxes(title_text=xaxis_title, showgrid=False, row=1, col=1)
    fig.update_layout(font=dict(size=fontsize))
    fig.update_layout(xaxis=dict(domain=[0, 0.8]), xaxis2=dict(domain=[0.95, 1]))

    fig.update_xaxes(
        showline=True, linewidth=1, linecolor="black", ticks="outside", row=1, col=1
    )
    fig.update_yaxes(
        showline=True, linewidth=1, linecolor="black", ticks="outside", row=1, col=1
    )

    if saving:
        if output_filename is None:
            filename = "_".join(
                [os.path.splitext(os.path.basename(path))[0] for path in data_paths]
            )
            fig.write_image(f"{output_path}/{filename}.svg")
        else:
            filename = "_".join(
                [os.path.splitext(os.path.basename(path))[0] for path in data_paths]
            )
            fig.write_image(f"{output_path}/{filename}_{output_filename}.svg")

    return fig


if __name__ == "__main__":

    fig, data = plot_choropleth(
        variable_name="constrained_emission_control_rate",
        path_to_data="data/reevaluation/only_welfare_temp/",  # "data/reevaluation/balanced/",  # "data/reevaluation",
        path_to_output="./data/plots/regional/only_welfare_temp",
        projection="natural earth",
        # scope='usa',
        year_to_visualize=2100,
        input_data=[
            "UTILITARIAN_reference_set_idx16.pkl",
            "PRIORITARIAN_reference_set_idx196.pkl",
            "SUFFICIENTARIAN_reference_set_idx57.pkl",
            "EGALITARIAN_reference_set_idx404.pkl",
        ],
        output_titles=[
            "Utilitarian",
            "Prioritarian",
            "Sufficientarian",
            "Egalitarian",
        ],
        title="Mitigation Burden Distribution in ",
        data_label="Emission Control Rate",
        colourmap="OrRd",
        legend_label="\n",
        # scenario_list= ['SSP245'],
        scenario_list=[
            "SSP119",
            "SSP126",
            "SSP245",
            "SSP370",
            "SSP434",
            "SSP460",
            "SSP534",
            "SSP585",
        ],  # ['SSP119', 'SSP126', 'SSP245', 'SSP370', 'SSP434', 'SSP460', 'SSP534', 'SSP585'],
        data_normalization=True,
        saving=True,
        show_colorbar=True,
        show_title=False,
    )


def visualize_tradeoffs_colored(
    input_data=[],
    figsize=(15, 10),
    set_style="whitegrid",
    font_scale=1.8,
    colourmap="bright",
    linewidth=0.4,
    alpha=0.1,
    path_to_data="data/reevaluation/",
    path_to_output="./data/plots/only_welfare_temp",
    scaling=True,
    feature_range=(0, 1),
    column_labels=None,
    legend_labels=None,
    show_legend=False,
    axis_rotation=30,
    fontsize=12,
    list_of_objectives=[
        "welfare_utilitarian",
        "years_above_temperature_threshold",
        "damage_cost_per_capita_utilitarian",
        "abatement_cost_per_capita_utilitarian",
    ],
    direction_of_optimization=[
        "min",
        "min",
        "max",
        "max",
    ],
    pretty_labels=[
        "Welfare",
        "Years Above Temp Threshold",
        "Welfare Loss Damage",
        "Welfare Loss Abatement",
    ],
    default_colors=["red", "blue"],
    top_percentage=0.1,
    objective_of_interest="fraction_above_threshold",
    show_best_solutions=False,
    highlight_indices=None,
    highlight_factor=3,
    saving=False,
    custom_colors=["#d62728", "#ff7f0e", "#a8d2e8", "#05417d"],
):

    sns.set_theme(font_scale=font_scale)
    sns.set_style(set_style)
    sns.set_theme(rc={"figure.figsize": figsize})

    # Assertions
    assert input_data, "Input data not provided"
    assert path_to_data, "Path to reference set is not provided"
    assert len(list_of_objectives) == len(direction_of_optimization)

    concatenated_df = pd.DataFrame()

    for file in input_data:
        data = pd.read_csv(path_to_data + "/" + file)
        data = data[list_of_objectives]
        data = np.abs(data)
        data["type"] = file
        concatenated_df = pd.concat([concatenated_df, data], axis=0)

    concatenated_df.reset_index(drop=True, inplace=True)

    if scaling:
        scaler = MinMaxScaler(feature_range=feature_range)
        concatenated_df[list_of_objectives] = scaler.fit_transform(
            concatenated_df[list_of_objectives]
        )

        for i, direction in enumerate(direction_of_optimization):
            if direction == "min":
                concatenated_df[list_of_objectives[i]] = (
                    1 - concatenated_df[list_of_objectives[i]]
                )

    # --- Custom colormap (red → orange → light blue → blue) ---
    cmap = LinearSegmentedColormap.from_list("temp_scale", custom_colors)
    norm = mcolors.Normalize(
        vmin=concatenated_df[objective_of_interest].min(),
        vmax=concatenated_df[objective_of_interest].max(),
    )

    limits = parcoords.get_limits(concatenated_df[list_of_objectives])
    limits.columns = pretty_labels
    axes = parcoords.ParallelAxes(limits, rot=axis_rotation, fontsize=fontsize)

    # Adjust highlight indices if needed
    top_indices = {}
    if show_best_solutions and highlight_indices:
        top_indices = highlight_indices.copy()
        size_offset = 0
        for file in input_data:
            if file in top_indices:
                top_indices[file] = [i + size_offset for i in top_indices[file]]
            size_offset += concatenated_df[concatenated_df["type"] == file].shape[0]

    for idx, row in concatenated_df.iterrows():
        file_color = cmap(norm(row[objective_of_interest]))
        lw = linewidth
        alpha_here = alpha

        if show_best_solutions and highlight_indices:
            for _type, indices in top_indices.items():
                if idx in indices:
                    lw = linewidth * highlight_factor
                    alpha_here = 1.0
                    break

        _sliced_data = pd.DataFrame(row[list_of_objectives].values).T
        _sliced_data.columns = pretty_labels

        axes.plot(
            _sliced_data,
            color=file_color,
            linewidth=lw,
            alpha=alpha_here,
        )

    if saving:
        output_file_name = (
            "tradeoffs_"
            + "_".join([file.split("_")[0] for file in input_data])
            + "_"
            + ".svg"
        )
        if not os.path.exists(path_to_output):
            os.makedirs(path_to_output)
        plt.savefig(path_to_output + "/" + output_file_name, dpi=300)

    plt.show()
    return concatenated_df


def _interp_hex_colors(colors, t):
    """
    Interpolate along a list of HEX colors at position t in [0, 1].
    Returns a Plotly-compatible 'rgb(r,g,b)' string.
    """
    t = float(np.clip(t, 0.0, 1.0))
    n = len(colors)
    if n == 1:
        r, g, b = pc.hex_to_rgb(colors[0])
        return f"rgb({r},{g},{b})"

    pos = t * (n - 1)
    i = int(np.floor(pos))
    j = min(i + 1, n - 1)
    w = pos - i

    c0 = np.array(pc.hex_to_rgb(colors[i]), dtype=float)
    c1 = np.array(pc.hex_to_rgb(colors[j]), dtype=float)
    c = (1.0 - w) * c0 + w * c1
    r, g, b = np.round(c).astype(int)
    return f"rgb({r},{g},{b})"


def plot_alluvial_plotly(
    df,
    objectives,
    direction_of_optimization,
    temperature_col="fraction_above_threshold",
    bins=5,  # int or dict like {"welfare_3": 3, "welfare_4": 3}
    custom_colors=("#d62728", "#ff7f0e", "#9ecae1", "#08519c"),
    title="Alluvial Trade‑offs (binned)",
    bin_order="desc",  # "desc": 0.8-1.0 at top (encouraged), "asc": 0.0-0.2 at top
    drop_unused_bins=True,  # removes empty middle bins per objective (recommended)
):
    """
    Plot an alluvial/Sankey of binned objectives (Plotly).

    - Scales objectives to [0,1] and inverts those with direction "min" so 1=best.
    - Bins each objective into uniform bins. `bins` can be:
        * int: same number of bins for all objectives
        * dict: per-objective bins, e.g. {"welfare_3": 3, "welfare_4": 3}
    - Colors links by mean scaled temp score of policies in that flow.
    """

    df = df.copy()

    # Ensure objectives and temperature are numeric BEFORE scaling
    cols_to_numeric = list(dict.fromkeys(objectives + [temperature_col]))
    for c in cols_to_numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=cols_to_numeric)
    if df.empty:
        raise ValueError(
            "After coercing to numeric and dropping NaNs, the dataframe is empty."
        )

    # ---- scale objectives to 0..1 ----
    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[objectives] = scaler.fit_transform(df_scaled[objectives])

    # invert "min" objectives so that 1=best, 0=worst
    for obj, direction in zip(objectives, direction_of_optimization):
        if direction == "min":
            df_scaled[obj] = 1.0 - df_scaled[obj]

    # numeric temperature score for coloring
    if temperature_col in objectives:
        temp_score = df_scaled[temperature_col].astype(float).values
    else:
        tmp = df_scaled[[temperature_col]].copy()
        tmp[temperature_col] = MinMaxScaler().fit_transform(tmp[[temperature_col]])
        temp_score = tmp[temperature_col].astype(float).values
    df_scaled["_temp_score"] = temp_score

    if bin_order not in ("asc", "desc"):
        raise ValueError("bin_order must be 'asc' or 'desc'")

    # Helper to get bin count per objective
    def _bins_for(obj):
        if isinstance(bins, dict):
            return int(bins.get(obj, 5))
        return int(bins)

    # ---- bin each objective into categories (possibly with different bin counts) ----
    for obj in objectives:
        k = _bins_for(obj)
        edges = np.linspace(0.0, 1.0, k + 1)
        labels = [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(k)]

        df_scaled[obj] = pd.cut(
            df_scaled[obj],
            bins=edges,
            labels=labels,
            include_lowest=True,
        )

        ordered_labels = labels if bin_order == "asc" else list(reversed(labels))
        df_scaled[obj] = df_scaled[obj].cat.reorder_categories(
            ordered_labels, ordered=True
        )

        if drop_unused_bins:
            df_scaled[obj] = df_scaled[obj].cat.remove_unused_categories()

    df_scaled = df_scaled.dropna(subset=objectives + ["_temp_score"])
    if df_scaled.empty:
        raise ValueError("After binning, the dataframe is empty (check scaling/bins).")

    # ---- build nodes (use categories ACTUALLY PRESENT, in their ordered order) ----
    node_labels = []
    node_index = {}
    for obj in objectives:
        for lab in list(df_scaled[obj].cat.categories):
            node_index[(obj, lab)] = len(node_labels)
            node_labels.append(f"{obj}\n{lab}")

    # ---- build links (aggregate counts + mean temp_score) ----
    source, target, value, link_colors = [], [], [], []

    for i in range(len(objectives) - 1):
        left = objectives[i]
        right = objectives[i + 1]

        grouped = (
            df_scaled.groupby([left, right], observed=True)["_temp_score"]
            .agg(count="size", mean="mean")
            .reset_index()
        )

        for _, row in grouped.iterrows():
            s = node_index[(left, row[left])]
            t = node_index[(right, row[right])]
            source.append(s)
            target.append(t)
            value.append(int(row["count"]))

            mean_val = float(np.clip(row["mean"], 0.0, 1.0))
            link_colors.append(_interp_hex_colors(list(custom_colors), mean_val))

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="perpendicular",  # keep auto layout (less jumbled) #snap
                node=dict(
                    pad=15,
                    thickness=15,
                    label=None,  # node_labels,
                    color="lightgray",
                ),
                link=dict(
                    source=source,
                    target=target,
                    value=value,
                    color=link_colors,
                ),
            )
        ]
    )

    fig.update_layout(title=title, font_size=10)
    return fig


def scale_and_orient_objectives(
    df: pd.DataFrame,
    objectives,
    direction_of_optimization,
    feature_range=(0, 1),
    take_abs=True,
):
    assert len(objectives) == len(direction_of_optimization)

    out = df.copy()

    missing = [c for c in objectives if c not in out.columns]
    if missing:
        raise KeyError(f"Missing objective columns in df: {missing}")

    for c in objectives:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=objectives)
    if out.empty:
        raise ValueError(
            "No rows left after converting objectives to numeric and dropping NaNs."
        )

    if take_abs:
        out[objectives] = out[objectives].abs()

    scaler = MinMaxScaler(feature_range=feature_range)
    out[objectives] = scaler.fit_transform(out[objectives])

    for obj, direction in zip(objectives, direction_of_optimization):
        if direction == "min":
            out[obj] = 1.0 - out[obj]

    return out


def curved_parallel_coordinates_clustered(
    df: pd.DataFrame,
    objectives,
    direction_of_optimization,
    color_by,
    columns_to_plot=None,  # if None -> plot objectives; you can hide temperature axis here
    labels=None,
    bins=3,  # int OR dict, e.g. {"welfare_3": 2, "welfare_4": 2, "default": 3}
    jitter=0.0,  # small jitter around bin centers (e.g. 0.01–0.03) or 0.0
    feature_range=(0, 1),
    take_abs=False,
    figsize=(12, 8),
    alpha=0.25,
    linewidth=1.0,
    curvature=0.35,
    highlight_indices=None,  # ORIGINAL row indices from your CSV (e.g. [9,52,86])
    highlight_factor=3.5,
    highlight_alpha=1.0,
    custom_colors=("#d62728", "#ff7f0e", "#9ecae1", "#08519c"),
    x_rotation=25,
    title=None,
    random_state=0,
):
    """
    Same as before, but `bins` can now be:
      - int: same bins for all plotted axes
      - dict: per-axis bins with optional default, e.g.
          bins={"welfare_0": 4, "welfare_3": 2, "welfare_4": 2, "default": 3}

    Each axis is binned on [0,1] into uniform-width bins, values snapped to bin centers.
    """

    if columns_to_plot is None:
        columns_to_plot = list(objectives)

    if labels is None:
        labels = list(columns_to_plot)

    if len(labels) != len(columns_to_plot):
        raise ValueError("labels must have the same length as columns_to_plot")

    if len(objectives) != len(direction_of_optimization):
        raise ValueError(
            "objectives and direction_of_optimization must have the same length"
        )

    def _bins_for(colname: str) -> int:
        if isinstance(bins, dict):
            b = bins.get(colname, bins.get("default", 3))
            return int(b)
        return int(bins)

    df0 = df.copy()
    df0["_orig_index"] = df0.index  # preserve original row index for highlighting

    # Ensure numeric for required cols
    required_cols = list(dict.fromkeys(list(objectives) + [color_by]))
    for c in required_cols:
        if c not in df0.columns:
            raise KeyError(f"Missing column in df: {c}")
        df0[c] = pd.to_numeric(df0[c], errors="coerce")

    # Drop rows with NaNs in required cols
    df0 = df0.dropna(subset=required_cols)
    if df0.empty:
        raise ValueError("No rows left after numeric coercion and dropping NaNs.")

    # Optional abs
    if take_abs:
        df0[objectives] = df0[objectives].abs()

    # Scale objectives to feature_range
    scaler = MinMaxScaler(feature_range=feature_range)
    df_scaled = df0.copy()
    df_scaled[objectives] = scaler.fit_transform(df_scaled[objectives])

    # Invert "min" objectives so 1=best
    for obj, direction in zip(objectives, direction_of_optimization):
        if direction == "min":
            df_scaled[obj] = 1.0 - df_scaled[obj]

    # Ensure color_by is in [0,1] if it's not among objectives
    if color_by not in objectives:
        tmp_scaler = MinMaxScaler(feature_range=feature_range)
        df_scaled[color_by] = tmp_scaler.fit_transform(df_scaled[[color_by]])

    # -----------------------
    # Cluster/bin axes to plot (PER AXIS)
    # -----------------------
    rng = np.random.default_rng(random_state)
    df_clustered = df_scaled.copy()
    clustered_cols = []

    for col in columns_to_plot:
        if col not in df_clustered.columns:
            raise KeyError(f"columns_to_plot contains '{col}' which is not in df")

        b = _bins_for(col)
        if b < 2:
            raise ValueError(f"bins for '{col}' must be >= 2 (got {b}).")

        edges = np.linspace(0.0, 1.0, b + 1)
        centers = (edges[:-1] + edges[1:]) / 2.0

        vals = df_clustered[col].to_numpy(dtype=float)
        vals = np.clip(vals, 0.0, 1.0)

        idx = np.digitize(vals, edges, right=False) - 1
        idx = np.clip(idx, 0, len(centers) - 1)
        snapped = centers[idx]

        if jitter and jitter > 0:
            snapped = snapped + rng.uniform(-jitter, jitter, size=snapped.shape)
            snapped = np.clip(snapped, 0.0, 1.0)

        new_col = f"{col}__clustered_{b}bins"
        df_clustered[new_col] = snapped
        clustered_cols.append(new_col)

    # -----------------------
    # Plot curved coordinates
    # -----------------------
    data = df_clustered[clustered_cols].to_numpy(dtype=float)
    x = np.arange(len(clustered_cols), dtype=float)

    cmap = LinearSegmentedColormap.from_list("temp_scale", list(custom_colors))
    norm = mcolors.Normalize(
        vmin=float(df_clustered[color_by].min()),
        vmax=float(df_clustered[color_by].max()),
    )

    fig, ax = plt.subplots(figsize=figsize)

    # vertical axes
    for xi in x:
        ax.vlines(xi, 0, 1, color="black", linewidth=0.8, alpha=0.35)

    highlight_set = set(highlight_indices or [])

    for row_i in range(len(df_clustered)):
        y = data[row_i, :]

        verts = [(x[0], y[0])]
        codes = [mpath.Path.MOVETO]

        for k in range(len(clustered_cols) - 1):
            x0, y0 = x[k], y[k]
            x1, y1 = x[k + 1], y[k + 1]
            dx = x1 - x0

            c1 = (x0 + curvature * dx, y0)
            c2 = (x1 - curvature * dx, y1)

            verts.extend([c1, c2, (x1, y1)])
            codes.extend([mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4])

        path = mpath.Path(verts, codes)

        base_color = cmap(norm(float(df_clustered.iloc[row_i][color_by])))

        orig_idx = int(df_clustered.iloc[row_i]["_orig_index"])
        is_hi = orig_idx in highlight_set

        lw = linewidth * (highlight_factor if is_hi else 1.0)
        a = highlight_alpha if is_hi else alpha

        patch = PathPatch(
            path,
            facecolor="none",
            edgecolor=base_color,
            lw=lw,
            alpha=a,
            capstyle="round",
            joinstyle="round",
        )
        ax.add_patch(patch)

    ax.set_xlim(x[0] - 0.3, x[-1] + 0.3)
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=x_rotation, ha="right")
    ax.set_ylabel("Clustered (binned) value in [0,1]  (after inversion for 'min')")

    if title:
        ax.set_title(title)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()

    return df_scaled, df_clustered, fig, ax


def plot_colorbar_standalone(
    df: pd.DataFrame,
    color_by: str,
    custom_colors=("#d62728", "#ff7f0e", "#9ecae1", "#08519c"),
    figsize=(1.5, 5),
    label=None,
    orientation="vertical",
    title=None,
):
    """
    Plots a standalone colorbar matching the one used in
    curved_parallel_coordinates_clustered().

    Parameters
    ----------
    df        : The SAME df you pass to curved_parallel_coordinates_clustered
                (before any internal scaling — i.e. your original df).
    color_by  : Same value as used in the main plot.
    custom_colors : Same tuple as used in the main plot.
    figsize   : Figure size for the colorbar figure.
    label     : Colorbar label. Defaults to the column name.
    orientation : "vertical" or "horizontal".
    title     : Optional figure title.
    """
    # --- Replicate exactly what the main function does ---
    series = pd.to_numeric(df[color_by], errors="coerce").dropna()

    cmap = LinearSegmentedColormap.from_list("temp_scale", list(custom_colors))
    norm = mcolors.Normalize(vmin=float(series.min()), vmax=float(series.max()))

    # --- Standalone figure with a single colorbar ---
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_visible(False)  # hide the axes entirely

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # required by matplotlib

    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation=orientation,
        fraction=1.0,  # fill the whole figure
        pad=0.0,
    )
    cbar.set_label(label if label is not None else color_by, fontsize=12)

    if title:
        fig.suptitle(title, fontsize=13)

    plt.tight_layout()
    plt.show()

    return fig, cbar


def plot_region_choropleth(
    *,
    region_map: str | Path | Mapping[str, Sequence[str]],
    projection: str = "natural earth",
    colourmap: Sequence[str] | None = None,
    path_to_output: str | Path,
    plot_saving_format: str = "svg",
    saving: bool = False,
    fig_title: str | None = None,
    show_legend: bool = True,
    width: int = 1000,
    height: int = 600,
    pretty_region_names: Mapping[str, str] | None = None,
) -> go.Figure:
    """
    Draw a choropleth that colours every region (group of countries) with a single discrete colour.

    `region_map` is either a path to a JSON file or a mapping, both from region names to
    lists of ISO3 country codes. To colour countries by the macro-region the model assigns
    them to, pass the output of
    `justice.util.regional_configuration.build_macro_region_country_map`.
    """
    if isinstance(region_map, Mapping):
        region_definition = {name: list(codes) for name, codes in region_map.items()}
    else:
        path = Path(region_map)
        if not path.is_file():
            raise FileNotFoundError(f"region_map not found: {path}")

        with path.open("r", encoding="utf-8") as fh:
            region_definition = json.load(fh)

    if not isinstance(region_definition, dict):
        raise ValueError(
            "region_map JSON must be an object mapping region names to lists of ISO3 codes."
        )

    records = []
    for region_name, members in region_definition.items():
        if not isinstance(members, Sequence):
            raise ValueError(
                "Each region entry must map to a sequence of ISO3 country identifiers."
            )
        for iso_code in members:
            records.append({"region": region_name, "iso_alpha": iso_code})

    if not records:
        raise ValueError("No regions found in the provided JSON map.")

    df = pd.DataFrame.from_records(records)
    df["region"] = df["region"].astype(str)
    df = df[df["iso_alpha"].str.upper() != "ATA"]  # Exclude Antarctica

    pretty_region_names = pretty_region_names or {}
    df["pretty_region"] = df["region"].map(pretty_region_names).fillna(df["region"])

    unique_pretty_labels = df["pretty_region"].unique()
    palette = list(colourmap) if colourmap else px.colors.qualitative.Plotly
    if not palette:
        palette = px.colors.qualitative.Plotly

    color_discrete_map = {
        label: palette[i % len(palette)] for i, label in enumerate(unique_pretty_labels)
    }

    fig = px.choropleth(
        df,
        locations="iso_alpha",
        color="pretty_region",
        color_discrete_map=color_discrete_map,
        projection=projection,
        scope="world",
        height=height,
        width=width,
        title=fig_title or "Region choropleth",
        hover_name="pretty_region",  # bold title in hover
        hover_data={
            "iso_alpha": True,  # show ISO code
            "pretty_region": False,
        },  # already shown via hover_name
        labels={"iso_alpha": "Country code", "pretty_region": "Region"},
    )

    fig.update_layout(
        margin=dict(l=0, r=0, t=40, b=0),
        template="plotly_white",
        showlegend=show_legend,
    )
    fig.update_traces(
        marker_line_width=0,
        marker_line_color="white",
    )

    if saving:
        output_dir = Path(path_to_output)
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = output_dir / f"region_choropleth.{plot_saving_format}"
        fig.write_image(str(filename))

    return fig


def plot_abatement_damage_costs(
    profile_indices: List[int],
    data_dir: str = "data/temporary/MOMA_DATA/200k/nash_profile_reruns",
    output_path: str = "data/temporary/MOMA_DATA/200k/plots",
    config_path: str = "analysis/momadps_config.json",
    mapping_base_path: str = "data/input",
    pretty_names: Optional[dict] = None,
    color_abatement: str = "#2f8ac4",
    color_damage: str = "#dc503c",
    band_alpha: float = 0.20,
    median_linewidth: float = 2.0,
    uncertainty_lower_percentile: float = 0.0,
    uncertainty_upper_percentile: float = 100.0,
    height_in: float = 6.0,
    width_in: float = 10.0,
    visualization_start_year: int = 2015,
    visualization_end_year: int = 2300,
    fontsize: int = 14,
    xaxis_label: str = "Year",
    yaxis_label: str = "Share of Gross Output (%)",
    yaxis_lower_limit: float = 0.0,
    yaxis_upper_limit: float = 30.0,
    show_legend: bool = True,
    saving: bool = True,
) -> None:
    """
    Plots damage cost and abatement cost as % of gross economic output,
    each shown as a transparent min/max envelope with a solid median line.

    Design (simple):
        - damage  / gross * 100  → red band + red median line
        - abatement / gross * 100 → blue band + blue median line

    Fractions are computed per ensemble member BEFORE taking percentiles,
    so each member's fractions are individually well-defined relative to gross.

    Parameters
    ----------
    profile_indices             : Row indices in pareto_nash_profiles.csv to plot.
    data_dir                    : Directory where .npy files are saved.
    output_path                 : Directory to save output SVG files.
    config_path                 : Path to momadps_config.json.
    mapping_base_path           : Folder with R5_regions.json and rice50_regions_dict.json.
    pretty_names                : Dict mapping R5 region keys to display names.
    color_abatement             : Hex color for abatement cost.
    color_damage                : Hex color for economic damage.
    band_alpha                  : Transparency of min/max bands (0–1).
    median_linewidth            : Width of solid median lines.
    uncertainty_lower_percentile: Lower percentile for band (0.0 = min).
    uncertainty_upper_percentile: Upper percentile for band (100.0 = max).
    height_in                   : Figure height in inches.
    width_in                    : Figure width in inches.
    visualization_start_year    : First year shown on x-axis.
    visualization_end_year      : Last year shown on x-axis.
    fontsize                    : Font size for all text.
    xaxis_label                 : X-axis label.
    yaxis_label                 : Y-axis label.
    yaxis_lower_limit           : Y-axis lower bound.
    yaxis_upper_limit           : Y-axis upper bound.
    show_legend                 : Whether to show the legend.
    saving                      : If True, saves as SVG.
    """

    if pretty_names is None:
        pretty_names = {
            "R5ASIA": "Asia",
            "R5LAM": "Latin America",
            "R5MAF": "Middle East & Africa",
            "R5OECD": "OECD & EU",
            "R5REF": "Reforming Economies",
        }

    data_dir = Path(data_dir)
    output_path = Path(output_path)

    sns.set_theme(style="white", font_scale=fontsize / 12)

    # ── LOAD CONFIG & TIME HORIZON ────────────────────────────────────────────
    with open(config_path) as f:
        config = json.load(f)

    time_horizon = TimeHorizon(
        start_year=config["start_year"],
        end_year=config["end_year"],
        data_timestep=config["data_timestep"],
        timestep=config["timestep"],
    )
    years = np.array(time_horizon.model_time_horizon)
    year_mask = (years >= visualization_start_year) & (years <= visualization_end_year)
    years_vis = years[year_mask]

    # ── LOAD MACRO REGION MAPPING ─────────────────────────────────────────────
    data_loader = DataLoader()
    region_list = data_loader.REGION_LIST

    region_to_macro, macro_region_names = build_macro_region_mapping(
        region_list=region_list,
        r5_json_path=Path(mapping_base_path) / "R5_regions.json",
        rice50_json_path=Path(mapping_base_path) / "rice50_regions_dict.json",
    )
    n_macro = len(macro_region_names)

    # ── HELPERS ───────────────────────────────────────────────────────────────
    def to_macro_ensemble(arr):
        """(n_regions, T, E) → (n_macro, T, E): sum regions within each macro."""
        out = np.zeros((n_macro, arr.shape[1], arr.shape[2]))
        for m in range(n_macro):
            out[m] = arr[region_to_macro == m].sum(axis=0)
        return out

    def get_stats(frac_te):
        """
        frac_te: (T_vis, E)
        Returns median, lo, hi — each (T_vis,).
        Fractions already computed per member before calling this.
        """
        median = np.median(frac_te, axis=1)
        lo = np.percentile(frac_te, uncertainty_lower_percentile, axis=1)
        hi = np.percentile(frac_te, uncertainty_upper_percentile, axis=1)
        return median, lo, hi

    # ── VERIFICATION ──────────────────────────────────────────────────────────
    print("=" * 55)
    print("VERIFICATION: net + damage + abatement ≈ gross")
    print("=" * 55)
    for idx in profile_indices:
        net = np.load(data_dir / f"net_economic_output_nash_profile_{idx}.npy")
        damage = np.load(data_dir / f"economic_damage_nash_profile_{idx}.npy")
        abat = np.load(data_dir / f"abatement_cost_nash_profile_{idx}.npy")
        gross = np.load(data_dir / f"gross_economic_output_nash_profile_{idx}.npy")
        rel_err = np.max(np.abs(net + damage + abat - gross) / (np.abs(gross) + 1e-12))
        status = "✓ PASS" if rel_err < 1e-4 else "✗ FAIL"
        print(f"  Profile {idx:>3}: max_rel_err={rel_err:.2e}  {status}")
    print()

    # ── PLOTTING ──────────────────────────────────────────────────────────────
    if saving:
        output_path.mkdir(parents=True, exist_ok=True)

    for idx in profile_indices:
        gross = np.load(data_dir / f"gross_economic_output_nash_profile_{idx}.npy")
        damage = np.load(data_dir / f"economic_damage_nash_profile_{idx}.npy")
        abat = np.load(data_dir / f"abatement_cost_nash_profile_{idx}.npy")

        # (n_macro, T_vis, E)
        gross_e = to_macro_ensemble(gross)[:, year_mask, :]
        damage_e = to_macro_ensemble(damage)[:, year_mask, :]
        abat_e = to_macro_ensemble(abat)[:, year_mask, :]

        # Fraction per ensemble member independently — shape (n_macro, T_vis, E)
        dmg_frac = (damage_e / (gross_e + 1e-12)) * 100.0
        abt_frac = (abat_e / (gross_e + 1e-12)) * 100.0

        for m, region_key in enumerate(macro_region_names):
            region_label = pretty_names.get(region_key, region_key)

            # Stats per component: median, lo, hi — each (T_vis,)
            dmg_med, dmg_lo, dmg_hi = get_stats(dmg_frac[m])
            abt_med, abt_lo, abt_hi = get_stats(abt_frac[m])

            fig, ax = plt.subplots(figsize=(width_in, height_in))

            # ── Damage: band then median line ─────────────────────────────
            ax.fill_between(
                years_vis,
                dmg_lo,
                dmg_hi,
                color=color_damage,
                alpha=band_alpha,
                linewidth=0,
            )
            ax.plot(years_vis, dmg_med, color=color_damage, linewidth=median_linewidth)

            # ── Abatement: band then median line ──────────────────────────
            ax.fill_between(
                years_vis,
                abt_lo,
                abt_hi,
                color=color_abatement,
                alpha=band_alpha,
                linewidth=0,
            )
            ax.plot(
                years_vis, abt_med, color=color_abatement, linewidth=median_linewidth
            )

            # ── Axes & style ──────────────────────────────────────────────
            ax.set_xlim(visualization_start_year, visualization_end_year)
            ax.set_ylim(yaxis_lower_limit, yaxis_upper_limit)
            ax.set_xlabel(xaxis_label, fontsize=fontsize)
            ax.set_ylabel(yaxis_label, fontsize=fontsize)
            ax.set_title(
                f"Damage & Abatement Cost — {region_label}\n"
                f"Nash Profile {idx}  |  "
                f"Bands: P{uncertainty_lower_percentile:.0f}–P{uncertainty_upper_percentile:.0f}",
                fontsize=fontsize,
            )
            ax.tick_params(axis="both", labelsize=fontsize - 2, direction="out")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(1.0)

            # ── Legend ────────────────────────────────────────────────────
            if show_legend:
                band_dmg = mpatches.Patch(
                    color=color_damage, alpha=band_alpha, label="Damage (min–max band)"
                )
                line_dmg = mlines.Line2D(
                    [],
                    [],
                    color=color_damage,
                    linewidth=median_linewidth,
                    label="Damage (median)",
                )
                band_abt = mpatches.Patch(
                    color=color_abatement,
                    alpha=band_alpha,
                    label="Abatement (min–max band)",
                )
                line_abt = mlines.Line2D(
                    [],
                    [],
                    color=color_abatement,
                    linewidth=median_linewidth,
                    label="Abatement (median)",
                )
                ax.legend(
                    handles=[line_dmg, band_dmg, line_abt, band_abt],
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.15),
                    ncol=2,
                    frameon=False,
                    fontsize=fontsize - 2,
                )

            plt.tight_layout()

            if saving:
                fname = f"cost_share_profile{idx}_{region_key}.svg"
                fig.savefig(output_path / fname, format="svg", bbox_inches="tight")
                print(f"Saved: {fname}")
                plt.close(fig)
            else:
                plt.show()


# ── private helper ────────────────────────────────────────────────────────────
def _agent_columns(columns: Sequence[str], prefix: str, agent: int) -> list[str]:
    """Return column names matching `<prefix> <agent> <index>`, sorted by index."""
    pattern = re.compile(rf"^{re.escape(prefix)}\s+{agent}\s+(\d+)$")
    matched = [(int(m.group(1)), col) for col in columns if (m := pattern.match(col))]
    return [col for _, col in sorted(matched)]


# ── public function ───────────────────────────────────────────────────────────
def visualize_rbf_hyperparameters(
    *,
    filepath: str | Path,
    agent: int,
    row_index: int,
    colorscale: str = "plasma",
    outline_gap: float = 1.5,
    fig_title: str | None = None,
    background_color: str = "white",
    width: int = 900,
    height: int = 320,
    saving: bool = False,
    output_path: str | Path | None = None,
    output_filename: str | None = None,
    plot_saving_format: str = "svg",
    show: bool = True,
) -> go.Figure:
    """
    Visualise the center, radii, and weights RBF hyperparameters for one
    agent–row combination as side-by-side uniform heatmap boxes.

    Parameters
    ----------
    filepath : path to the reference-set CSV
    agent : zero-based agent index
    row_index : row in the CSV corresponding to the policy profile
    colorscale : Plotly colorscale name
    outline_gap : pixel gap between heatmap cells
    fig_title : override the auto-generated figure title
    background_color : paper/plot background colour string
    width / height : figure dimensions in pixels
    saving : write the figure to disk when True
    output_path : directory to save into (required when saving=True)
    output_filename : stem of the output file (auto-generated if None)
    plot_saving_format : file extension, e.g. "svg", "png", "pdf"
    show : call fig.show() before returning
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Reference set not found: {path}")

    df = pd.read_csv(path)

    if not (0 <= row_index < len(df)):
        raise IndexError(
            f"row_index {row_index} out of bounds — data has {len(df)} rows."
        )

    row = df.iloc[row_index]
    hyperparameter_types = ["center", "radii", "weights"]

    columns_per_type = {
        prefix: _agent_columns(df.columns, prefix, agent)
        for prefix in hyperparameter_types
    }

    missing = [p for p, cols in columns_per_type.items() if not cols]
    if missing:
        raise ValueError(f"No columns found for {', '.join(missing)} (agent {agent}).")

    max_cols = max(len(cols) for cols in columns_per_type.values())

    panels: list[tuple[str, np.ndarray]] = []
    for prefix in hyperparameter_types:
        cols = columns_per_type[prefix]
        values = pd.to_numeric(row[cols], errors="coerce").to_numpy(dtype=float)

        if prefix == "center":
            values = np.clip((values + 1) / 2, 0.0, 1.0)

        padded = np.full(max_cols, np.nan, dtype=float)
        padded[: len(values)] = values
        panels.append((prefix.capitalize(), padded.reshape(1, -1)))

    n_panels = len(panels)
    fig = make_subplots(
        rows=1,
        cols=n_panels,
        shared_yaxes=False,
        horizontal_spacing=0.03,
        subplot_titles=[title for title, _ in panels],
        column_widths=[1.0 / n_panels] * n_panels,
    )

    for col_id, (_, matrix) in enumerate(panels, start=1):
        fig.add_trace(
            go.Heatmap(
                z=matrix,
                colorscale=colorscale,
                zmin=0,
                zmax=1,
                hoverinfo="skip",
                xgap=outline_gap,
                ygap=outline_gap,
                zsmooth=False,
                showscale=(col_id == 1),
            ),
            row=1,
            col=col_id,
        )
        fig.update_xaxes(
            showticklabels=False,
            range=[-0.5, max_cols - 0.5],
            row=1,
            col=col_id,
        )
        fig.update_yaxes(showticklabels=False, row=1, col=col_id)

    fig.update_layout(
        title=fig_title or f"Agent {agent} RBF hyperparameters (row {row_index})",
        height=height,
        width=width,
        margin=dict(t=90, b=20, l=30, r=30),
        template="plotly_white",
        paper_bgcolor=background_color,
        plot_bgcolor=background_color,
    )

    if saving:
        if output_path is None:
            raise ValueError("output_path must be provided when saving=True.")
        out_dir = Path(output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = output_filename or f"rbf_agent{agent}_row{row_index}"
        fig.write_image(str(out_dir / f"{stem}.{plot_saving_format}"))

    if show:
        fig.show()

    return fig


# MOMA publication figures
_MOMA_FIGURE_RC = {
    "font.family": "DejaVu Serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": "#25272b",
    "axes.labelcolor": "#25272b",
    "xtick.color": "#25272b",
    "ytick.color": "#25272b",
}
_MOMA_PREVIEW_DPI = 300
_MOMA_TRADEOFF_STYLE = {
    "size": (4.87, 3.11),
    "tradeoff_axes": (0.136, 0.278, 0.848, 0.662),
    "colorbar_axes": (0.28, 0.085, 0.52, 0.027),
    "risk_colors": ("#125694", "#4691c3", "#9ac8de", "#f8b45b", "#e4642c", "#b62430"),
    "colorbar_ticks": (30, 50, 70, 88),
    "guide": "#a7adb3",
    "background_alpha": 0.17,
    "warm_boost": 2.2,
    "background_width": 0.45,
    "highlight_width": 1.90,
    "highlight_edge": 3.3,
    "edge_color": "#1a1a1a",
    "bundle_strength": 0.38,
    "bundle_levels": 5,
}
_MOMA_RISK_LABEL = "Fraction of ensemble members above 2 °C in 2100 (%)"


def _moma_welfare_curve(values, bundle_strength, bundle_levels):
    """Construct cubic paths with fixed vertices at every regional axis."""
    vertices = [(0, values[0])]
    codes = [mpath.Path.MOVETO]
    for i, (left, right) in enumerate(zip(values, values[1:])):
        middle = (left + right) / 2
        bundle = np.round(middle * bundle_levels) / bundle_levels
        shift = bundle_strength * (bundle - middle)
        vertices.extend([(i + 0.46, left + shift), (i + 0.54, right + shift), (i + 1, right)])
        codes.extend([mpath.Path.CURVE4] * 3)
    return mpath.Path(vertices, codes)


def _moma_line_edge():
    """Dark edge that sets a selected curve apart from the thin ones of a similar color."""
    style = _MOMA_TRADEOFF_STYLE
    return [withStroke(linewidth=style["highlight_edge"], foreground=style["edge_color"])]


def _draw_moma_tradeoffs(ax, tradeoffs, highlight_styles, welfare_columns, regions, colors,
                         *, background_alpha=None, top_profile=None):
    """Draw one curve per profile and mark the selected outcomes."""
    style = _MOMA_TRADEOFF_STYLE
    if background_alpha is None:
        background_alpha = style["background_alpha"]
    x = np.arange(len(regions))
    ax.vlines(x, 0, 1, color=style["guide"], lw=0.65)
    # warmest last, so the fewer warm curves are not hidden under the blue ones
    for profile, row in tradeoffs.sort_values("exceedance").iterrows():
        highlighted = profile in highlight_styles
        width = style["highlight_width"] if highlighted else style["background_width"]
        curve = _moma_welfare_curve(
            row[welfare_columns].to_numpy(dtype=float),
            0 if highlighted else style["bundle_strength"],
            style["bundle_levels"],
        )
        color = colors.to_rgba(row["exceedance"])
        alpha = background_alpha
        if colors.norm(row["exceedance"]) > 0.5:
            alpha = min(1, alpha * style["warm_boost"])
        patch = PathPatch(
            curve, facecolor="none", edgecolor=color, linewidth=width, capstyle="round",
            linestyle=highlight_styles.get(profile, "-"),
            alpha=1 if highlighted else alpha,
            zorder=(5 if profile == top_profile else 4) if highlighted else 1,
        )
        if highlighted:
            patch.set_path_effects(_moma_line_edge())
        ax.add_patch(patch)

    ax.set(xlim=(-0.22, len(regions) - 0.65), ylim=(-0.012, 1.025),
           ylabel="Normalized regional welfare")
    ax.set_xticks(x, [fill(label, width=12) for label in regions])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(axis="x", length=0, pad=5)
    ax.tick_params(axis="y", length=2.5, width=0.65)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_bounds(0, 1)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["left"].set_color(style["guide"])


def plot_moma_regional_tradeoffs(
    tradeoffs, highlighted_profiles, welfare_columns, regions, *, dashed_profile=None, risk_limits=None,
):
    """Plot normalized regional welfare and warming risk for the MOMA baseline.

    Tradeoffs is indexed by policy profile and has an exceedance column in percent.
    Highlighted profiles map policy codes to legend labels.
    """
    highlight_styles = {
        profile: (0, (7, 2.5)) if profile == dashed_profile else "-"
        for profile in highlighted_profiles
    }
    style = _MOMA_TRADEOFF_STYLE
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig = plt.figure(figsize=style["size"])
        left, bottom, width, height = style["tradeoff_axes"]
        if highlighted_profiles:
            height -= 0.075
        upper = fig.add_axes((left, bottom, width, height))
        color_ax = fig.add_axes(style["colorbar_axes"])

        cmap = LinearSegmentedColormap.from_list("exceedance", style["risk_colors"])
        risk = tradeoffs["exceedance"]
        lower_risk, upper_risk = risk_limits if risk_limits is not None else (risk.min(), risk.max())
        colors = cm.ScalarMappable(norm=mcolors.Normalize(lower_risk, upper_risk), cmap=cmap)
        _draw_moma_tradeoffs(upper, tradeoffs, highlight_styles, welfare_columns, regions, colors)
        colorbar = fig.colorbar(
            colors, cax=color_ax, orientation="horizontal", ticks=style["colorbar_ticks"],
        )
        colorbar.ax.xaxis.set_label_position("top")
        colorbar.set_label(_MOMA_RISK_LABEL, labelpad=4)
        colorbar.ax.tick_params(length=2.5, width=0.65, pad=2)
        colorbar.outline.set_visible(False)
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")

        if highlighted_profiles:
            handles = [
                Line2D(
                    [], [], label=label, linestyle="-" if highlight_styles[profile] == "-" else (0, (2.4, 1.2)),
                    color=colors.to_rgba(tradeoffs.loc[profile, "exceedance"]),
                    linewidth=style["highlight_width"], path_effects=_moma_line_edge(),
                )
                for profile, label in highlighted_profiles.items()
            ]
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.975),
                       ncol=len(handles), frameon=False, handlelength=2.8,
                       handletextpad=0.55, columnspacing=1.3, borderaxespad=0)
    return fig


def plot_moma_regional_tradeoff_panels(prepared, experiment_labels, baseline_labels, welfare_columns, regions,
                             *, dashed_profile=None, dotted_profile=None):
    """Combine the three main experiments with one shared exceedance scale."""
    positions = (
        (0.127, 0.565, 0.837, 0.305),
        (0.127, 0.212, 0.375, 0.205),
        (0.575, 0.212, 0.375, 0.205),
    )
    style = _MOMA_TRADEOFF_STYLE
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig = plt.figure(figsize=(style["size"][0], 5.2))
        colorbar_axis = fig.add_axes((0.245, 0.064, 0.51, 0.018))
        cmap = LinearSegmentedColormap.from_list("exceedance", style["risk_colors"])
        risk_values = pd.concat([tradeoffs["exceedance"] for tradeoffs, _ in prepared.values()])
        colors = cm.ScalarMappable(norm=mcolors.Normalize(risk_values.min(), risk_values.max()), cmap=cmap)

        for index, (key, heading) in enumerate(experiment_labels.items()):
            tradeoffs, benchmark = prepared[key]
            ax = fig.add_axes(positions[index])
            highlights = baseline_labels if index == 0 else (benchmark,)
            line_styles = {profile: "-" for profile in highlights}
            if index == 0:
                for profile in highlights:
                    if profile == dashed_profile:
                        line_styles[profile] = (0, (7, 2.5))
                    if profile == dotted_profile:
                        line_styles[profile] = (0, (1.2, 1.4))
            _draw_moma_tradeoffs(
                ax, tradeoffs, line_styles, welfare_columns, regions, colors,
                top_profile=dotted_profile,
            )
            box = ax.get_position()
            heading_y = 0.958 if index == 0 else 0.473
            letter_x = box.x0 - (0.061 if index == 2 else 0.076)
            fig.text(letter_x, heading_y, "abc"[index], fontweight="bold", va="center")
            fig.text((box.x0 + box.x1) / 2, heading_y, f"{heading}{' ' if index == 0 else chr(10)}({len(tradeoffs)} equilibria)",
                     ha="center", va="center", fontweight="bold", fontsize=8.0 if index == 0 else 7.4)
            if index == 0:
                handles = [
                    Line2D(
                        [], [], label=label,
                        linestyle="-" if line_styles[profile] == "-" else
                        (0, (1.2, 1.4)) if profile == dotted_profile else (0, (2.4, 1.2)),
                        color=colors.to_rgba(tradeoffs.loc[profile, "exceedance"]),
                        linewidth=style["highlight_width"], path_effects=_moma_line_edge(),
                    )
                    for profile, label in baseline_labels.items()
                ]
                fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.538, 0.940 if len(handles) > 3 else 0.932),
                           ncol=2 if len(handles) > 3 else 3, frameon=False, handlelength=2.4, handletextpad=0.5,
                           columnspacing=1.6 if len(handles) > 3 else 1.0, labelspacing=0.3, borderaxespad=0, fontsize=7.1)
            else:
                labels = [fill(region, width=12) for region in regions]
                labels[3] = "OECD\n& EU"
                ax.set_xlim(-0.10, len(regions) - 0.88)
                ax.set_xticks(np.arange(len(regions)), labels, fontsize=6.25)
                ax.set_ylabel("")
                ax.tick_params(axis="x", pad=3)
                ax.tick_params(axis="y", labelsize=7)
                handle = Line2D([], [], label="Welfare-focused", linewidth=style["highlight_width"], path_effects=_moma_line_edge(),
                                color=colors.to_rgba(tradeoffs.loc[benchmark, "exceedance"]))
                fig.legend(handles=[handle], loc="center", bbox_to_anchor=((box.x0 + box.x1) / 2, 0.435),
                           frameon=False, handlelength=2.4, handletextpad=0.5, borderaxespad=0, fontsize=7.1)

        colorbar = fig.colorbar(
            colors, cax=colorbar_axis, orientation="horizontal", ticks=style["colorbar_ticks"],
        )
        colorbar.ax.xaxis.set_label_position("top")
        colorbar.set_label("Fraction above 2 °C in 2100 (%)", labelpad=4)
        colorbar.ax.tick_params(length=2.5, width=0.65, pad=2)
        colorbar.outline.set_visible(False)
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")
    return fig


# Fair and ambitious, Reversed burden, Welfare-focused, and Welfare-focused from the
# intragenerational and intergenerational experiments (cooler blue to warmer red, as Figure 2).
_MOMA_PATHWAY_STYLES = (
    ("#1F3B73", "solid"),
    ("#6F93CC", "longdash"),
    ("#B62430", "solid"),
    ("#E0857B", "dash"),
    ("#8A6D3B", "dashdot"),
)
_MOMA_OUTCOME_LINES = ("-", (0, (6, 2)), "-", (0, (2, 2)), (0, (6, 2, 1.5, 2)))


def _style_moma_pathway_figure(fig, width, height, legend_y, top_margin, entrywidth):
    fig.update_layout(
        template="plotly_white", width=width, height=height, font={"size": 10, "color": "black"},
        margin={"l": 52, "r": 15, "t": top_margin, "b": 27},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": legend_y, "yanchor": "top",
                "entrywidth": entrywidth, "entrywidthmode": "pixels", "font": {"size": 9.5}},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, tickfont={"size": 9})
    fig.update_yaxes(showgrid=False, zeroline=False, tickfont={"size": 9})


def plot_moma_temperature(years, medians, endpoint_members, outcome_labels):
    """Plot median global temperature over time and its uncertainty in 2100.

    medians is (outcome, year) and endpoint_members is (outcome, member) in 2100.
    Boxes show the middle half of the members and whiskers the full range.
    """
    colors = [color for color, _ in _MOMA_PATHWAY_STYLES]
    lines = _MOMA_OUTCOME_LINES
    box_names = [label.replace(" (", "\n(") for label in outcome_labels]
    with plt.rc_context({**_MOMA_FIGURE_RC, "savefig.bbox": "standard"}):
        fig = plt.figure(figsize=(7.2, 3.7))
        ax = fig.add_axes([0.065, 0.28, 0.565, 0.64])
        boxes = fig.add_axes([0.665, 0.28, 0.325, 0.64], sharey=ax)
        for index, label in enumerate(outcome_labels):
            color = colors[index]
            ax.plot(years, medians[index], color=color, ls=lines[index], lw=2.0, label=label,
                    zorder=3 + index * 0.1)
            boxes.boxplot(
                endpoint_members[index], positions=[index], widths=0.6, whis=(0, 100),
                patch_artist=True,
                boxprops={"facecolor": to_rgba(color, 0.55), "edgecolor": color, "linewidth": 1.1},
                medianprops={"color": "#111111", "linewidth": 1.4},
                whiskerprops={"color": color, "linewidth": 1.1},
                capprops={"color": color, "linewidth": 1.1},
            )
        for panel in (ax, boxes):
            panel.axhline(2, color="#222222", lw=0.7, zorder=0)
        ax.text(years[0] + 2, 2.04, "2 °C", ha="left", va="bottom", fontsize=8)
        ax.set_xlim(years[0] - 2, years[-1] + 2)
        ax.set_ylim(min(0.95, endpoint_members.min() - 0.15), max(4.75, endpoint_members.max() + 0.15))
        ax.set_yticks([1, 2, 3, 4])
        ax.set_xticks([2025, 2050, 2075, 2100])
        ax.set_ylabel("Global temperature (°C)")
        ax.legend(loc="upper left", frameon=False, fontsize=8, handlelength=2.6, labelspacing=0.45,
                  borderaxespad=0.2)
        ax.set_title("Median over time", fontsize=9, pad=6, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        boxes.set_xlim(-0.55, len(outcome_labels) - 0.45)
        boxes.set_xticks(range(len(outcome_labels)), box_names, fontsize=7, rotation=40,
                         ha="right", rotation_mode="anchor", linespacing=1.0)
        boxes.tick_params(axis="x", length=0, pad=2)
        boxes.tick_params(axis="y", left=False, labelleft=False)
        boxes.spines[["top", "right", "left", "bottom"]].set_visible(False)
        boxes.set_title("Temperature uncertainty in 2100", fontsize=9, pad=6, loc="left")
    return fig


def plot_moma_regional_pathways(years, medians, no_mitigation, regions, outcome_labels):
    """Plot median regional CO₂ emissions, one panel per region with its own scale.

    medians is (outcome, region, year) and no_mitigation is (region, year).
    """
    colors = [color for color, _ in _MOMA_PATHWAY_STYLES]
    with plt.rc_context({**_MOMA_FIGURE_RC, "font.size": 8, "savefig.bbox": "standard"}):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4))
        fig.subplots_adjust(left=0.07, right=0.985, bottom=0.07, top=0.93, wspace=0.24, hspace=0.36)
        for region_index, (region, ax) in enumerate(zip(regions, axes.flat)):
            ax.plot(years, no_mitigation[region_index], color="black", lw=2.0, ls=(0, (0.05, 2.0)),
                    dash_capstyle="round", label="SSP2 baseline emissions")
            for index, label in enumerate(outcome_labels):
                ax.plot(years, medians[index, region_index], color=colors[index],
                        ls=_MOMA_OUTCOME_LINES[index], lw=1.8, label=label, zorder=3 + index * 0.1)
                if _MOMA_OUTCOME_LINES[index] != "-":  # close the last dash at the end year
                    ax.plot(years[-3:], medians[index, region_index, -3:], color=colors[index],
                            lw=1.8, solid_capstyle="butt", zorder=3 + index * 0.1)
            top = max(no_mitigation[region_index].max(), medians[:, region_index].max())
            ax.set_ylim(-0.035 * top, 1.08 * top)
            ax.set_xlim(years[0] - 2, years[-1] + 2)
            ax.set_xticks([2025, 2050, 2075, 2100])
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.set_title(region, fontsize=9, loc="left", pad=5)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1, 2].axis("off")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        axes[1, 2].legend(handles, [label.replace(" (", "\n(") for label in labels],
                          loc="center left", bbox_to_anchor=(-0.08, 0.5), frameon=False, fontsize=8,
                          handlelength=2.6, labelspacing=0.7, borderaxespad=0)
        fig.supylabel("CO₂ emissions (GtCO₂ per year)", x=0.008, fontsize=8.5)
    return fig


def plot_moma_regional_impacts(values, interval, regions, outcome_labels):
    """Compare five policy outcomes on three aligned regional panels."""
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.07)
    region_positions = np.arange(len(regions)) * 1.52
    offsets = np.linspace(-0.36, 0.36, len(outcome_labels))
    headings = ("Abatement spending", "Climate damages", "Consumption change")

    # Enclose all whiskers and give a dollar the same visual length in every panel.
    rounding = 500
    lower_bounds = rounding * np.floor(np.minimum(0, interval[0].min(axis=(0, 2))) / rounding)
    upper_bounds = rounding * np.ceil(np.maximum(0, interval[1].max(axis=(0, 2))) / rounding)
    span = max(rounding, np.max(upper_bounds - lower_bounds))

    for metric, heading in enumerate(headings):
        col = metric + 1
        for outcome, ((color, _), label, offset) in enumerate(
            zip(_MOMA_PATHWAY_STYLES, outcome_labels, offsets),
        ):
            means = values[outcome, metric]
            lower, upper = interval[:, outcome, metric]
            fig.add_trace(go.Bar(
                x=means, y=region_positions + offset, orientation="h", base=0, width=0.15,
                name=label.replace(" (", "<br>("), legendgroup=label, showlegend=metric == 0,
                marker={"color": color, "line": {"width": 0}},
                error_x={"type": "data", "symmetric": False, "array": upper - means,
                         "arrayminus": means - lower, "color": "#2b3035",
                         "thickness": 0.75, "width": 1.6},
                customdata=np.column_stack((lower, upper)),
                hovertemplate=("%{x:,.0f} USD per person per year"
                               "<br>5th–95th percentiles: %{customdata[0]:,.0f} to %{customdata[1]:,.0f}"
                               "<extra>%{fullData.name}</extra>"),
            ), row=1, col=col)

        lower = lower_bounds[metric]
        if metric == 2:
            lower = upper_bounds[metric] - span
            fig.add_vline(x=0, line_color="#777777", line_width=0.8, layer="below", row=1, col=col)
        fig.update_xaxes(
            range=[lower, lower + span],
            tickformat=",.0f", tick0=0, dtick=1000, showline=True, linewidth=0.8,
            linecolor="black", ticks="outside", row=1, col=col,
        )
        left, right = fig.get_subplot(1, col).xaxis.domain
        fig.add_annotation(
            x=(left + right) / 2, y=1, yshift=11, xref="paper", yref="paper",
            text=heading, xanchor="center", yanchor="bottom", showarrow=False, font={"size": 11},
        )
        fig.add_annotation(
            x=left, y=1, yshift=11, xref="paper", yref="paper",
            text=f"<b>{'abc'[metric]}</b>", xanchor="left", yanchor="bottom", showarrow=False,
            font={"size": 12},
        )

    fig.update_yaxes(range=[region_positions[-1] + 0.64, -0.64])
    fig.update_yaxes(tickvals=region_positions, ticktext=list(regions), ticks="",
                     ticklabelstandoff=7, row=1, col=1)
    fig.add_annotation(
        x=0.5, y=0, yshift=-34, xref="paper", yref="paper",
        text="2005 USD PPP per person per year", xanchor="center", yanchor="top",
        showarrow=False, font={"size": 10},
    )
    _style_moma_pathway_figure(fig, width=672, height=525, legend_y=1.26, top_margin=112, entrywidth=110)
    fig.update_layout(
        barmode="overlay", margin={"l": 129, "r": 19, "t": 100, "b": 60},
        legend={"x": 0.015, "xanchor": "left"},
    )
    return fig


# Asia, Latin America, Middle East & Africa, OECD & EU, Reforming Economies (same as the region map)
_MOMA_REGION_COLORS = ("#FC8D62", "#5D69B1", "#DAA51B", "#2F8AC4", "#99C945")


def plot_moma_burden_stack(years, abatement, damages, gross_output, regions, outcome_labels):
    """Stack regional abatement spending above zero and damages below, in % of world gross output.

    The three arrays have shape (outcome, region, year). Each share uses the world gross
    output of the same outcome and year, so the regions add up to the world total.
    """
    world = gross_output.sum(axis=1, keepdims=True)
    spent, left = 100 * abatement / world, 100 * damages / world
    top, bottom = spent.sum(axis=1).max() + 1, left.sum(axis=1).max() + 0.8
    # Reforming Economies is too small to see, so label its share of its own gross output
    small = list(regions).index("Reforming Economies")
    window = np.asarray(years) <= 2100
    own_up, own_down = (100 * x[:, small, window].sum(axis=1) / gross_output[:, small, window].sum(axis=1)
                        for x in (abatement, damages))
    dark = tuple(0.65 * np.array(matplotlib.colors.to_rgb(_MOMA_REGION_COLORS[small])))
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig, axes = plt.subplots(1, len(outcome_labels), figsize=(7.2, 4.2), sharey=True,
                                 layout="constrained")
        for ax, up, down, label in zip(axes, spent, left, outcome_labels):
            ax.stackplot(years, up, colors=_MOMA_REGION_COLORS, linewidth=0, labels=regions)
            ax.stackplot(years, -down, colors=_MOMA_REGION_COLORS, linewidth=0)
            ax.axhline(0, color="white", lw=1.2)
            ax.axvline(2100, color="#444444", lw=0.6, ls=":")
            ax.set_xlim(years[0], years[-1])
            ax.set_xticks([years[0], 2100, years[-1]])
            tick_labels = ax.get_xticklabels()
            for tick, side in zip(tick_labels, ("right", "left", "right")):
                tick.set_horizontalalignment(side)
            ax.tick_params(direction="out", length=2.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(label.replace(" (", "\n("), fontsize=8.5)
        ticks = np.arange(-2 * int(bottom // 2), 2 * int(top // 2) + 1, 2)
        ticks = ticks[(ticks > -bottom) & (ticks < top)]
        axes[0].set_ylim(-bottom, top)
        axes[0].set_yticks(ticks, [str(abs(tick)) for tick in ticks])
        axes[0].set_ylabel("% of world gross output")
        x = years[-1] - 4
        axes[0].text(x, top - 0.7, "Spent on\nabatement ↑", ha="right", va="center", fontsize=7)
        axes[0].text(x, 0.8 - bottom, "Damages ↓", ha="right", va="center", fontsize=7)
        for k, ax in enumerate(axes):
            name = "Reforming\nEconomies\n" if k == 0 else ""
            peak = np.argmax(spent[k, small])
            far = np.searchsorted(years, 2130)
            top_point = spent[k, :, peak].sum() - spent[k, small, peak] / 2
            # offsets are in points, so the leader lines stay short in every panel
            for text, point, offset, align in (
                (f"{name}{own_up[k]:.1f}%", (years[peak], top_point),
                 (20, -12) if k == 0 else (14, 6) if top_point > 3 else (12, 22), ("left", "center")),
                (f"{own_down[k]:.1f}%",
                 (years[far], -(left[k, :, far].sum() - left[k, small, far] / 2)),
                 (-10, -13), ("center", "top")),
            ):
                ax.annotate(text, xy=point, xytext=offset, textcoords="offset points",
                            ha=align[0], va=align[1], fontsize=7, fontweight="bold", color=dark,
                            linespacing=1.0,
                            arrowprops=dict(arrowstyle="-", color=dark, lw=0.6, shrinkA=1, shrinkB=0))
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncols=len(regions), fontsize=7.5,
                   frameon=False, handlelength=0.9, columnspacing=1.0, handletextpad=0.4)
    return fig


def plot_moma_decile_burden(years, abatement, damages, regions, outcome_labels):
    """Overlay the losses of the poorest, middle and richest income groups, per region and policy.

    abatement and damages have shape (outcome, region, year, group) with groups ordered
    poorest, middle, richest, each in % of the group's own consumption before both.
    Abatement is drawn above zero and damages below. Every area starts at zero.
    """
    names = ("Poorest decile (outer edge)", "Middle, 2nd to 9th deciles (dashed edge)",
             "Richest decile (inner edge)")
    strength, styles = (0.28, 0.62, 1.0), ("-", "--", "-")
    top, bottom = np.ceil(abatement.max()) + 1, np.ceil(damages.max()) + 0.5
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig, axes = plt.subplots(len(regions), len(outcome_labels), figsize=(7.2, 6.2),
                                 sharex=True, sharey=True, layout="constrained")
        for r, (row, region, color) in enumerate(zip(axes, regions, _MOMA_REGION_COLORS)):
            base = np.array(plt.matplotlib.colors.to_rgb(color))
            for o, ax in enumerate(row):
                for values, sign in ((abatement[o, r], 1), (damages[o, r], -1)):
                    for g in range(3):
                        fill = 1 - strength[g] * (1 - base)
                        ax.fill_between(years, 0, sign * values[:, g], color=fill, lw=0)
                    for g in range(3):
                        ax.plot(years, sign * values[:, g], color=0.55 * base, lw=0.5, ls=styles[g])
                ax.axhline(0, color="white", lw=1.0)
                ax.axvline(2100, color="#444444", lw=0.6, ls=":")
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(direction="out", length=2.5)
            row[0].set_ylabel(region.replace(" & ", " &\n").replace("Latin ", "Latin\n")
                              .replace("Reforming ", "Reforming\n"), fontsize=7.5)
        for ax, label in zip(axes[0], outcome_labels):
            ax.set_title(label.replace(" (", "\n("), fontsize=8)
        ticks = np.arange(-5 * int(bottom // 5), 5 * int(top // 5) + 1, 5)
        axes[0, 0].set_ylim(-bottom, top)
        axes[0, 0].set_yticks(ticks, [str(abs(tick)) for tick in ticks])
        axes[0, 0].set_xlim(years[0], years[-1])
        axes[0, 0].set_xticks([2100, 2200, 2300])
        x = years[-1] - 4
        axes[0, 0].text(x, top - 2.5, "Abatement ↑", ha="right", va="center", fontsize=7)
        axes[0, 0].text(x, 2.5 - bottom, "Damages ↓", ha="right", va="center", fontsize=7)
        fig.supylabel("% of the group's own consumption before abatement and damages", fontsize=8)
        handles = [plt.matplotlib.patches.Patch(facecolor=str(1 - 0.7 * strength[g]), edgecolor="black",
                                                ls=styles[g], lw=0.6, label=names[g]) for g in range(3)]
        fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=7.5,
                   frameon=False, handlelength=1.6, columnspacing=1.2)
    return fig


def plot_moma_inequality(years, theil, cases, outcome_labels):
    """Global Theil-L of consumption per person, between and within model regions.

    theil has shape (outcome, case, component, year) with components (between, within)
    and cases as saved by analysis/prepare_moma_deciles.py. The top row stacks the index
    after damages and abatement. The lower rows show what damages alone and abatement
    alone add to it, compared with consumption with neither taken out.
    After Emmerling et al. (2024), Figure 1.
    """
    case = {str(name): i for i, name in enumerate(cases)}
    within_color, between_color = "#35506b", "#b9cbdc"
    total = theil[:, case["both"]]
    changes = (("damages_only", "Added by\ndamages"), ("abatement_only", "Added by\nabatement"))
    deltas = [theil[:, case[name]] - theil[:, case["neither"]] for name, _ in changes]
    low, high = min(d.min() for d in deltas), max(d.max() for d in deltas)
    pad = 0.06 * (high - low)
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig, axes = plt.subplots(3, len(outcome_labels), figsize=(7.2, 5.2), sharex=True,
                                 sharey="row", layout="constrained",
                                 gridspec_kw={"height_ratios": [2.0, 1, 1]})
        for o, (ax, label) in enumerate(zip(axes[0], outcome_labels)):
            between, within = total[o]
            ax.fill_between(years, 0, within, color=within_color, lw=0, label="Within regions")
            ax.fill_between(years, within, within + between, color=between_color, lw=0,
                            label="Between regions")
            ax.set_title(label.replace(" (", "\n("), fontsize=8)
            for row, delta in zip(axes[1:], deltas):
                row[o].axhline(0, color="#999999", lw=0.5)
                row[o].plot(years, delta[o, 1], color=within_color, lw=1.3, label="Within regions")
                row[o].plot(years, delta[o, 0], color="#7f9bb8", lw=1.3, ls="--",
                            label="Between regions")
        for ax in axes.flat:
            ax.axvline(2100, color="#444444", lw=0.6, ls=":")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", length=2.5)
        axes[0, 0].set_ylim(0, total.sum(axis=1).max() * 1.04)
        axes[0, 0].set_ylabel("Theil index", fontsize=8)
        for row, delta_label in zip(axes[1:], (label for _, label in changes)):
            row[0].set_ylim(low - pad, high + pad)
            row[0].set_ylabel(delta_label, fontsize=8)
        axes[0, 0].set_xlim(years[0], years[-1])
        axes[0, 0].set_xticks([2100, 2200, 2300])
        fill_handles, fill_names = axes[0, 0].get_legend_handles_labels()
        line_handles, _ = axes[1, 0].get_legend_handles_labels()
        fig.legend(fill_handles + line_handles,
                   fill_names + ["Change within regions", "Change between regions"],
                   loc="outside lower center", ncols=4, fontsize=7.5, frameon=False,
                   handlelength=1.6, columnspacing=1.2)
    return fig


def plot_moma_halves_inequality(years, abatement, damages, theil, cases, outcome_labels):
    """Losses of the poorer and richer half of the world, and the change in the Theil-L index.

    abatement and damages have shape (outcome, year, half) from moma_half_burden. theil has
    shape (outcome, case, component, year) with components (between, within) and cases as
    saved by analysis/prepare_moma_deciles.py. The lower rows are each single-cost case
    minus the case with neither cost taken out.
    """
    case = {str(name): i for i, name in enumerate(cases)}
    halves = (("Poorer half of world population", "#0072B2", "-"),
              ("Richer half of world population", "#D55E00", "--"))
    costs = (("damages_only", "Change from damages", "#8B1E3F", "-"),
             ("abatement_only", "Change from abatement", "#009E73", "-."))
    changes = {key: theil[:, case[key]] - theil[:, case["neither"]] for key, *_ in costs}
    top = max(abatement.max(), damages.max()) * 1.05
    low = min(c.min() for c in changes.values())
    high = max(c.max() for c in changes.values())
    pad = 0.06 * (high - low)
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig = plt.figure(figsize=(7.2, 7.0), layout="constrained")
        grid = fig.add_gridspec(5, len(outcome_labels), height_ratios=[1, 1, 0.34, 1, 1])
        rows = []
        for grid_row in (0, 1, 3, 4):
            first = fig.add_subplot(grid[grid_row, 0], sharex=rows[0][0] if rows else None)
            rows.append([first] + [fig.add_subplot(grid[grid_row, o], sharex=first, sharey=first)
                                   for o in range(1, len(outcome_labels))])
        for row, values, label in zip(rows[:2], (damages, abatement), ("Damages", "Abatement")):
            for o, ax in enumerate(row):
                for h, (name, color, style) in enumerate(halves):
                    ax.plot(years, values[o, :, h], color=color, ls=style, lw=1.4, label=name)
            row[0].set_ylabel(f"{label}\n(% lost)", fontsize=8)
        for row, component, label in zip(rows[2:], (0, 1), ("Between regions", "Within regions")):
            for o, ax in enumerate(row):
                ax.axhline(0, color="#999999", lw=0.6)
                for key, name, color, style in costs:
                    ax.plot(years, changes[key][o, component], color=color, ls=style, lw=1.4, label=name)
            row[0].set_ylabel(f"{label}\n(change in Theil)", fontsize=8)
        for r, row in enumerate(rows):
            row[0].set_ylim(*((0, top) if r < 2 else (low - pad, high + pad)))
            for o, ax in enumerate(row):
                ax.axvline(2100, color="#444444", lw=0.6, ls=":")
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(direction="out", length=2.5, labelbottom=r in (1, 3), labelleft=o == 0)
        for ax, label in zip(rows[0], outcome_labels):
            ax.set_title(label.replace(" (", "\n("), fontsize=8)
        rows[0][0].set_xlim(years[0], years[-1])
        rows[0][0].set_xticks([2100, 2200, 2300])
        rows[2][0].text(0.97, 0.95, "above 0 =\nmore unequal", transform=rows[2][0].transAxes,
                        ha="right", va="top", fontsize=7)
        between_blocks = fig.add_subplot(grid[2, :])
        between_blocks.axis("off")
        between_blocks.legend(*rows[0][0].get_legend_handles_labels(), loc="center", ncols=2,
                              fontsize=7.5, frameon=False, handlelength=2.4)
        fig.legend(*rows[2][0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
                   fontsize=7.5, frameon=False, handlelength=2.4)
        fig.align_ylabels([row[0] for row in rows])
    return fig


def save_moma_plotly_figure(fig, output_stem):
    """Export a Plotly publication figure as a vector PDF and a 300 dpi PNG."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(output_stem.with_suffix(".pdf"))
    fig.write_image(output_stem.with_suffix(".png"), scale=_MOMA_PREVIEW_DPI / 96)


def plot_moma_same_warming(years, abatement, gross_output, regions, titles, welfare=None):
    """Show who pays in two policies with the same warming, as variable-width bars.

    ``abatement`` and ``gross_output`` have shape (policy, region, year, member).
    Amounts are summed over the years up to 2100. Both panels order the regions by
    their bar height in the first policy. Bar height is abatement spending as % of the
    region's own gross output, width is its share of world gross output and area is
    what it pays. The number on each bar is the share of the world's spending.

    ``welfare`` has shape (policy, region) and gives each region's welfare under a
    policy compared with the other, in %. It adds a lower panel under each policy with
    the same region order and bar widths.
    """
    window = np.asarray(years) <= 2100
    spent = abatement[:, :, window].sum(axis=2)
    output = gross_output[:, :, window].sum(axis=2)
    height = 100 * (spent / output).mean(axis=-1)
    width = 100 * (output / output.sum(axis=1, keepdims=True)).mean(axis=-1)
    share = 100 * (spent / spent.sum(axis=1, keepdims=True)).mean(axis=-1)
    order = np.argsort(-height[0], kind="stable")

    size = (7.2, 3.55 if welfare is None else 6.15)
    lift = size[1] - 3.55  # room for the welfare panels below
    top = max(6.4, height.max() + 0.7)

    with plt.rc_context(_MOMA_FIGURE_RC):
        fig = plt.figure(figsize=size)

        def place(x, y, text, **kwargs):
            fig.text(x / size[0], y / size[1], text, ha="left", va="center", **kwargs)

        for policy, (text_x, axes_x) in enumerate(((0.08, 0.5), (3.74, 4.04))):
            place(text_x, 3.12 + lift, titles[policy], fontsize=9.5, fontweight="bold")
            ax = fig.add_axes((axes_x / size[0], (0.48 + lift) / size[1], 3.02 / size[0], 2.3 / size[1]))
            left = 0.0
            for position, i in enumerate(order):
                h, w, color = height[policy, i], width[policy, i], _MOMA_REGION_COLORS[i]
                ax.bar(left, h, w, align="edge", color=color, edgecolor="white", linewidth=0.8)
                label = f"{share[policy, i]:.0f}%" if share[policy, i] >= 1 else "<1%"
                dark = tuple(0.65 * np.array(matplotlib.colors.to_rgb(color)))
                if w > 12 and h > 0.8:
                    light = np.dot(matplotlib.colors.to_rgb(color), (0.299, 0.587, 0.114)) < 0.55
                    ax.text(left + w / 2, 0.2, label, ha="center", va="bottom", fontsize=8.5,
                            color="white" if light else "black")
                else:
                    # A label wider than its bar must clear a taller neighbour on its right.
                    neighbour = height[policy, order[position + 1]] if position + 1 < len(order) else 0
                    if w < 7 and neighbour > h + 0.3:
                        ax.plot([left + w / 2] * 2, [h + 0.05, neighbour + 0.1], color=dark, lw=0.6)
                        ax.text(left + 0.3, neighbour + 0.12, label, ha="left", va="bottom",
                                fontsize=8.5, color=dark)
                    else:
                        ax.text(left + 0.3, h + 0.1, label, ha="left", va="bottom", fontsize=8.5,
                                color=dark)
                left += w
            ax.set_xlim(0, 100)
            ax.set_ylim(0, top)
            ax.set_yticks(np.arange(0, top, 2))
            ax.set_xlabel("Share of world gross output (%)", labelpad=2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", length=2.5)
            if policy == 0:
                ax.set_ylabel("Abatement spending (% of own gross output)", fontsize=8, labelpad=3)
            if welfare is None:
                continue
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)
            place(text_x, 2.60, "Regional welfare", fontsize=9.5, fontweight="bold")
            ax = fig.add_axes((axes_x / size[0], 0.45 / size[1], 3.02 / size[0], 1.8 / size[1]))
            left = 0.0
            for i in order:
                value, w = welfare[policy][i], width[policy, i]
                ax.bar(left, value, w, align="edge", color=_MOMA_REGION_COLORS[i],
                       edgecolor="white", linewidth=0.8)
                x, ha = (left + 0.3, "left") if w < 6 else (left + w / 2, "center")
                ax.text(x, value + (0.12 if value > 0 else -0.12),
                        f"{value:+.1f}%".replace("-", "\u2212"), ha=ha,
                        va="bottom" if value > 0 else "top", fontsize=8.5)
                left += w
            limit = np.ceil(np.abs(welfare).max()) + 0.7
            ticks = np.arange(0, limit, 2)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xlim(0, 100)
            ax.set_ylim(-limit, limit)
            ax.set_yticks(np.concatenate([-ticks[:0:-1], ticks]))
            ax.set_xlabel("Share of world gross output (%)", labelpad=2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", length=2.5)
            if policy == 0:
                ax.set_ylabel("Welfare difference (%)", fontsize=8, labelpad=3)
        handles = [mpatches.Patch(color=color, label=name)
                   for color, name in zip(_MOMA_REGION_COLORS, regions)]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08 / size[0], (3.47 + lift) / size[1]),
                   ncols=len(regions), frameon=False, fontsize=8, handlelength=1.0,
                   handletextpad=0.4, columnspacing=1.0, borderaxespad=0, borderpad=0)
        fig.align_ylabels()
    return fig


def plot_moma_equity_experiments(prepared, experiment_labels, median_warming, welfare_columns, regions,
                                 years, emissions, no_mitigation, burden_years, abatement, damages, gross_output):
    """Welfare-focused outcomes of the two equity experiments.

    The top row holds the retained equilibria of each experiment, the middle row the median
    emissions of its welfare-focused policy and the bottom row that policy's abatement
    spending and damages. Colors of the equilibria use one scale over all experiments in
    prepared, as in plot_moma_regional_tradeoff_panels.
    experiment_labels: dict from experiment key to panel heading, the two equity experiments.
    median_warming: median 2100 warming of each welfare-focused policy, in the same order.
    emissions is (experiment, region, year) and no_mitigation (region, year). abatement,
    damages and gross_output are (experiment, region, year) in money.
    """
    world = gross_output.sum(axis=1, keepdims=True)
    spent, lost = 100 * abatement / world, 100 * damages / world
    top, bottom = spent.sum(axis=1).max() + 1, lost.sum(axis=1).max() + 0.8
    labels = [fill(region, width=12) for region in regions]
    labels[3] = "OECD\n& EU"
    dotted = (0, (0.05, 2.0))
    style = _MOMA_TRADEOFF_STYLE
    height = 9.2

    def rect(x, from_top, width, tall):  # from_top and tall in inches
        return x, 1 - (from_top + tall) / height, width, tall / height

    def y(inches):
        return 1 - inches / height

    with plt.rc_context(_MOMA_FIGURE_RC):
        fig = plt.figure(figsize=(7.2, height))
        cmap = LinearSegmentedColormap.from_list("exceedance", style["risk_colors"])
        risk = pd.concat([tradeoffs["exceedance"] for tradeoffs, _ in prepared.values()])
        colors = cm.ScalarMappable(norm=mcolors.Normalize(risk.min(), risk.max()), cmap=cmap)
        colorbar = fig.colorbar(colors, cax=fig.add_axes(rect(0.245, 0.34, 0.51, 0.09)),
                                orientation="horizontal", ticks=style["colorbar_ticks"])
        colorbar.ax.xaxis.set_label_position("top")
        colorbar.set_label("Fraction above 2 °C in 2100 (%)", labelpad=4)
        colorbar.ax.tick_params(length=2.5, width=0.65, pad=2)
        colorbar.outline.set_visible(False)
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")

        line_colors = []
        for index, (key, heading) in enumerate(experiment_labels.items()):
            tradeoffs, benchmark = prepared[key]
            left, width = (0.085, 0.575)[index], 0.41
            ax = fig.add_axes(rect(left, 1.0, width, 1.75))
            _draw_moma_tradeoffs(ax, tradeoffs, {benchmark: "-"}, welfare_columns, regions, colors)
            ax.set_xlim(-0.5, len(regions) - 0.5)
            ax.set_xticks(np.arange(len(regions)), labels, fontsize=6.5)
            ax.tick_params(axis="x", pad=3)
            ax.tick_params(axis="y", labelsize=7)
            if index:
                ax.set_ylabel("")
            fig.text(left + width / 2, y(0.83), f"{'ab'[index]}  {heading} ({len(tradeoffs)} equilibria)",
                     ha="center", fontsize=7.6, fontweight="bold")
            share = tradeoffs.loc[benchmark, "exceedance"]
            line_colors.append(colors.to_rgba(share))
            handle = Line2D([], [], linewidth=style["highlight_width"], color=line_colors[-1],
                            path_effects=_moma_line_edge(),
                            label=f"Welfare-focused ({share:.0f}% above 2 °C, median {median_warming[index]:.2f} °C)")
            fig.legend(handles=[handle], loc="center", bbox_to_anchor=(left + width / 2, y(3.22)),
                       frameon=False, fontsize=7.1)

        fig.text(0.02, y(3.58), "c  Median CO₂ emissions (GtCO₂ per year)", fontsize=8.5, fontweight="bold")
        for r, region in enumerate(regions):
            ax = fig.add_axes(rect(0.055 + r * 0.19, 4.05, 0.155, 1.35))
            ax.plot(years, no_mitigation[r], color="black", lw=1.8, ls=dotted, dash_capstyle="round")
            for index, color in enumerate(line_colors):
                ax.plot(years, emissions[index, r], color=color, lw=1.8, path_effects=_moma_line_edge())
            highest = max(no_mitigation[r].max(), emissions[:, r].max())
            ax.set_ylim(-0.035 * highest, 1.08 * highest)
            ax.set_xlim(2022, 2103)
            ax.set_xticks([2025, 2100])
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=7, length=2.5, direction="out")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(region if len(region) <= 13 else fill(region, width=12), fontsize=7.5, pad=4, loc="left")
        handles = [Line2D([], [], color=color, lw=2.6, path_effects=_moma_line_edge(),
                          label=f"Welfare-focused, {heading.lower()}")
                   for color, heading in zip(line_colors, experiment_labels.values())]
        handles.append(Line2D([], [], color="black", lw=1.8, ls=dotted, dash_capstyle="round",
                              label="SSP2 baseline emissions"))
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.52, y(5.75)), ncols=3,
                   frameon=False, fontsize=7.3)

        step = 2
        ticks = np.arange(-step * int(bottom // step), step * int(top // step) + 1, step)
        ticks = ticks[(ticks > -bottom) & (ticks < top)]
        for index, heading in enumerate(experiment_labels.values()):
            left = (0.085, 0.545)[index]
            ax = fig.add_axes(rect(left, 6.35, 0.44, 2.15))
            ax.stackplot(burden_years, spent[index], colors=_MOMA_REGION_COLORS, linewidth=0, labels=regions)
            ax.stackplot(burden_years, -lost[index], colors=_MOMA_REGION_COLORS, linewidth=0)
            ax.axhline(0, color="white", lw=1.2)
            ax.axvline(2100, color="#444444", lw=0.6, ls=":")
            ax.set_xlim(burden_years[0], burden_years[-1])
            ax.set_xticks([burden_years[0], 2100, burden_years[-1]])
            for tick, side in zip(ax.get_xticklabels(), ("left", "center", "right")):
                tick.set_horizontalalignment(side)
            ax.set_ylim(-bottom, top)
            ax.set_yticks(ticks, [str(abs(t)) for t in ticks] if not index else [""] * len(ticks))
            ax.tick_params(direction="out", length=2.5, labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            if not index:
                ax.set_ylabel("% of world gross output", fontsize=8)
                ax.text(burden_years[-1] - 4, top - 0.7, "Spent on\nabatement ↑", ha="right", va="center", fontsize=7)
                ax.text(2030, 0.8 - bottom, "Damages ↓", ha="left", va="center", fontsize=7)
                region_handles, region_labels = ax.get_legend_handles_labels()
            fig.text(left + 0.22, y(6.18), f"{'de'[index]}  Spending and damages, {heading.lower()}",
                     ha="center", fontsize=7.6, fontweight="bold")
        fig.legend(region_handles, region_labels, loc="center", bbox_to_anchor=(0.52, y(8.9)), ncols=len(regions),
                   frameon=False, fontsize=7.5, handlelength=0.9, columnspacing=1.0, handletextpad=0.4)
    return fig


def plot_moma_switch_test(table, regions, definition_titles):
    """Every single-region switch away from the three archetypes.

    One column per region and one row per welfare definition. table holds one row per
    definition, policy, region and alternative candidate, as written by
    analysis/prepare_moma_switch_test.py. Color is the region that switches and marker is
    the archetype it starts from. Switches that do not lower welfare or raise the share of
    members above 2 °C fall in the shaded area; those that pay off are circled.
    definition_titles: dict from definition name to row label, in row order.
    """
    markers = {"Fair and ambitious": "o", "Reversed burden": "s", "Welfare-focused": "^"}
    x, y = table["share_change_points"], table["welfare_change_pct"]
    xlim, ylim = (x.min() - 4, x.max() + 4), (y.min() - 0.5, y.max() + 0.6)
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig, axes = plt.subplots(len(definition_titles), len(regions), figsize=(7.2, 5.4),
                                 sharex=True, sharey=True)
        fig.subplots_adjust(left=0.14, right=0.99, bottom=0.16, top=0.93, wspace=0.08, hspace=0.1)
        for row, (definition, label) in zip(axes, definition_titles.items()):
            for ax, region, color in zip(row, regions, _MOMA_REGION_COLORS):
                ax.fill_between([xlim[0], 0], 0, ylim[1], color="#8c8c8c", alpha=0.16, lw=0, zorder=0)
                ax.axhline(0, color="#999999", lw=0.6, zorder=1)
                ax.axvline(0, color="#999999", lw=0.6, zorder=1)
                panel = table[(table["definition"] == definition) & (table["region"] == region)]
                for policy, marker in markers.items():
                    dots = panel[panel["policy"] == policy]
                    ax.scatter(dots["share_change_points"], dots["welfare_change_pct"], s=20,
                               marker=marker, color=color, lw=0, alpha=0.9, zorder=3)
                for dot in panel[panel["switches"]].itertuples():
                    ax.scatter(dot.share_change_points, dot.welfare_change_pct, s=90,
                               facecolor="none", edgecolor="black", lw=1.1, zorder=4)
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                ax.set_xticks([-20, 0, 20])
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(direction="out", length=2.5)
            row[0].set_ylabel(label, fontsize=8.5)
        for ax, region in zip(axes[0], regions):
            ax.set_title(textwrap.fill(region, 14), fontsize=8.5, loc="left")
        fig.text(0.025, 0.55, "Welfare change of the switching region (% of yearly consumption)",
                 rotation=90, ha="center", va="center", fontsize=8.5)
        fig.text(0.565, 0.095, "Change in fraction of ensemble members exceeding 2 °C in 2100 (percentage points)",
                 ha="center", va="center", fontsize=8.5)
        handles = [plt.matplotlib.lines.Line2D([], [], ls="none", marker=marker, color="#555555",
                                               ms=5, label=policy)
                   for policy, marker in markers.items()]
        handles.append(plt.matplotlib.patches.Patch(color="#8c8c8c", alpha=0.3, label="Region would switch"))
        fig.legend(handles=handles, title="Outcome the region starts from", loc="lower center",
                   bbox_to_anchor=(0.565, 0.0), ncols=len(handles), frameon=False, fontsize=7.5,
                   title_fontsize=7.5)
    return fig


def save_moma_figure(fig, output_stem):
    """Export a publication PDF and a 300 dpi PNG from a shared file stem."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig.savefig(output_stem.with_suffix(".pdf"))
        fig.savefig(output_stem.with_suffix(".png"), dpi=_MOMA_PREVIEW_DPI)


def plot_moma_convergence(histories, titles):
    """Hypervolume of each island (thin) and of the five islands merged (thick), for both seeds.

    ``histories`` maps an experiment to ``{seed: (merged, islands)}``, two tables with the
    columns ``evals`` and ``hv`` (``islands`` also has ``island``).
    """
    styles = {66: ("#2166ac", "-"), 555: ("#e08214", (0, (4, 2)))}
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), layout="constrained")
        for ax, (key, title) in zip(axes.flat, titles.items()):
            for seed, (color, line) in styles.items():
                merged, islands = histories[key][seed]
                for _, island in islands.groupby("island"):
                    ax.plot(island.evals / 1000, island.hv, color=color, ls=line, lw=0.9, alpha=0.9)
                ax.plot(merged.evals / 1000, merged.hv, color=color, ls=line, lw=1.8,
                        label=f"Seed {seed}, five islands merged")
            end = merged.evals.iloc[-1] / 1000
            ax.set_title(title, fontsize=7.5)
            ax.set_xticks([0, end / 2, end], ["0", f"{end / 2:.0f}", f"{end:.0f}"])
            ax.set_xlim(0, end * 1.03)
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        for seed, (color, line) in styles.items():
            handles.append(plt.Line2D([], [], color=color, ls=line, lw=0.9))
            labels.append(f"Seed {seed}, one island")
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(handles, labels, loc="center", frameon=False, fontsize=7)
        fig.supxlabel("Evaluations per island (thousands)", fontsize=8.5)
        fig.supylabel("Hypervolume (higher is better)", fontsize=8.5)
    return fig


def plot_moma_policy_parameters(candidates, regions, archetypes):
    """Centers, radii and weights of the five candidate policies in each region.

    ``candidates`` has one row per policy A to E and columns ``center r j``, ``radii r j``
    and ``weights r j``. ``archetypes`` maps a name to its five-letter policy profile.
    Each of the five basis functions has one center and radius per input (temperature,
    temperature change, consumption per person) and one weight. Weights are shown as the
    model uses them, divided by their sum.
    """
    def block(part, r, n):
        return candidates[[f"{part} {r} {j}" for j in range(n)]].to_numpy(dtype=float)

    colors = [color for color, _ in _MOMA_PATHWAY_STYLES]
    scales = (("Centers", "PuOr_r", -1, 1), ("Radii", "viridis", 0, 5), ("Weights", "YlGnBu", 0, 0.5))
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig = plt.figure(figsize=(7.2, 6.4))
        grid = fig.add_gridspec(5, 4, width_ratios=[15, 15, 5, 3.2], left=0.12, right=0.985, top=0.9,
                                bottom=0.155, hspace=0.14, wspace=0.1)
        for r, region in enumerate(regions):
            weights = block("weights", r, 5)
            values = (block("center", r, 15), block("radii", r, 15),
                      weights / weights.sum(axis=1, keepdims=True))
            for c, (data, (title, cmap, low, high)) in enumerate(zip(values, scales)):
                ax = fig.add_subplot(grid[r, c])
                image = ax.imshow(data, aspect="auto", cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
                ax.set_yticks(range(5), list("ABCDE") if c == 0 else [], fontsize=7)
                ax.tick_params(length=0)
                ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
                if c < 2:
                    for k in range(1, 5):
                        ax.axvline(3 * k - 0.5, color="white", lw=2.2)
                    ax.set_xticks(range(15), ["T", "ΔT", "C"] * 5 if r == 4 else [], fontsize=5.5)
                else:
                    ax.set_xticks(range(5), [1, 2, 3, 4, 5] if r == 4 else [], fontsize=7)
                if r == 0:
                    ax.set_title(title, fontsize=8.5)
                if c == 0:
                    dark = tuple(0.7 * v for v in mcolors.to_rgb(_MOMA_REGION_COLORS[r]))
                    ax.set_ylabel(fill(region, width=13), color=dark, fontsize=8, fontweight="bold", labelpad=6)
                if r == 4:
                    box = ax.get_position()
                    cax = fig.add_axes((box.x0 + 0.01, 0.062, box.width - 0.02, 0.013))
                    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[low, (low + high) / 2, high])
                    bar.outline.set_visible(False)
                    cax.tick_params(labelsize=7, length=2)
            ax = fig.add_subplot(grid[r, 3])
            for k, (name, profile) in enumerate(archetypes.items()):
                ax.scatter(k, "ABCDE".index(profile[r]), marker="s", s=34, color=colors[k], label=name)
            ax.set(xlim=(-0.6, 2.6), ylim=(4.5, -0.5), xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
            if r == 0:
                ax.set_title("Used by", fontsize=8.5)
                fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
                           fontsize=7.5, bbox_to_anchor=(0.55, 0.995))
        fig.text(0.45, 0.108, "Inside each of the 5 blocks: T = temperature, ΔT = temperature change, "
                              "C = consumption per person", ha="center", fontsize=7)
        fig.text(0.45, 0.012, "Color scales (one for each column of panels)", ha="center", fontsize=7)
    return fig


def plot_moma_tradeoff_grid(prepared, titles, welfare_columns, regions, *, risk_limits):
    """Regional welfare trade-offs of the seven experiments, drawn as in Figure 2.

    ``prepared`` maps an experiment to ``(tradeoffs, (uniform, lowest_fraction, welfare_focused))``.
    """
    style = _MOMA_TRADEOFF_STYLE
    # line style, marker and marker size of the uniform, lowest-fraction and welfare-focused outcomes
    looks = (("Uniform", (0, (3.6, 2.0)), "o", 5.6), ("Lowest fraction", (0, (0.9, 1.3)), "D", 4.6),
             ("Welfare-focused", "-", "s", 3.8))
    width = 2.3
    with plt.rc_context(_MOMA_FIGURE_RC):
        fig = plt.figure(figsize=(7.2, 9.6))
        cmap = LinearSegmentedColormap.from_list("exceedance", style["risk_colors"])
        colors = cm.ScalarMappable(norm=mcolors.Normalize(*risk_limits), cmap=cmap)
        labels = [fill(region, width=12) for region in regions]
        labels[3] = "OECD\n& EU"
        for index, (key, title) in enumerate(titles.items()):
            tradeoffs, picks = prepared[key]
            column, row = index % 2, index // 2
            ax = fig.add_axes((0.085 + column * 0.485, 0.775 - row * 0.243, 0.40, 0.168))
            _draw_moma_tradeoffs(ax, tradeoffs, {profile: look[1] for profile, look in zip(picks, looks)},
                                 welfare_columns, regions, colors)
            for patch in ax.patches:
                if patch.get_linewidth() == style["highlight_width"]:
                    patch.set_capstyle("butt")  # round caps would close the dashes
                    patch.set_linewidth(width)
            for order, (profile, (_, _, marker, size)) in enumerate(zip(picks, looks)):
                ax.plot(np.arange(len(regions)), tradeoffs.loc[profile, welfare_columns].to_numpy(float),
                        ls="none", marker=marker, ms=size, mfc=colors.to_rgba(tradeoffs.loc[profile, "exceedance"]),
                        mec=style["edge_color"], mew=0.7, zorder=6 + order, clip_on=False)
            ax.set_xlim(-0.12, len(regions) - 0.88)
            ax.set_ylim(-0.03, 1.04)
            ax.set_xticks(np.arange(len(regions)), labels, fontsize=6.3)
            ax.set_ylabel("Normalized regional welfare" if column == 0 else "", fontsize=7.5)
            ax.tick_params(axis="y", labelsize=7)
            box = ax.get_position()
            fig.text(box.x0 - 0.055, box.y1 + 0.030, "abcdefg"[index], fontweight="bold", va="center", fontsize=9)
            fig.text((box.x0 + box.x1) / 2, box.y1 + 0.030, f"{title}\n({len(tradeoffs)} equilibria)",
                     ha="center", va="center", fontweight="bold", fontsize=7.4, linespacing=1.15)
        handles = [Line2D([], [], label=label, ls=ls, lw=width, color="#555555", marker=marker, ms=size,
                          mec=style["edge_color"], dash_capstyle="butt") for label, ls, marker, size in looks]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.62, 0.165), frameon=False, fontsize=8.5,
                   handlelength=4.2, labelspacing=0.8, title="Outcome", title_fontsize=8.5, alignment="left")
        color_ax = fig.add_axes((0.585, 0.082, 0.37, 0.011))
        bar = fig.colorbar(colors, cax=color_ax, orientation="horizontal", ticks=style["colorbar_ticks"])
        bar.ax.xaxis.set_label_position("top")
        bar.set_label("Fraction above 2 °C in 2100 (%)", labelpad=4, fontsize=8)
        bar.ax.tick_params(length=2.5, width=0.65, pad=2, labelsize=7.5)
        bar.outline.set_visible(False)
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
    return fig



# The seven experiments, in the order of Table S3. The first three keep the colors that their
# welfare-focused outcome has in Figures 3 and 4.
_MOMA_EXPERIMENT_STYLES = (
    ("#B62430", "-"),
    ("#E0857B", (0, (4, 1.6))),
    ("#8A6D3B", (0, (6, 1.6, 1.5, 1.6))),
    ("#6A3D9A", "-"),
    ("#A97BC4", (0, (4, 1.6))),
    ("#00796B", "-"),
    ("#3FA99E", (0, (4, 1.6))),
)
_MOMA_EXPERIMENT_RC = {
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.bbox": "standard",
}


def _wrap_experiment(label):
    """Break a long experiment name over two lines."""
    return (label.replace(" in developing regions", "\nin developing regions")
            if label.startswith("Zero") else
            label.replace("zero time preference in", "zero time\npreference in"))


def plot_moma_experiment_temperature(years, medians, endpoint_members, experiment_labels):
    """Plot the temperature of one outcome per experiment, over time and in 2100.

    medians is (experiment, year) and endpoint_members is (experiment, member) in 2100.
    Rows of the lower panel run from the warmest to the coolest median. Boxes show the middle
    half of the members and whiskers the full range.
    """
    order = np.argsort(-np.median(endpoint_members, axis=-1), kind="stable")
    with plt.rc_context({**_MOMA_FIGURE_RC, **_MOMA_EXPERIMENT_RC}):
        fig = plt.figure(figsize=(7.2, 6.4))
        top = fig.add_axes((0.09, 0.575, 0.88, 0.39))
        boxes = fig.add_axes((0.37, 0.07, 0.53, 0.39))
        for index, (color, line) in enumerate(_MOMA_EXPERIMENT_STYLES):
            top.plot(years, medians[index], color=color, ls=line, lw=2.2,
                     label=experiment_labels[index], zorder=3 + index * 0.1)
        top.axhline(2, color="#222222", lw=0.7, zorder=0)
        top.text(years[0], 2.03, "2 °C", ha="left", va="bottom", fontsize=7.5)
        top.set_xlim(years[0] - 2, years[-1] + 2)
        top.set_ylim(1.22, 3.02)
        top.set_xticks([2025, 2050, 2075, 2100])
        top.set_ylabel("Global temperature (°C)")
        top.set_title("Median over time", loc="left")
        top.legend(loc="upper left", ncols=2, fontsize=7, handlelength=2.6, columnspacing=1.2,
                   labelspacing=0.45, borderaxespad=0.3)
        for row, index in enumerate(order):
            color = _MOMA_EXPERIMENT_STYLES[index][0]
            boxes.boxplot(
                endpoint_members[index], positions=[row], orientation="horizontal", widths=0.62,
                whis=(0, 100), patch_artist=True,
                boxprops={"facecolor": to_rgba(color, 0.55), "edgecolor": color, "linewidth": 1.2},
                medianprops={"color": "#111111", "linewidth": 1.8},
                whiskerprops={"color": color, "linewidth": 1.2},
                capprops={"color": color, "linewidth": 1.2},
            )
            boxes.text(1.015, row, f"{100 * (endpoint_members[index] > 2).mean():.0f}%",
                       transform=boxes.get_yaxis_transform(), va="center", fontsize=8)
        boxes.text(1.015, -0.85, "Above 2 °C", transform=boxes.get_yaxis_transform(),
                   va="center", fontsize=8)
        boxes.axvline(2, color="#222222", lw=0.7, zorder=0)
        boxes.set_yticks(range(len(order)), [_wrap_experiment(experiment_labels[i]) for i in order])
        boxes.set_ylim(len(order) - 0.45, -0.55)
        for tick, index in zip(boxes.get_yticklabels(), order):
            rgb = matplotlib.colors.to_rgb(_MOMA_EXPERIMENT_STYLES[index][0])
            tick.set_color(tuple(0.75 * np.array(rgb)))
        boxes.tick_params(axis="y", length=0)
        boxes.spines["left"].set_visible(False)
        boxes.set_xlabel("Global temperature in 2100 (°C)")
        fig.text(0.02, 0.485, "Temperature uncertainty in 2100", fontsize=9)
    return fig


def plot_moma_experiment_emissions(years, medians, no_mitigation, regions, experiment_labels):
    """Plot regional CO₂ emissions of one outcome per experiment.

    medians is (experiment, region, year) and no_mitigation is (region, year).
    """
    with plt.rc_context({**_MOMA_FIGURE_RC, **_MOMA_EXPERIMENT_RC}):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8))
        fig.subplots_adjust(left=0.07, right=0.985, bottom=0.07, top=0.94, wspace=0.24, hspace=0.34)
        for r, (region, ax) in enumerate(zip(regions, axes.flat)):
            ax.plot(years, no_mitigation[r], color="black", lw=2.0, ls=(0, (0.05, 2.0)),
                    dash_capstyle="round", label="SSP2 baseline emissions")
            for index, (color, line) in enumerate(_MOMA_EXPERIMENT_STYLES):
                ax.plot(years, medians[index, r], color=color, ls=line, lw=2.0,
                        label=_wrap_experiment(experiment_labels[index]), zorder=3 + index * 0.1)
            top = max(no_mitigation[r].max(), medians[:, r].max())
            ax.set_ylim(-0.035 * top, 1.08 * top)
            ax.set_xlim(years[0] - 2, years[-1] + 2)
            ax.set_xticks([2025, 2050, 2075, 2100])
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.set_title(region, loc="left")
        axes[1, 2].axis("off")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        axes[1, 2].legend(handles, labels, loc="center left", bbox_to_anchor=(-0.17, 0.5),
                          fontsize=7.2, handlelength=2.6, labelspacing=0.55, borderaxespad=0)
        fig.supylabel("CO₂ emissions (GtCO₂ per year)", x=0.006, fontsize=8.5)
    return fig


def _draw_who_pays_bars(ax, height, width, share, order):
    """Draw the variable-width spending bars of one outcome, labelled with world spending shares."""
    left = 0.0
    for position, i in enumerate(order):
        h, w, color = height[i], width[i], _MOMA_REGION_COLORS[i]
        ax.bar(left, h, w, align="edge", color=color, edgecolor="white", linewidth=0.8)
        text = f"{share[i]:.0f}%" if share[i] >= 1 else "<1%"
        dark = tuple(0.6 * np.array(matplotlib.colors.to_rgb(color)))
        if w > 12 and h > 0.75:
            light = np.dot(matplotlib.colors.to_rgb(color), (0.299, 0.587, 0.114)) < 0.55
            ax.text(left + w / 2, 0.1, text, ha="center", va="bottom", fontsize=8,
                    color="white" if light else "black")
        elif w > 12:
            ax.text(left + w / 2, h + 0.08, text, ha="center", va="bottom", fontsize=8, color=dark)
        else:
            # A label over a narrow bar must clear a taller neighbour.
            beside = [height[order[q]] for q in (position - 1, position + 1) if 0 <= q < len(order)]
            y = max([h] + beside) + 0.1 if max(beside) > h else h + 0.08
            if y > h + 0.3:
                ax.plot([left + w / 2] * 2, [h + 0.04, y - 0.03], color=dark, lw=0.6)
            last = position == len(order) - 1
            ax.text(100 if last else left + w / 2, y, text, ha="right" if last else "center",
                    va="bottom", fontsize=8, color=dark)
        left += w


def plot_moma_experiment_who_pays(abatement, gross_output, regions, experiment_labels, order=None,
                                  height_top=None):
    """Show who pays in one outcome per experiment, as variable-width bars.

    ``abatement`` and ``gross_output`` have shape (experiment, region, member) and are
    already summed over the years. Bar height is abatement spending as % of the region's
    own gross output, width is its share of world gross output and area is what it pays.
    The number on each bar is the share of the world's spending. All panels order the
    regions by their bar height in the first experiment, unless ``order`` (region indices) is given.
    ``height_top`` sets the upper limit of the vertical axis.
    """
    height = 100 * (abatement / gross_output).mean(axis=-1)
    width = 100 * (gross_output / gross_output.sum(axis=1, keepdims=True)).mean(axis=-1)
    share = 100 * (abatement / abatement.sum(axis=1, keepdims=True)).mean(axis=-1)
    world = 100 * (abatement.sum(axis=1) / gross_output.sum(axis=1)).mean(axis=-1)
    if order is None:
        order = np.argsort(-height[0], kind="stable")
    if height_top is None:
        height_top = max(4.0, height.max() + 0.8)
    size = (7.2, 9.0)

    with plt.rc_context({**_MOMA_FIGURE_RC, **_MOMA_EXPERIMENT_RC}):
        fig = plt.figure(figsize=size)

        def place(x, y, text, **kwargs):
            fig.text(x / size[0], y / size[1], text, va="center", **kwargs)

        for panel, label in enumerate(experiment_labels):
            column, row = panel % 2, panel // 2
            x0, y0 = 0.72 + column * 3.5, size[1] - 1.93 - row * 2.15
            ax = fig.add_axes((x0 / size[0], y0 / size[1], 2.86 / size[0], 1.35 / size[1]))
            spending = f"World spends {world[panel]:.1f}% of gross output"
            if label.startswith("Lower-income"):
                place(x0 - 0.27, y0 + 1.80, "Lower-income priority and zero time", fontsize=9, fontweight="bold")
                place(x0 - 0.27, y0 + 1.63, "preference in developing regions", fontsize=9, fontweight="bold")
                place(x0 - 0.27, y0 + 1.45, spending, fontsize=8)
            else:
                place(x0 - 0.27, y0 + 1.69, label, fontsize=9, fontweight="bold")
                place(x0 - 0.27, y0 + 1.48, spending, fontsize=8)
            _draw_who_pays_bars(ax, height[panel], width[panel], share[panel], order)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, height_top)
            ax.set_yticks([0, 1, 2, 3] if height_top <= 4 else [0, 2, 4, 6])
            ax.set_xticks([0, 25, 50, 75, 100])
            # Label the lowest panel of each column.
            if panel >= len(experiment_labels) - 2:
                ax.set_xlabel("Share of world gross output (%)", labelpad=2)
        place(0.14, size[1] / 2, "Abatement spending (% of own gross output)", ha="center", rotation=90,
              fontsize=8.5)
        handles = [mpatches.Patch(color=_MOMA_REGION_COLORS[i], label=regions[i]) for i in order]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(4.22 / size[0], 2.25 / size[1]),
                   frameon=False, fontsize=8, title="Region", title_fontsize=8.5, alignment="left",
                   borderaxespad=0)
        place(4.25, 0.7, "Height: spending, % of own gross output\nWidth: share of world gross output\n"
              "Area: amount spent\nNumber: share of world spending", fontsize=8, linespacing=1.5)
    return fig


def plot_moma_experiment_who_pays_welfare(abatement, gross_output, welfare, fraction, regions, experiment_labels,
                                          panels, outcome_name, order, height_top):
    """Who pays in one outcome per experiment, with each region's welfare below.

    ``abatement`` and ``gross_output`` are as in ``plot_moma_experiment_who_pays``.
    ``welfare`` has shape (experiment, region): the % difference between this outcome and
    the welfare-focused outcome of the same experiment. ``fraction`` has shape
    (experiment, 2): the fraction of ensemble members exceeding 2 °C in this outcome and
    in the welfare-focused one. ``panels`` lists up to four experiments to draw, so that
    seven experiments fill two figures. ``outcome_name`` names this outcome in the headers.
    """
    height = 100 * (abatement / gross_output).mean(axis=-1)
    width = 100 * (gross_output / gross_output.sum(axis=1, keepdims=True)).mean(axis=-1)
    share = 100 * (abatement / abatement.sum(axis=1, keepdims=True)).mean(axis=-1)
    world = 100 * (abatement.sum(axis=1) / gross_output.sum(axis=1)).mean(axis=-1)
    limit = np.ceil(np.abs(welfare).max()) + 0.7
    size, row_height = (7.2, 8.55), 4.02

    with plt.rc_context({**_MOMA_FIGURE_RC, **_MOMA_EXPERIMENT_RC}):
        fig = plt.figure(figsize=size)

        def place(x, y, text, **kwargs):
            fig.text(x / size[0], y / size[1], text, va="center", **kwargs)

        def add_axes(x, y, axes_height):
            return fig.add_axes((x / size[0], y / size[1], 2.86 / size[0], axes_height / size[1]))

        for slot, panel in enumerate(panels):
            label = experiment_labels[panel]
            column, row = slot % 2, slot // 2
            x0, head = 0.72 + column * 3.5, size[1] - 0.35 - row * row_height
            if label.startswith("Lower-income"):
                place(x0 - 0.27, head - 0.07, "Lower-income priority and zero time", fontsize=9, fontweight="bold")
                place(x0 - 0.27, head - 0.23, "preference in developing regions", fontsize=9, fontweight="bold")
            else:
                place(x0 - 0.27, head - 0.23, label, fontsize=9, fontweight="bold")
            place(x0 - 0.27, head - 0.41, f"World spends {world[panel]:.1f}% of gross output", fontsize=8)
            place(x0 - 0.27, head - 0.56, "Fraction of ensemble members exceeding 2 °C", fontsize=8)
            place(x0 - 0.27, head - 0.71, f"{100 * fraction[panel, 0]:.0f}% {outcome_name}, "
                  f"{100 * fraction[panel, 1]:.0f}% welfare-focused", fontsize=8)
            spending, gain = add_axes(x0, head - 2.15, 1.3), add_axes(x0, head - 3.72, 1.1)
            place(x0 - 0.27, head - 2.45, "Regional welfare", fontsize=8.5, fontweight="bold")

            _draw_who_pays_bars(spending, height[panel], width[panel], share[panel], order)
            left = 0.0
            for position, i in enumerate(order):
                value, w = welfare[panel, i], width[panel, i]
                gain.bar(left, value, w, align="edge", color=_MOMA_REGION_COLORS[i], edgecolor="white",
                         linewidth=0.8)
                text = "0.0%" if abs(value) < 0.05 else f"{value:+.1f}%".replace("-", "−")
                x, ha = left + w / 2, "center"
                if w < 12 and position == 0:
                    x, ha = left + 0.3, "left"
                if w < 12 and position == len(order) - 1:
                    x, ha = 100, "right"
                gain.text(x, value + (0.12 if value >= 0 else -0.12), text, ha=ha,
                          va="bottom" if value >= 0 else "top", fontsize=8)
                left += w

            spending.set_ylim(0, height_top)
            spending.set_yticks([0, 2, 4, 6])
            spending.tick_params(labelbottom=False)
            gain.axhline(0, color="black", linewidth=0.8)
            gain.set_ylim(-limit, limit)
            gain.set_yticks([-4, -2, 0, 2, 4])
            for ax in (spending, gain):
                ax.set_xlim(0, 100)
                ax.set_xticks([0, 25, 50, 75, 100])
            if column == 0:
                spending.set_ylabel("Abatement spending\n(% of own gross output)", fontsize=7.5, labelpad=2)
                gain.set_ylabel("Welfare difference (%)", fontsize=7.5, labelpad=2)
            # Label the lowest panel of each column.
            if slot >= len(panels) - 2:
                gain.set_xlabel("Share of world gross output (%)", labelpad=2)
        handles = [mpatches.Patch(color=_MOMA_REGION_COLORS[i], label=regions[i]) for i in order]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08 / size[0], (size[1] - 0.03) / size[1]),
                   ncols=len(order), frameon=False, fontsize=8, handlelength=1.0, handletextpad=0.4,
                   columnspacing=1.0, borderaxespad=0, borderpad=0)
    return fig


def plot_moma_experiment_burden_stack(years, abatement, damages, gross_output, regions, experiment_labels,
                                      top=None, bottom=None):
    """Stack abatement spending above zero and damages below, one panel per experiment.

    The three arrays have shape (experiment, region, year). Shares are % of the world gross
    output of the same experiment and year, as in ``plot_moma_burden_stack``. ``top`` and ``bottom``
    set how far the axis reaches above and below zero.
    """
    world = gross_output.sum(axis=1, keepdims=True)
    spent, left = 100 * abatement / world, 100 * damages / world
    top = spent.sum(axis=1).max() + 0.6 if top is None else top
    bottom = left.sum(axis=1).max() + 0.6 if bottom is None else bottom
    size = (7.2, 9.0)
    with plt.rc_context({**_MOMA_FIGURE_RC, **_MOMA_EXPERIMENT_RC}):
        fig = plt.figure(figsize=size)
        for panel, label in enumerate(experiment_labels):
            column, row = panel % 2, panel // 2
            ax = fig.add_axes(((0.62 + column * 3.35) / size[0], (size[1] - 2.02 - row * 2.17) / size[1],
                               3.02 / size[0], 1.68 / size[1]))
            ax.stackplot(years, spent[panel], colors=_MOMA_REGION_COLORS, linewidth=0)
            ax.stackplot(years, -left[panel], colors=_MOMA_REGION_COLORS, linewidth=0)
            ax.axhline(0, color="white", lw=1.2)
            ax.axvline(2100, color="#444444", lw=0.6, ls=":")
            ax.set_xlim(years[0], years[-1])
            ax.set_ylim(-bottom, top)
            ax.set_xticks([years[0], 2100, years[-1]])
            for tick, side in zip(ax.get_xticklabels(), ("left", "center", "right")):
                tick.set_horizontalalignment(side)
            ticks = np.arange(-2 * int(bottom // 2), 2 * int(top // 2) + 1, 2)
            ax.set_yticks(ticks, [str(abs(tick)) for tick in ticks])
            title = (label.replace("zero time preference in", "zero time\npreference in")
                     if label.startswith("Lower-income") else label)
            ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=4)
            if panel == 0:
                ax.text(years[-1] - 4, top - 0.25, "Spent on abatement ↑", ha="right", va="top", fontsize=7.5)
                ax.text(years[0] + 4, -bottom + 0.25, "Damages ↓", ha="left", va="bottom", fontsize=7.5)
        fig.text(0.14 / size[0], 0.5, "% of world gross output", rotation=90, va="center", ha="center",
                 fontsize=8.5)
        handles = [mpatches.Patch(color=color, label=name) for color, name in zip(_MOMA_REGION_COLORS, regions)]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(4.0 / size[0], 2.05 / size[1]),
                   frameon=False, fontsize=8, title="Region", title_fontsize=8.5, alignment="left",
                   borderaxespad=0)
    return fig


def plot_moma_experiment_deciles(years, abatement, damages, regions, experiment_labels, top=None, bottom=None):
    """Losses of the poorest, middle and richest income groups, one row per experiment.

    abatement and damages have shape (experiment, region, year, group), as returned by
    ``moma_decile_burden``. Drawn as ``plot_moma_decile_burden``, with regions in columns. ``top`` and ``bottom`` set how far
    the axis reaches above and below zero.
    """
    names = ("Poorest decile (outer edge)", "Middle, 2nd to 9th deciles (dashed edge)",
             "Richest decile (inner edge)")
    strength, styles = (0.28, 0.62, 1.0), ("-", "--", "-")
    top = np.ceil(abatement.max()) + 1 if top is None else top
    bottom = np.ceil(damages.max()) + 0.5 if bottom is None else bottom
    size, width, height, left = (7.2, 9.3), 1.19, 0.88, 0.55
    with plt.rc_context({**_MOMA_FIGURE_RC, **_MOMA_EXPERIMENT_RC}):
        fig = plt.figure(figsize=size)
        for e, label in enumerate(experiment_labels):
            row_top = size[1] - 0.34 - e * 1.2
            fig.text((left - 0.02) / size[0], (row_top - 0.09) / size[1], label, fontsize=8.5,
                     fontweight="bold", va="center")
            for r, color in enumerate(_MOMA_REGION_COLORS):
                x = left + r * 1.32
                ax = fig.add_axes((x / size[0], (row_top - 0.2 - height) / size[1], width / size[0],
                                   height / size[1]))
                base = np.array(matplotlib.colors.to_rgb(color))
                for values, sign in ((abatement[e, r], 1), (damages[e, r], -1)):
                    for g in range(3):
                        ax.fill_between(years, 0, sign * values[:, g], color=1 - strength[g] * (1 - base), lw=0)
                    for g in range(3):
                        ax.plot(years, sign * values[:, g], color=0.55 * base, lw=0.5, ls=styles[g])
                ax.axhline(0, color="white", lw=1.0)
                ax.axvline(2100, color="#444444", lw=0.6, ls=":")
                ax.set_xlim(years[0], years[-1])
                ax.set_ylim(-bottom, top)
                upper = 10 if top > 10 else 5
                ax.set_yticks([-10, 0, upper], ["10", "0", str(upper)] if r == 0 else [])
                last_row = e == len(experiment_labels) - 1
                ax.set_xticks([2100, 2200, 2300], ["2100", "2200", "2300"] if last_row else [])
                if last_row:
                    ax.get_xticklabels()[-1].set_horizontalalignment("right")
                if e == 0:
                    fig.text((x + width / 2) / size[0], (size[1] - 0.13) / size[1], regions[r], fontsize=8.5,
                             ha="center", va="center", color=tuple(0.65 * base))
                if e == 0 and r == 0:
                    ax.text(years[-1] - 4, top - 0.4, "Abatement ↑", ha="right", va="top", fontsize=7.5)
                    ax.text(years[0] + 4, -bottom + 0.4, "Damages ↓", ha="left", va="bottom", fontsize=7.5)
        fig.text(0.12 / size[0], 0.5, "% of the group's own consumption before abatement and damages",
                 rotation=90, va="center", ha="center", fontsize=8.5)
        handles = [mpatches.Patch(facecolor=str(1 - 0.7 * strength[g]), edgecolor="black", ls=styles[g],
                                  lw=0.6, label=names[g]) for g in range(3)]
        fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, fontsize=7.5,
                   handlelength=1.6, columnspacing=1.2)
    return fig

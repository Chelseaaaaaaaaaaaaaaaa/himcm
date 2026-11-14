"""Regenerate all six figures from the November 11 HiMCM Question 4 revision.

Requires NumPy, pandas, and Matplotlib. The original exports used NumPy
2.0.2, pandas 2.3.3, and Matplotlib 3.9.4.

From the project root, run
    python3 outputs/q4_revision_graphs.py

To use a separate copy of the revision results, run
    python3 q4_revision_graphs.py --results-dir /path/to/results/revision \
        --output-dir /path/to/graphs

This file contains the plotting and styling code. It reads the saved model
CSVs and writes 450-dpi PNG and vector SVG figures. The renderers come from
the dated snapshot's q4_revision.py, sensitivity_figures.py, figure_style.py,
and refresh_figures.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


DEFAULT_RESULTS_DIR = (
    Path(__file__).resolve().parent.parent / "himcm" / "versions" / "2026-11-11"
    / "results" / "revision"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "q4_revision_graphs"

# Planning assumptions and zone order from the November 11 snapshot.
ENERGY_CAP_KWH = {
    "abu_dhabi_amphitheatre": 2200.0,
    "miami_station": 4500.0,
}
VENUES = {
    "abu_dhabi_amphitheatre": "Abu Dhabi amphitheatre",
    "miami_station": "Miami station",
}
ZONE_ORDER = {
    "abu_dhabi_amphitheatre": ["audience", "queue", "perimeter"],
    "miami_station": ["central waiting", "boarding edge", "entrance", "exit"],
}
MATCHED_SERVICE_FLOORS_PCT = (50, 75, 90, 100)
MATCHED_ATTAINMENT_FLOORS_PCT = (0, 5, 10)
EPS = 1e-9


COLORS = {
    'A': '#247BA0', 'B': '#159D8B', 'C': '#E59B35', 'Off': '#98A5AF',
    'ink': '#203442', 'muted': '#667987', 'grid': '#E4EBEF',
    'unknown': '#8B78A8', 'warning': '#C45B47', 'paper': '#FFFFFF',
    'pale': '#F3F6F8',
}


def apply_style():
    """Apply a restrained scientific style, suitable for page-width panels."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.5,
        'text.color': COLORS['ink'], 'axes.labelcolor': COLORS['ink'],
        'axes.titlecolor': COLORS['ink'], 'axes.titlesize': 10.5,
        'axes.titleweight': 'semibold', 'axes.titlepad': 11,
        'axes.labelsize': 9.5, 'axes.labelpad': 7,
        'axes.edgecolor': '#B8C5CD', 'axes.linewidth': .7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.facecolor': 'white', 'axes.axisbelow': True,
        'axes.formatter.useoffset': False,
        'xtick.color': COLORS['muted'], 'ytick.color': COLORS['muted'],
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'xtick.major.width': .65, 'ytick.major.width': .65,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'grid.color': COLORS['grid'], 'grid.linewidth': .65,
        'grid.alpha': 1., 'grid.linestyle': '-',
        'lines.linewidth': 1.65, 'lines.markersize': 4.5,
        'patch.linewidth': .6,
        'legend.fontsize': 8.2, 'legend.frameon': False,
        'legend.handlelength': 1.8, 'legend.handletextpad': .6,
        'legend.labelspacing': .45, 'legend.columnspacing': 1.5,
        'figure.facecolor': 'white', 'figure.dpi': 120,
        'figure.titlesize': 15, 'figure.titleweight': 'semibold',
        'savefig.facecolor': 'white', 'savefig.edgecolor': 'white',
        'savefig.dpi': 450, 'savefig.pad_inches': .12,
        'svg.fonttype': 'path', 'svg.hashsalt': 'himcm-competition-figures-v1',
        'pdf.fonttype': 42,
        'axes.prop_cycle': matplotlib.cycler(color=[COLORS[k] for k in ('A', 'B', 'C', 'unknown', 'warning')]),
    })


def style_axes(ax, grid='y'):
    """Style conventional axes. Heatmaps can hide their own spines and ticks."""
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#B8C5CD')
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid in ('x', 'y', 'both'):
        ax.grid(axis=grid, color=COLORS['grid'], linewidth=.65)
    ax.tick_params(which='both', top=False, right=False)
    return ax


def panel_label(ax, letter, title):
    ax.set_title(f'({letter})  {title}', loc='left', color=COLORS['ink'],
                 fontsize=10.5, fontweight='semibold', pad=11)


def finish_figure(fig, title, subtitle=None):
    """Add a common header; the caller controls subplot margins and legends.

    The main title is at y=.985. The subtitle follows 25 typographic points
    below it, independent of the figure height. Callers should reserve axes
    above at most .86 when supplying a subtitle, or .90
    without one. Footer notes and figure-level legends are caller-owned.
    """
    fig.suptitle(title, x=.06, y=.985, ha='left', va='top',
                 fontsize=15, fontweight='semibold', color=COLORS['ink'])
    if subtitle:
        subtitle_y = .985 - 25.0 / (72.0 * fig.get_figheight())
        fig.text(.06, subtitle_y, subtitle, ha='left', va='top',
                 fontsize=9, color=COLORS['muted'])


def save_figure(fig, path):
    """Save a 450-dpi PNG and a vector SVG under stable names."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix('')
    # Geometry is identical in raster and vector exports. Embed no changing
    # creation date so an unchanged rerun has a stable export hash.
    fig.savefig(stem.with_suffix('.png'), dpi=450, bbox_inches='tight',
                metadata={'Software': 'HiMCM shared figure design'})
    fig.savefig(stem.with_suffix('.svg'), bbox_inches='tight',
                metadata={'Date': None, 'Creator': 'HiMCM shared figure design'})
    svg_path = stem.with_suffix('.svg')
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')


def _bool_values(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    values = series.astype(str).str.lower().map({"true": True, "false": False})
    if values.isna().any():
        raise ValueError(f"Invalid boolean values in {series.name!r}.")
    return values.to_numpy(dtype=bool)


def _hot_data_from_results(
    zones: pd.DataFrame, hot_table: pd.DataFrame, policies: pd.DataFrame,
) -> dict:
    """Rebuild the plotting view from the saved replay ledger.

    Saved ledgers contain active hot-window rows rather than the entire
    season. That is exactly the subset the schedule plot displays. Every
    policy frame is explicitly aligned before applying the shared support.
    """
    hot_data = {}
    for (venue_id, scenario_id), rows in zones.groupby(
            ["venue_id", "scenario_id"], sort=False):
        if venue_id not in ZONE_ORDER:
            raise ValueError(f"Unknown replay venue: {venue_id}.")
        zone_order = {zone: index for index, zone in enumerate(ZONE_ORDER[venue_id])}
        rows = rows.copy()
        # Parse each group separately to preserve its local operating hours.
        rows["timestamp_local"] = pd.to_datetime(rows["timestamp_local"])
        rows["_zone_order"] = rows["zone_id"].map(zone_order)
        if rows["_zone_order"].isna().any():
            raise ValueError(f"Unexpected zone in {venue_id}/{scenario_id}.")
        frames = {}
        reference_keys = None
        common_support = None
        for policy_id, frame in rows.groupby("policy_id", sort=False):
            frame = frame.sort_values(["timestamp_local", "_zone_order"],
                                      kind="stable").drop(columns="_zone_order")
            frame = frame.reset_index(drop=True)
            keys = pd.MultiIndex.from_frame(frame[["timestamp_local", "zone_id"]])
            if keys.has_duplicates:
                raise ValueError(f"Duplicate replay rows for {venue_id}/{scenario_id}/{policy_id}.")
            support = _bool_values(frame["hot_common_support"])
            if reference_keys is None:
                reference_keys, common_support = keys, support
            elif not reference_keys.equals(keys) or not np.array_equal(common_support, support):
                raise ValueError(f"Replay policies are not aligned for {venue_id}/{scenario_id}.")
            for column in ("active", "on"):
                frame[column] = _bool_values(frame[column])
            frames[policy_id] = frame

        venue_policies = policies.loc[policies.venue_id.eq(venue_id)]

        def matching_policy(schedule: str) -> dict:
            match = venue_policies.loc[venue_policies.deployment_key.eq("A:65%")
                                       & venue_policies.schedule.eq(schedule)]
            if len(match) != 1 or match.iloc[0].policy_id not in frames:
                raise ValueError(f"Missing unique A:65% {schedule} replay policy for {venue_id}.")
            return match.iloc[0].to_dict()

        summary = hot_table.loc[hot_table.venue_id.eq(venue_id)
                                & hot_table.scenario_id.eq(scenario_id)]
        if summary.empty:
            raise ValueError(f"Missing replay summary for {venue_id}/{scenario_id}.")
        start = pd.Timestamp(summary.hot_window_start.iloc[0]).date()
        end = pd.Timestamp(summary.hot_window_end.iloc[0]).date()
        hot_dates = list(pd.date_range(start, end, freq="D").date)
        hot_data.setdefault(venue_id, {})[scenario_id] = {
            "frames": frames,
            "hot_dates": hot_dates,
            "support": common_support,
            "schedule_policy": matching_policy("busy50"),
            "full_policy": matching_policy("full"),
        }
    return hot_data


def plot_policy_tradeoff(
    policy_table: pd.DataFrame, matched_requirements: pd.DataFrame, figures_dir: Path,
) -> None:
    """Present policy choice and matched diagnostics on a shared print style."""
    apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    venues = list(policy_table.venue_id.drop_duplicates())
    fig, axes = plt.subplots(2, len(venues), figsize=(12.8, 8.8),
                             gridspec_kw={"height_ratios": [2.75, 1.45]}, squeeze=False)
    fig.subplots_adjust(left=.115, right=.975, top=.845, bottom=.15, wspace=.34, hspace=.73)
    for column, venue_id in enumerate(venues):
        ax = axes[0, column]
        group = policy_table.loc[policy_table.venue_id.eq(venue_id)]
        infeasible, eligible = group.loc[~group.eligible], group.loc[group.eligible]
        ax.scatter(infeasible.energy_kwh / 1000., infeasible.service_person_c_h / 1000.,
                   s=26, color="#C9D3DA", edgecolor="white", linewidth=.4, zorder=2)
        if not eligible.empty:
            ax.scatter(eligible.energy_kwh / 1000., eligible.service_person_c_h / 1000.,
                       s=44, color=COLORS["B"], edgecolor="white", linewidth=.65, zorder=3)
            front = eligible.loc[eligible.pareto]
            ax.scatter(front.energy_kwh / 1000., front.service_person_c_h / 1000.,
                       marker="D", s=76, facecolors="none", edgecolors=COLORS["warning"],
                       linewidth=1.15, zorder=4)
            selected = eligible.loc[eligible.recommended]
            if not selected.empty:
                ax.scatter(selected.energy_kwh / 1000., selected.service_person_c_h / 1000.,
                           marker="*", s=220, c=COLORS["C"], edgecolor=COLORS["ink"],
                           linewidth=.6, zorder=6)
                chosen = selected.iloc[0]
                ax.annotate(f"{chosen.policy_id} · {chosen.effective_coverage:.0%} coverage",
                            xy=(chosen.energy_kwh / 1000., chosen.service_person_c_h / 1000.),
                            xytext=(25, 18), textcoords="offset points", fontsize=8.2,
                            color=COLORS["ink"], va="bottom",
                            arrowprops={"arrowstyle": "-", "color": COLORS["muted"], "lw": .65},
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=7)
        cap = ENERGY_CAP_KWH[venue_id] / 1000.
        ax.axvline(cap, color=COLORS["warning"], linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
        ax.text(cap, .985, f"  {cap:g} MWh cap", transform=ax.get_xaxis_transform(),
                color=COLORS["warning"], fontsize=8, va="top", ha="left")
        panel_label(ax, chr(97 + column), VENUES.get(venue_id, venue_id.replace("_", " ").title()))
        ax.set(xlabel="Full-season electricity (MWh)",
               ylabel="Useful service (10³ person·°C·h)", ylim=(0, None))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=.06, y=.16)
        style_axes(ax, grid="both")
        if eligible.empty:
            ax.text(.97, .08, "No default-feasible policy", transform=ax.transAxes,
                    ha="right", va="bottom", color=COLORS["warning"], fontsize=8.5)

        panel = axes[1, column]
        req = matched_requirements.loc[
            matched_requirements.venue_id.eq(venue_id)
            & matched_requirements.window_type.eq("season")
            & matched_requirements.scenario_id.eq("season")]
        roles = ["off", "full", "occupied", "busy50"]
        role_names = {"off": "Off", "full": "Full-on", "occupied": "Occupied", "busy50": "Busy50"}
        combos = [(service_pct, attainment_pct)
                  for service_pct in MATCHED_SERVICE_FLOORS_PCT
                  for attainment_pct in MATCHED_ATTAINMENT_FLOORS_PCT]
        matrix = np.zeros((len(roles), len(combos)))
        role_labels = []
        for i, role in enumerate(roles):
            role_rows = req.loc[req.matched_role.eq(role)]
            role_labels.append(role_names[role] if role_rows.empty else
                               f"{role_names[role]} · {role_rows.iloc[0].energy_kwh:,.0f} kWh")
            for j, (service_pct, attainment_pct) in enumerate(combos):
                match = role_rows.loc[role_rows.service_floor_pct.eq(service_pct)
                                      & role_rows.attainment_floor_pct.eq(attainment_pct)]
                if not match.empty:
                    matrix[i, j] = float(bool(match.iloc[0].diagnostic_pass))
        panel.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=1,
                     cmap=matplotlib.colors.ListedColormap(["#EEF2F5", COLORS["B"]]))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                panel.text(j, i, "✓" if matrix[i, j] else "×", ha="center", va="center",
                           color="white" if matrix[i, j] else "#90A0AC", fontsize=9, weight="semibold")
        panel.set(yticks=np.arange(len(roles)), yticklabels=role_labels,
                  xticks=np.arange(len(combos)),
                  xticklabels=[str(attainment) for _, attainment in combos],
                  xlabel="Target-attainment floor (%)")
        panel.tick_params(axis="both", which="both", length=0, labelsize=8)
        panel.set_xticks(np.arange(-.5, len(combos), 1), minor=True)
        panel.set_yticks(np.arange(-.5, len(roles), 1), minor=True)
        panel.grid(which="minor", color="white", linewidth=1.25)
        for edge in np.arange(2.5, len(combos) - .5, 3):
            panel.axvline(edge, color="white", linewidth=4)
        for index, service in enumerate(MATCHED_SERVICE_FLOORS_PCT):
            panel.text(1 + 3 * index, 1.045, f"≥{service}% service", ha="center", va="bottom",
                       transform=panel.get_xaxis_transform(), fontsize=8, color=COLORS["muted"])
        for spine in panel.spines.values():
            spine.set_visible(False)
        panel.set_title(f"({chr(97 + len(venues) + column)})  Matched-policy requirement diagnostics",
                        loc="left", fontsize=9.5, pad=32)

    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor="#C9D3DA", markeredgecolor="white",
               markersize=6, label="Fails default constraints"),
        Line2D([], [], marker="o", color="none", markerfacecolor=COLORS["B"], markeredgecolor="white",
               markersize=6, label="Default-feasible"),
        Line2D([], [], marker="D", color="none", markerfacecolor="none", markeredgecolor=COLORS["warning"],
               markersize=6, label="Feasible Pareto set"),
        Line2D([], [], marker="*", color="none", markerfacecolor=COLORS["C"], markeredgecolor=COLORS["ink"],
               markersize=10, label="Selected policy"),
        Patch(facecolor=COLORS["B"], label="Diagnostic pass"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.54, .057), ncol=5, fontsize=8)
    finish_figure(fig, "Policy choice under resource constraints",
                  "Full-season policy comparison and matched service requirements")
    fig.text(.06, .028, "Diagnostic thresholds are planning assumptions. SET targets do not establish heat safety.",
             fontsize=8, color=COLORS["muted"])
    save_figure(fig, figures_dir / "q4_tradeoff.png")
    plt.close(fig)


def plot_energy_service_frontier(epsilon_table: pd.DataFrame, figures_dir: Path) -> None:
    """Plot the best service at each electricity cap with other limits held fixed."""
    apply_style()
    panels = list(epsilon_table.groupby("venue_id", sort=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(12.2, 4.8), squeeze=False)
    fig.subplots_adjust(left=.08, right=.975, top=.80, bottom=.22, wspace=.29)
    for index, (ax, (venue_id, rows)) in enumerate(zip(axes[0], panels)):
        default = rows.default_cap_kwh.iloc[0]
        feasible = rows.loc[rows.feasible].sort_values("energy_cap_kwh")
        before = feasible.loc[feasible.energy_cap_kwh.le(default)]
        after = feasible.loc[feasible.energy_cap_kwh.ge(default)]
        ax.step(before.energy_cap_kwh / 1000., before.service_person_c_h / 1000., where="post",
                color=COLORS["B"], lw=2.1, zorder=3)
        ax.step(after.energy_cap_kwh / 1000., after.service_person_c_h / 1000., where="post",
                color=COLORS["muted"], linestyle=(0, (4, 3)), lw=1.6, zorder=2)
        ax.axvline(default / 1000., color=COLORS["warning"], lw=1.1, ls=(0, (2, 3)))
        ax.text(default / 1000., .98, f"  {default / 1000.:g} MWh", fontsize=8,
                transform=ax.get_xaxis_transform(), va="top", color=COLORS["warning"])
        if not feasible.empty:
            jumps = feasible.loc[feasible.service_person_c_h.diff().fillna(1).gt(EPS)]
            jump_colors = np.where(jumps.energy_cap_kwh.le(default), COLORS["B"], COLORS["muted"])
            ax.scatter(jumps.energy_cap_kwh / 1000., jumps.service_person_c_h / 1000.,
                       color=jump_colors, edgecolor="white", linewidth=.55, s=29, zorder=4)
            first = feasible.energy_cap_kwh.iloc[0] / 1000.
            ax.axvspan(0, first, color="#F0F3F5", zorder=0)
            ax.text(first / 2., .48, "No feasible\npolicy", ha="center", va="center",
                    fontsize=8.2, color=COLORS["muted"], transform=ax.get_xaxis_transform())
            ax.set_xlim(0, 1.08 * max(default / 1000., jumps.energy_cap_kwh.max() / 1000.))
        else:
            ax.text(.5, .45, "No feasible policy at tested caps", ha="center", fontsize=9,
                    color=COLORS["muted"], transform=ax.transAxes)
        current = feasible.loc[feasible.energy_cap_kwh.eq(default)]
        if not current.empty:
            ax.scatter(current.energy_cap_kwh / 1000., current.service_person_c_h / 1000., marker="*",
                       s=190, color=COLORS["C"], edgecolor=COLORS["ink"], linewidth=.6, zorder=5)
        ax.set(xlabel="Full-season electricity cap (MWh)", ylabel="Best useful service (10³ person·°C·h)",
               ylim=(0, None))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.margins(y=.15)
        panel_label(ax, chr(97 + index), VENUES.get(venue_id, venue_id.replace("_", " ").title()))
        style_axes(ax, grid="both")
    handles = [Line2D([], [], color=COLORS["B"], lw=2, label="Within default cap"),
               Line2D([], [], color=COLORS["muted"], ls=(0, (4, 3)), label="Relaxed energy cap"),
               Line2D([], [], color=COLORS["warning"], ls=(0, (2, 3)), label="Default cap"),
               Line2D([], [], marker="*", color="none", markerfacecolor=COLORS["C"],
                      markeredgecolor=COLORS["ink"], markersize=10, label="Best at default cap")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .045), ncol=4)
    finish_figure(fig, "Energy–service frontier", "Maximum useful service as the energy limit changes; all other constraints fixed")
    save_figure(fig, Path(figures_dir) / "q4_pareto_curve.png")
    plt.close(fig)


def plot_schedule(hot_data: dict, figures_dir: Path) -> None:
    """Use venue columns and common visual encodings for the seven replays."""
    apply_style()
    names = {"base": "Baseline arrivals", "peak_17": "Arrival peak at 17:00",
             "peak_19": "Arrival peak at 19:00", "dwell_12min": "12-minute dwell",
             "heat_plus2": "+2°C at fixed humidity ratio"}
    venues = list(hot_data)
    n_rows = max(len(cases) for cases in hot_data.values())
    fig, axes = plt.subplots(n_rows, len(venues), figsize=(12.8, 2.0 * n_rows + 1.55), squeeze=False)
    fig.subplots_adjust(left=.12, right=.98, top=.81, bottom=.075, hspace=.96, wspace=.39)
    fig.text(.12, .89, "ABU DHABI AMPHITHEATRE", fontsize=10, color=COLORS["A"], weight="semibold")
    if len(venues) > 1:
        fig.text(.62, .89, "MIAMI STATION", fontsize=10, color=COLORS["A"], weight="semibold")
    panel_index = 0
    for column, venue_id in enumerate(venues):
        for row, (case_id, item) in enumerate(hot_data[venue_id].items()):
            ax = axes[row, column]
            dates = item["hot_dates"]
            policy = item["schedule_policy"]
            frame = item["frames"][policy["policy_id"]]
            full = item["frames"][item["full_policy"]["policy_id"]]
            in_window = pd.to_datetime(frame.timestamp_local).dt.date.isin(dates) & frame.active
            subset = frame.loc[in_window].copy()
            subset["matched_common_support"] = item["support"][in_window.to_numpy()]
            full_part = full.loc[in_window.to_numpy(), ["timestamp_local", "zone_id", "service_person_c_h"]].rename(
                columns={"service_person_c_h": "full_service_person_c_h"})
            subset = subset.merge(full_part, on=["timestamp_local", "zone_id"], how="left", validate="one_to_one")
            support = subset.matched_common_support.to_numpy(dtype=bool)
            subset["relative_full_service_gap_person_c_h"] = np.where(
                support, subset.full_service_person_c_h - subset.service_person_c_h, np.nan)
            subset["unknown"] = (~support) & subset.person_hours.gt(0)
            subset["unmet"] = support & (subset.person_hours - subset.target_met_person_hours).gt(1e-8)
            times = pd.DatetimeIndex(subset.timestamp_local.drop_duplicates())
            zones = ZONE_ORDER[venue_id]

            def matrix(field):
                return subset.pivot(index="zone_id", columns="timestamp_local", values=field).loc[zones, times]

            ax.imshow(matrix("on").to_numpy(dtype=int), aspect="auto", interpolation="nearest",
                      cmap=matplotlib.colors.ListedColormap(["#EDF2F5", COLORS["A"]]), vmin=0, vmax=1)
            for field, marker, color, size in [("unmet", ".", COLORS["C"], 17),
                                                ("unknown", "x", COLORS["unknown"], 17)]:
                iy, ix = np.where(matrix(field).to_numpy())
                ax.scatter(ix, iy, marker=marker, s=size, color=color, linewidths=.85, zorder=3)
            gap_matrix = matrix("relative_full_service_gap_person_c_h").to_numpy(dtype=float)
            iy, ix = np.where(gap_matrix > EPS)
            if len(ix):
                ax.scatter(ix, iy, marker="o", s=np.clip(14 + 3 * np.sqrt(gap_matrix[iy, ix]), 14, 70),
                           facecolors="none", edgecolors=COLORS["warning"], linewidths=.9, zorder=4)
            starts = [0] + [i for i in range(1, len(times)) if times[i].date() != times[i - 1].date()]
            ends = starts[1:] + [len(times)]
            middle = [(i + j - 1) / 2 for i, j in zip(starts, ends)]
            # Three date groups retain the actual local-hour span without 51 tiny tick labels.
            date_labels = [f"{times[i]:%b %d}\n{times[i]:%H}–{times[j - 1]:%H} h" for i, j in zip(starts, ends)]
            ax.set_xticks(middle, date_labels, fontsize=8)
            ax.set_yticks(np.arange(len(zones)), [zone.capitalize() for zone in zones], fontsize=8)
            ax.tick_params(axis="both", which="both", length=0, pad=5)
            for i in starts[1:]:
                ax.axvline(i - .5, color="white", linewidth=2.3)
            for edge in np.arange(.5, len(zones) - .5):
                ax.axhline(edge, color="white", linewidth=.7)
            for spine in ax.spines.values():
                spine.set_visible(False)
            gap_total = subset.loc[support, "relative_full_service_gap_person_c_h"].sum()
            ax.set_title(f"({chr(97 + panel_index)})  {names.get(case_id, case_id)}", loc="left", fontsize=9.5, pad=24)
            ax.text(0, 1.04, f"Service gap vs full-on: {gap_total:,.0f} person·°C·h", fontsize=8,
                    color=COLORS["muted"], transform=ax.transAxes, va="bottom")
            panel_index += 1
        for unused_row in range(len(hot_data[venue_id]), n_rows):
            axes[unused_row, column].axis("off")
    handles = [Patch(facecolor=COLORS["A"], label="Equipment on"),
               Patch(facecolor="#EDF2F5", edgecolor="#CAD5DC", label="Equipment off"),
               Line2D([], [], color=COLORS["C"], marker=".", linestyle="None", markersize=7,
                      label="Visitor time above target"),
               Line2D([], [], color=COLORS["unknown"], marker="x", linestyle="None", markersize=5,
                      label="Occupied time unevaluable"),
               Line2D([], [], color=COLORS["warning"], marker="o", markerfacecolor="none", linestyle="None",
                      markersize=7, label="Service loss vs full-on")]
    unused = [axes[row, col] for col, vid in enumerate(venues)
              for row in range(len(hot_data[vid]), n_rows)]
    if unused:
        key = unused[-1]
        key.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8.5, labelspacing=.7)
        key.text(0, -.30, "Circle area increases with the service gap.\nEach cell represents one local hour and one zone.",
                 transform=key.transAxes, fontsize=8, color=COLORS["muted"], va="bottom", linespacing=1.6)
    else:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .0), ncol=3)
    finish_figure(fig, "Hot-period operating schedule",
                  "Frozen Busy50 control replayed across occupancy and heat scenarios")
    fig.text(.06, .015, "Unevaluable exposure remains unknown; these replays do not establish heat safety.",
             fontsize=8, color=COLORS["muted"])
    save_figure(fig, Path(figures_dir) / "q4_schedule.png")
    plt.close(fig)


def plot_cost_sensitivity(table: pd.DataFrame, figures_dir: Path) -> None:
    """Show changes in the selected policy's cost under economic perturbations."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.6), sharex=True)
    fig.subplots_adjust(left=.15, right=.97, bottom=.20, top=.73, wspace=.38)
    parameters = [
        ('capital', 'Capital cost'),
        ('electricity_price', 'Electricity tariff'),
        ('water_price', 'Water price'),
        ('budget', 'Budget'),
    ]
    largest = 0
    for _, group in table.groupby('venue_id'):
        baseline = float(group.loc[group.scenario_id.eq('base'), 'season_cost_usd'].iloc[0])
        largest = max(largest, float(abs(group.season_cost_usd / baseline * 100 - 100).max()))
    limit = max(10, largest * 1.32)
    for letter, ax, (venue, title) in zip('ab', axes, VENUES.items()):
        group = table.loc[table.venue_id.eq(venue)].set_index('scenario_id')
        baseline = float(group.loc['base', 'season_cost_usd'])
        for y, (key, _) in enumerate(parameters):
            low, high = [
                100 * (float(group.loc[f'{key}_{factor}x', 'season_cost_usd']) / baseline - 1)
                for factor in ('0.75', '1.25')
            ]
            ax.hlines(y, min(low, high), max(low, high), color='#C1CDD4', lw=2, zorder=1)
            ax.scatter(low, y, s=41, marker='D', facecolors='white',
                       edgecolors=COLORS['B'], linewidths=1.25, zorder=3)
            ax.scatter(high, y, s=43, facecolors=COLORS['C'],
                       edgecolors='white', linewidths=.6, zorder=2)
            if abs(low - high) < .01:
                ax.annotate('0.0%', (low, y), xytext=(0, 9), textcoords='offset points',
                            ha='center', fontsize=8, color=COLORS['muted'])
            else:
                for value, direction in [(low, -1), (high, 1)]:
                    ax.annotate(f'{value:+.1f}%', (value, y), xytext=(0, -direction * 9),
                                textcoords='offset points', ha='center',
                                va='bottom' if direction < 0 else 'top',
                                fontsize=8.2, color=COLORS['ink'])
        ax.axvline(0, color=COLORS['muted'], lw=.8)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(3.55, -.62)
        ax.set_yticks(range(4), [label for _, label in parameters])
        ax.tick_params(axis='y', length=0, pad=7)
        ax.spines['left'].set_visible(False)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        style_axes(ax, 'x')
        panel_label(ax, letter, title)
        ax.text(0, -.19, f'Baseline first-season cost: ${baseline:,.0f}', transform=ax.transAxes,
                fontsize=8.3, color=COLORS['muted'])
    handles = [
        Line2D([], [], marker='D', mfc='white', mec=COLORS['B'], color='none', label='Assumption −25%'),
        Line2D([], [], marker='o', mfc=COLORS['C'], color='none', label='Assumption +25%'),
    ]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.145, .857), ncol=2)
    finish_figure(fig, 'Sensitivity of first-season cost',
                  'Re-evaluate the feasible catalogue under each economic assumption')
    fig.supxlabel('Change in selected-policy cost relative to the baseline', y=.061, fontsize=9.5)
    fig.text(.15, .012, 'All displayed economic cases retain P011; zero effects are preserved.',
             fontsize=8, color=COLORS['muted'])
    save_figure(fig, figures_dir / 'q4_cost_sensitivity.png')
    plt.close(fig)


def plot_preference_sensitivity(table: pd.DataFrame, figures_dir: Path) -> None:
    """Compare useful cooling and electricity across decision priorities."""
    apply_style()
    profiles = [
        ('balanced', 'Balanced'),
        ('comfort_priority', 'Comfort priority'),
        ('electricity_priority', 'Energy priority'),
        ('cost_priority', 'Cost priority'),
    ]
    metrics = [
        (-.16, 'service_person_c_h', COLORS['B']),
        (.16, 'energy_kwh', COLORS['A']),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.75), sharex=True)
    fig.subplots_adjust(left=.20, right=.97, bottom=.19, top=.73, wspace=.65)
    for letter, ax, (venue, title) in zip('ab', axes, VENUES.items()):
        group = table.loc[table.venue_id.eq(venue)].set_index('preference_profile')
        reference = group.loc['balanced']
        policy_labels = []
        for y, (key, label) in enumerate(profiles):
            row = group.loc[key]
            policy_labels.append(f"{label}\n{row.winner_policy_id}")
            for offset, column, color in metrics:
                value = float(row[column] / reference[column] * 100)
                ax.barh(y + offset, value, height=.26, color=color, zorder=2)
                ax.text(value + 2, y + offset, f'{value:.0f}%', va='center', fontsize=8, color=color)
        ax.axvline(100, color='#A7B7C1', lw=.8, ls='--', zorder=1)
        ax.set_yticks(range(4), policy_labels)
        ax.tick_params(axis='y', length=0, pad=8)
        ax.set_ylim(3.55, -.55)
        ax.set_xlim(0, 125)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines['left'].set_visible(False)
        style_axes(ax, 'x')
        panel_label(ax, letter, title)
        baseline = (
            f"Balanced: {reference.energy_kwh:,.0f} kWh · "
            f"{reference.service_person_c_h / 1000:.1f}k person·°C·h"
        )
        ax.text(0, -.19, baseline, transform=ax.transAxes, fontsize=8.1, color=COLORS['muted'])
    handles = [
        Patch(facecolor=COLORS['B'], label='Useful cooling'),
        Patch(facecolor=COLORS['A'], label='Electricity'),
    ]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.195, .855), ncol=2)
    finish_figure(fig, 'How decision priorities change the selected policy',
                  'Outcomes relative to the balanced choice in each venue')
    fig.supxlabel('Outcome relative to balanced choice (%)', y=.043, fontsize=9.5)
    save_figure(fig, figures_dir / 'q4_preference_sensitivity.png')
    plt.close(fig)


def plot_heat_sensitivity(table: pd.DataFrame, figures_dir: Path) -> None:
    """Show how an extra 2°C affects useful cooling and visitor exposure."""
    apply_style()
    scenarios = ['base', 'heat_plus2']
    scenario_labels = ['Baseline', '+2°C']
    table = table.loc[table.season_recommended & table.scenario_id.isin(scenarios)]
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.1), gridspec_kw={'height_ratios': [1.35, 1]})
    fig.subplots_adjust(left=.09, right=.97, bottom=.18, top=.81, hspace=.55, wspace=.25)
    maximum = float(table.window_mean_useful_drop_c.max()) * 1.25
    exposure = [
        ('window_target_met_person_hours', COLORS['B'], 'At comfort target'),
        ('window_unmet_target_person_hours', COLORS['C'], 'Above target'),
        ('window_unknown_person_hours', COLORS['unknown'], 'Unevaluable'),
    ]
    for column, (venue, title) in enumerate(VENUES.items()):
        group = table.loc[table.venue_id.eq(venue)].set_index('scenario_id').loc[scenarios]
        upper, lower = axes[:, column]
        values = group.window_mean_useful_drop_c.to_numpy(dtype=float)
        bars = upper.bar([0, 1], values, width=.48, color=[COLORS['A'], COLORS['C']], zorder=3)
        upper.bar_label(bars, labels=[f'{value:.2f}°C' for value in values],
                        padding=5, fontsize=9, fontweight='semibold', color=COLORS['ink'])
        upper.set_xticks([0, 1], scenario_labels)
        upper.set_ylim(0, maximum)
        upper.set_ylabel('Mean useful SET reduction (°C)' if column == 0 else '')
        upper.yaxis.set_major_locator(MaxNLocator(4))
        style_axes(upper)
        panel_label(upper, 'ab'[column], title)
        left = np.zeros(2)
        total_hours = group.window_total_person_hours.to_numpy(dtype=float)
        for field, color, label in exposure:
            percent = 100 * group[field].to_numpy(dtype=float) / total_hours
            lower.barh([0, 1], percent, left=left, height=.47, color=color, label=label)
            for y, (start, width) in enumerate(zip(left, percent)):
                if width >= 12:
                    lower.text(start + width / 2, y, f'{width:.0f}%', ha='center', va='center',
                               color=COLORS['ink'] if color == COLORS['C'] else 'white',
                               fontsize=8.5, fontweight='semibold')
            left += percent
        lower.set_yticks([0, 1], scenario_labels)
        lower.set_ylim(1.55, -.55)
        lower.set_xlim(0, 100)
        lower.set_xticks([0, 25, 50, 75, 100])
        lower.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        lower.tick_params(axis='y', length=0, pad=7)
        lower.set_xlabel('Share of all visitor time')
        lower.spines['left'].set_visible(False)
        style_axes(lower, 'x')
        panel_label(lower, 'cd'[column], 'Comfort evidence during the hot window')
    handles = [
        Patch(facecolor=COLORS['B'], label='At modeled target'),
        Patch(facecolor=COLORS['C'], label='Above target'),
        Patch(facecolor=COLORS['unknown'], label='Unevaluable'),
    ]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.08, .063), ncol=3)
    finish_figure(fig, 'Performance under an additional 2°C of heat',
                  'Same season-selected policy · fixed outdoor humidity ratio · matched evaluation support')
    fig.text(.09, .023, 'Scenario stress test, not a forecast. Unevaluable exposure is not counted as comfortable.',
             fontsize=8, color=COLORS['muted'])
    save_figure(fig, figures_dir / 'q4_heat_sensitivity.png')
    plt.close(fig)


def generate_graphs(results_dir: Path, output_dir: Path) -> None:
    """Read the revision results and export the six Question 4 figures."""
    policies = pd.read_csv(results_dir / "q4_policies.csv")
    requirements = pd.read_csv(results_dir / "q4_matched_requirements.csv")
    epsilon_sweep = pd.read_csv(results_dir / "q4_epsilon_sweep.csv")
    hot_replay = pd.read_csv(results_dir / "q4_hot_replay.csv")
    hot_zones = pd.read_csv(results_dir / "q4_hot_replay_zones.csv")
    costs = pd.read_csv(results_dir / "q4_cost_sensitivity.csv")
    preferences = pd.read_csv(results_dir / "q4_preference_sensitivity.csv")
    hot_data = _hot_data_from_results(hot_zones, hot_replay, policies)

    plot_policy_tradeoff(policies, requirements, output_dir)
    plot_energy_service_frontier(epsilon_sweep, output_dir)
    plot_schedule(hot_data, output_dir)
    plot_cost_sensitivity(costs, output_dir)
    plot_preference_sensitivity(preferences, output_dir)
    plot_heat_sensitivity(hot_replay, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
        help="Directory containing the saved November 11 Q4 result CSVs.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory for the PNG and SVG figures (default: q4_revision_graphs beside this script).",
    )
    args = parser.parse_args()

    try:
        generate_graphs(args.results_dir, args.output_dir)
    except FileNotFoundError as error:
        parser.error(f"{error}. Check --results-dir and --output-dir.")
    print(f"Saved six graphs as PNG and SVG in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

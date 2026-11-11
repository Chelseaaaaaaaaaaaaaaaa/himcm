"""Consistent, print-oriented design and deterministic figure exports.

This module affects presentation only. Plot data and model calculations remain
in their owning analyses. Every PNG has a vector SVG companion for the paper.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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
    """Style conventional axes; heatmaps may hide their own spines/ticks."""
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

    The main title is at y=.985; the subtitle follows 25 typographic points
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

"""Source data of every figure as workbooks: one .xlsx per figure, one sheet per panel, written to output/source_data/.

Figs 1-5 and Supplementary Figs 1, 2: from the tables of values that their scripts write (output/*_data.csv), so run those
scripts first. Extended Data Figs 1-6: the values drawn, read from each figure while its script saves it (every line and
point of every data panel, with the axis labels). Points drawn spread sideways are given at the x of their setting.

    python source_data.py
"""
import os
import pathlib
import runpy
import sys

import matplotlib
import numpy as np
import pandas as pd

FIGS = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else FIGS / 'output' / 'source_data'
OUT.mkdir(parents=True, exist_ok=True)


def write(book, sheets):
    with pd.ExcelWriter(OUT / book, engine='openpyxl') as xw:
        for name, df in sheets:
            df.to_excel(xw, sheet_name=name[:31], index=False)
    print(book, [n for n, _ in sheets])


# ------------------------------------------------------------------ main and supplementary figures
for n in range(1, 6):
    d = pd.read_csv(FIGS / 'output' / f'fig{n}_data.csv')
    sheets = []
    for panel, g in d.groupby('panel', sort=False):
        g = g.drop(columns='panel').dropna(axis=1, how='all')
        sheets.append((f'Fig. {n}{panel}', g))
    sheets.sort(key=lambda s: s[0])
    write(f'Source_Data_Fig{n}.xlsx', sheets)
for n in (1, 2):
    d = pd.read_csv(FIGS / 'output' / f'supplementary_fig{n}_data.csv')
    write(f'Source_Data_Supplementary_Fig{n}.xlsx', [(f'Supplementary Fig. {n}', d)])

# ------------------------------------------------------------------ Extended Data figures: values read from the drawing
sys.path.insert(0, str(FIGS))
import extended_data_common as edc  # noqa: E402

CAPTURED = {}
_save = edc.save


def letters(fig):
    out = []
    for t in fig.texts:
        s = t.get_text().strip()
        if len(s) == 1 and s.isalpha() and s.islower():
            x, y = t.get_position()
            out.append((s, x, y))
    return out


def panel_of(ax, marks):
    if not marks:
        return ''
    b = ax.get_position()
    best = min(marks, key=lambda m: (abs(m[1] - b.x0) + abs(m[2] - b.y1)) + (0 if (m[1] <= b.x0 + 0.05 and m[2] >= b.y1 - 0.05) else 1))
    return best[0]


def hexc(c):
    try:
        return matplotlib.colors.to_hex(c)
    except (ValueError, TypeError):
        return ''


def key_map(fig, ax):
    """Labels of the keys (legends) and of coloured direct labels, by style."""
    by_style, by_colour = {}, {}
    legends = list(fig.legends) + [a.get_legend() for a in fig.axes if a.get_legend() is not None]
    for lg in legends:
        for h, t in zip(lg.legend_handles, lg.get_texts()):
            lab = t.get_text()
            if isinstance(h, matplotlib.lines.Line2D):
                by_style[(hexc(h.get_color()), h.get_linestyle(), str(h.get_marker()), hexc(h.get_markerfacecolor()))] = lab
                by_style.setdefault((hexc(h.get_color()), h.get_linestyle(), str(h.get_marker())), lab)
                by_style.setdefault((hexc(h.get_color()), h.get_linestyle(), 'any'), lab)
                by_colour.setdefault(hexc(h.get_color()), lab)
                if str(h.get_marker()) not in ('None', '', ' '):
                    by_colour.setdefault(hexc(h.get_markerfacecolor()), lab)
            elif hasattr(h, 'get_facecolor'):
                fc = h.get_facecolor()
                c = hexc(fc[0] if np.ndim(fc) == 2 and len(fc) else fc)
                by_colour.setdefault(c, lab)
    for t in ax.texts:
        c = hexc(t.get_color())
        txt = ' '.join(t.get_text().split())
        if c not in ('#000000', '') and txt and (c not in by_colour or by_colour[c][:1].isdigit()) and not txt[:1].isdigit():
            by_colour[c] = txt
        elif c not in ('#000000', '') and txt:
            by_colour.setdefault(c, txt)
    return by_style, by_colour


def axes_title(ax):
    if ax.get_title():
        return ax.get_title()
    for t in ax.texts:
        if t.get_transform() == ax.transAxes and hexc(t.get_color()) == '#000000' and t.get_text().strip():
            return ' '.join(t.get_text().split())
    return ''


OVERRIDE = {  # series that the keys of the figures do not name, by (figure, panel) and colour (and marker face colour)
    ('extended_data_fig3', 'a'): {'#000000': 'Median of the layer', '#737373': 'Neurons'},
    ('extended_data_fig3', 'b'): {('#08519c', '#ffffff'): 'Noise off', ('#08519c', '#08519c'): 'Noise on'},
    ('extended_data_fig4', 'a'): {'#404040': 'Digital (ReLU), no noise'},
    ('extended_data_fig6', 'b'): {'#08519c': '40 µm mirror', '#4292c6': '10 µm mirror, 20 nm thick', '#8c8c8c': 'Least light at 295 K, 77 K and 4 K'},
}
CURRENT = {}


def axes_rows(ax, fig):
    rows = []
    ov = OVERRIDE.get((CURRENT.get('stem'), CURRENT.get('panel')), {})
    title = axes_title(ax)
    by_style, by_colour = key_map(fig, ax)
    styles = {':': 'dotted line', '--': 'dashed line', '-.': 'dash-dot line', '-': 'line'}
    for ln in ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if len(x) < 1 or not ln.get_visible():
            continue
        c, ls, mk = hexc(ln.get_color()), ln.get_linestyle(), str(ln.get_marker())
        mfc = hexc(ln.get_markerfacecolor())
        lab = ln.get_label()
        if lab.startswith('_'):
            lab = (ov.get((c, mfc)) or ov.get(c) or by_style.get((c, ls, mk, mfc)) or by_style.get((c, ls, mk))
                   or by_style.get((c, ls, 'any')) or by_colour.get(c) or styles.get(ls, 'line'))
        for xi, yi in zip(x, y):
            rows.append(dict(plot=title, series=lab, kind='line' if len(x) > 1 else 'point', x=xi, y=yi))
    for col in ax.collections:
        if not isinstance(col, matplotlib.collections.PathCollection):
            continue
        off = np.asarray(col.get_offsets(), float)
        if off.size == 0:
            continue
        fc = col.get_facecolor()
        c = hexc(fc[0]) if len(fc) else ''
        lab = col.get_label()
        if lab.startswith('_'):
            base = ov.get(c) or by_colour.get(c)
            lab = base if base == 'Neurons' else (f'{base} (individual networks)' if base else 'points')
        for xi, yi in off:
            rows.append(dict(plot=title, series=lab, kind='points', x=xi, y=yi))
    for p in ax.patches:
        if isinstance(p, matplotlib.patches.Rectangle) and p.get_height() != 0 and p.get_width() < 1e6:
            rows.append(dict(plot=title, series=p.get_label() if not p.get_label().startswith('_') else 'bar',
                             kind='bar', x=p.get_x() + p.get_width() / 2, y=p.get_height()))
    xs = sorted({r['x'] for r in rows if r['kind'] == 'line' and np.isfinite(r['x'])})
    for r in rows:
        if r['kind'] == 'points' and xs:
            if CURRENT.get('stem') == 'extended_data_fig3' and CURRENT.get('panel') == 'a':
                r['x'] = float(round(r['x']))
            elif ax.get_xscale() == 'log' and r['x'] > 0:
                pos = [x for x in xs if x > 0]
                r['x'] = min(pos, key=lambda x: abs(np.log(x) - np.log(r['x'])))
            else:
                r['x'] = min(xs, key=lambda x: abs(x - r['x']))
        r.update(x_label=ax.get_xlabel(), y_label=ax.get_ylabel(), x_scale=ax.get_xscale(), y_scale=ax.get_yscale())
    return rows


def capture(fig, stem, folder='.'):
    marks = letters(fig)
    by_panel = {}
    for ax in fig.axes:
        if not ax.axison:
            continue
        CURRENT.update(stem=stem, panel=panel_of(ax, marks))
        rows = axes_rows(ax, fig)
        if rows:
            by_panel.setdefault(panel_of(ax, marks), []).extend(rows)
    CAPTURED[stem] = by_panel
    return _save(fig, stem, folder)


edc.save = capture
cwd = os.getcwd()
for n in range(1, 7):
    stem = f'extended_data_fig{n}'
    runpy.run_path(str(FIGS / f'{stem}.py'), run_name='__main__')
    os.chdir(cwd)
    matplotlib.pyplot.close('all')
    sheets = []
    for panel, rows in sorted(CAPTURED[stem].items()):
        df = pd.DataFrame(rows)
        df = df[[c for c in ('plot', 'series', 'kind', 'x', 'y', 'x_label', 'y_label', 'x_scale', 'y_scale') if c in df]]
        if df['plot'].eq('').all():
            df = df.drop(columns='plot')
        sheets.append((f'Extended Data Fig. {n}{panel}', df))
    write(f'Source_Data_Extended_Data_Fig{n}.xlsx', sheets)

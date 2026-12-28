"""Draw the README and write-up charts from the published results. Needs matplotlib. Run: python -m scripts.make_charts"""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OURS, CONF, INK, SOFT, GRID = '#9b1c2e', '#2f6fb0', '#1d2a4d', '#586480', '#dde3e0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'text.color': INK, 'axes.labelcolor': SOFT, 'xtick.color': SOFT,
                     'ytick.color': SOFT, 'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.hashsalt': 'pakkabill'})

def trade_off(d):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for name, color, label in (('B2', CONF, "Patram's confidence alone"), ('ours', OURS, 'PakkaBill')):
        points = [p for p in d['curves'][name] if p['coverage'] >= .1]
        ax.plot([100 * p['coverage'] for p in points], [100 * p['silent_error_rate'] for p in points], color=color, lw=2, label=label, solid_joinstyle='round')
    for key, name in (('ours', 'Strict'), ('ours_balanced', 'Balanced')):
        m = d['main'][key]
        x, y, ci = 100 * m['coverage'], 100 * m['silent_error_rate'], m['ci95']['silent_error_rate']
        ax.plot([x, x], [100 * ci['low'], 100 * ci['high']], color=OURS, lw=1.2, alpha=.55)
        ax.plot(x, y, 'o', ms=9, color=OURS, mec='white', mew=2, zorder=5)
        ax.annotate(f"{name}: {m['n_wrong_accepted']} wrong of {m['n_accepted']}", (x, y), xytext=(10, -15), textcoords='offset points', fontsize=10, fontweight='bold')
    m = d['main']['B0']
    ax.plot(100, 100 * m['silent_error_rate'], 's', ms=8, color=SOFT, mec='white', mew=2, zorder=5, clip_on=False)
    ax.annotate(f"Accept everything:\n{m['n_wrong_accepted']} wrong of {m['n_accepted']}", (100, 100 * m['silent_error_rate']), xytext=(-8, 6), textcoords='offset points', ha='right', fontsize=10)
    ax.set(xlim=(10, 100), ylim=(0, 10.5), xlabel='Fields accepted without a person (%)', ylabel='Wrong among accepted (%)')
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0, pad=7)
    ax.legend(frameon=False, loc='upper left')
    fig.text(.01, .005, '150 unseen SROIE receipts, 600 fields. Vertical lines: 95% range from resampling receipts.', fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, .03, 1, 1))
    return fig

def by_field(d):
    fig, ax = plt.subplots(figsize=(7.4, 2.75))
    colors = {'right': '#17693f', 'wrong': '#d0212f', 'person': '#c9d1cd'}
    for i, field in enumerate(('total', 'date', 'company', 'address')):
        m = d['per_field'][field]['ours_balanced']
        parts = [('right', m['n_accepted'] - m['n_wrong_accepted']), ('wrong', m['n_wrong_accepted']), ('person', m['n_fields'] - m['n_accepted'])]
        left = 0
        for kind, n in parts:
            if n:
                ax.barh(i, n, left=left, height=.56, color=colors[kind], edgecolor='white', linewidth=2)
                ax.text(left + n / 2, i, str(n), ha='center', va='center', color=INK if kind == 'person' else 'white', fontweight='bold', fontsize=10)
            left += n
    ax.set_yticks(range(4), ['Total', 'Date', 'Company', 'Address'], color=INK); ax.invert_yaxis()
    ax.set_xticks([]); ax.spines[:].set_visible(False); ax.tick_params(length=0); ax.set_xlim(0, 150)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in ('right', 'wrong', 'person')]
    ax.legend(handles, ['Accepted, right', 'Accepted, wrong', 'Sent to a person'], frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(-.01, 1))
    fig.text(.01, .02, 'Balanced mode, 150 unseen SROIE receipts.', fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, .05, 1, 1))
    return fig

if __name__ == '__main__':
    d = json.loads((ROOT / 'results/test_results.json').read_text(encoding='utf-8'))
    (ROOT / 'docs').mkdir(exist_ok=True)
    for name, draw in (('trade_off', trade_off), ('by_field', by_field)):
        draw(d).savefig(ROOT / f'docs/{name}.png', dpi=200, facecolor='white')
        print('docs/' + name + '.png')

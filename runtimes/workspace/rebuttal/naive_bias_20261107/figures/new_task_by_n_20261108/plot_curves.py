"""Render frozen per-N data; PNG for inspection, vector PDF for export."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
MODELS = ['qwen3-4b-thinking', 'qwen3-4b-instruct', 'qwen3.8-27b', 'mimo-7b',
          'ouro-1.4b', 'ouro-2.6b', 'ouro-1.4b-thinking', 'ouro-2.6b-thinking', 'huginn-3.5b',
          'nemotron-nano-9b', 'phi4-mini-reasoning']
LABELS = dict(zip(MODELS, ['Qwen4 Thinking', 'Qwen4 Instruct', 'Qwen27', 'MiMo7B',
                          'Ouro1.4', 'Ouro2.6', 'Ouro1.4 Thinking', 'Ouro2.6 Thinking',
                          'Huginn', 'Nemotron', 'Phi4-mini']))
COLORS = dict(zip(MODELS, ['#0072B2', '#009E73', '#CC79A7', '#E69F00', '#D55E00',
                          '#6F4C9B', '#56B4E9', '#4F5D2F', '#555555', '#332288', '#AA4499']))
MARKERS = dict(zip(MODELS, ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', '<', '>']))
REPLAY = [('True', 'Thinking replay ON'), ('False', 'Thinking replay OFF'), ('None', 'Replay not applicable')]
METRICS = [('C_raw', 'self_consistency', 'Self-consistency C (%)'),
           ('C_effective', 'effective_self_consistency', 'Effective self-consistency (%)'),
           ('A', 'agreement', 'Agreement A (%)')]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 300})


def save(fig, filename):
    fig.savefig(OUT / (filename + '.png'), dpi=180, bbox_inches='tight')
    fig.savefig(OUT / (filename + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_metric(data, regime, screen, metric, filename, ylabel):
    rows = [s for s in data['strata'] if s['regime'] == regime and s['screen'] == screen]
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey=True)
    xs = data['n_values']
    for row_index, (replay, replay_label) in enumerate(REPLAY):
        handles = []
        for col, dim in enumerate([1, 2]):
            ax = axes[row_index, col]
            any_data = False
            for model in MODELS:
                selected = {s['n']: s for s in rows if s['model'] == model and s['dim'] == dim and s['replay'] == replay}
                ys = [selected[n][metric] * 100 if n in selected and selected[n][metric] is not None else np.nan for n in xs]
                if all(np.isnan(y) for y in ys):
                    continue
                any_data = True
                color = COLORS[model]
                ax.plot(xs, ys, color=color, lw=1.55, alpha=.9, zorder=2)
                for n, y in zip(xs, ys):
                    if np.isnan(y):
                        continue
                    s = selected[n]
                    # Full support per N/dimension/replay = 8 S0 x 4 orders,
                    # or 8 S0 x 6 pairs for A. Hollow points indicate partial coverage.
                    denom = s['order_comparisons'] if metric == 'A' else s['valid']
                    full = denom == (48 if metric == 'A' else 32)
                    ax.plot(n, y, marker=MARKERS[model], ms=5.5, mec=color,
                            mfc=color if full else 'white', mew=1.25, zorder=3)
            for model in MODELS:
                if any(s['model'] == model and s['replay'] == replay and s[metric] is not None for s in rows):
                    if col == 0:
                        handles.append(Line2D([0], [0], color=COLORS[model], marker=MARKERS[model], lw=1.5,
                                              label=LABELS[model], markersize=5))
            ax.set(ylim=(-4, 104), xlim=(2.65, 12.35), xticks=xs, yticks=[0, 25, 50, 75, 100])
            ax.grid(axis='y', color='#dddddd', lw=.55, alpha=.75)
            ax.tick_params(axis='x', labelbottom=True)
            if not any_data:
                ax.text(.5, .5, 'No eligible observations yet', ha='center', va='center', transform=ax.transAxes, color='#777777')
            if col == 0:
                ax.set_ylabel(ylabel)
                ax.text(-.16, .5, replay_label, rotation=90, transform=ax.transAxes, va='center', ha='center', fontsize=11, weight='bold')
            if row_index == 0:
                ax.text(.5, 1.07, f'{dim}D relations', transform=ax.transAxes, ha='center', fontsize=12, weight='bold')
            if row_index == 2:
                ax.set_xlabel('Number of objects N')
        if handles:
            axes[row_index, 0].legend(handles=handles, loc='lower left', bbox_to_anchor=(-.01, -.52 if row_index == 2 else -.34),
                                      ncol=min(4, len(handles)), frameon=False, fontsize=8.6,
                                      columnspacing=1.05, handlelength=1.7)
    sampling = 'temperature = 0' if regime == 'greedy' else 'model-default sampling preset'
    selection = {'all': 'No privacy filtering', 'clean': 'Clean filter', 'strict': 'Strict privacy filter'}[screen]
    fig.text(.12, .98, f'New questions only | {sampling} | {selection}', ha='left', fontsize=12)
    stamp = Path(data['source_snapshot']['path']).name
    when = datetime.strptime(stamp, '%Y%m%d_%H%M%S').strftime('%Y-%m-%d %H:%M')
    fig.text(.12, .012, f'Generation snapshot: {when} CST. Filled = full support; hollow = partial.\n'
             'Final-answer history retained in both replay arms. Missing N stays blank; zeros are observations.\n'
             'Per-point denominators: points.csv / coverage figures.', fontsize=9, color='#555555')
    fig.subplots_adjust(left=.12, right=.98, top=.925, bottom=.16, hspace=.68, wspace=.13)
    save(fig, f'{regime}_{screen}_{filename}')


def coverage(data, regime, screen):
    rows = [s for s in data['strata'] if s['regime'] == regime and s['screen'] == screen]
    series = [(m, a) for m in MODELS for a in ['True', 'False', 'None']
              if any(s['model'] == m and s['replay'] == a for s in rows)]
    fig, axes = plt.subplots(2, 2, figsize=(12, max(7, len(series) * .43 + 2)))
    for dim_index, dim in enumerate([1, 2]):
        for col, (key, label, vmax) in enumerate([('valid', 'C: valid trajectories / 32', 32), ('order_comparisons', 'A: comparable order-pairs / 48', 48)]):
            ax = axes[dim_index, col]
            values = np.zeros((len(series), len(data['n_values'])))
            for i, (model, replay) in enumerate(series):
                for j, n in enumerate(data['n_values']):
                    matches = [s for s in rows if (s['model'], s['replay'], s['dim'], s['n']) == (model, replay, dim, n)]
                    values[i, j] = matches[0][key] if matches else 0
            ax.imshow(values, vmin=0, vmax=vmax, cmap='Blues', aspect='auto')
            ax.set_xticks(range(len(data['n_values'])), data['n_values'])
            labels = [LABELS[m] + {'True': ' [on]', 'False': ' [off]', 'None': ''}[a] for m, a in series]
            ax.set_yticks(range(len(series)), labels, fontsize=8)
            for i in range(len(series)):
                for j in range(len(data['n_values'])):
                    val = int(values[i, j])
                    ax.text(j, i, str(val) if val else '—', ha='center', va='center', fontsize=8,
                            color='white' if val > vmax * .55 else '#333333')
            ax.set_xlabel('Number of objects N')
            ax.text(.5, 1.035, f'{dim}D | {label}', transform=ax.transAxes, ha='center', fontsize=10)
    fig.text(.02, .985, f'New questions: denominators | {regime} | {screen}', fontsize=12)
    fig.text(.02, .015, '— = no eligible support, never a measured zero score. Unknown privacy verdicts do not pass selection.', fontsize=9)
    fig.subplots_adjust(left=.19, right=.98, top=.94, bottom=.08, hspace=.28, wspace=.60)
    save(fig, f'{regime}_{screen}_coverage')


def main():
    data = json.loads((OUT / 'plot_data.json').read_text())
    for regime in ['greedy', 'model_default']:
        for screen in ['all', 'clean', 'strict']:
            for metric, name, ylabel in METRICS:
                plot_metric(data, regime, screen, metric, name, ylabel)
            coverage(data, regime, screen)
    files = sorted(OUT.glob('*.pdf')) + sorted(OUT.glob('*.png'))
    evidence = dict(matplotlib=matplotlib.__version__, numpy=np.__version__,
                    plot_input_sha256=hashlib.sha256((OUT / 'plot_data.json').read_bytes()).hexdigest(),
                    files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / 'figure_manifest.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print('Generated', len(files), 'PNG/PDF files')


if __name__ == '__main__':
    main()

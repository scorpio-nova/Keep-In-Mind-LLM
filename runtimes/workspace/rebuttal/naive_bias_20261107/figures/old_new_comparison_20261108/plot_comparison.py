"""Old/new curves and four-model paired orientation comparison."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import importlib.util
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
FIGS = OUT.parent
spec = importlib.util.spec_from_file_location('new_style', FIGS / 'new_task_by_n_20261108' / 'plot_curves.py')
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
LABELS = {**style.LABELS, 'glm-5.2': 'GLM5.2', 'glm-5.3': 'GLM5.3'}
COLORS = {**style.COLORS, 'glm-5.2': '#882255', 'glm-5.3': '#44AA99'}
MARKERS = {**style.MARKERS, 'glm-5.2': 'd', 'glm-5.3': '8'}
MODELS = list(LABELS)
FOCUS = [('qwen3-4b-thinking', 'True', 'Qwen4 Thinking\nthinking replay ON'),
         ('qwen3-4b-thinking', 'False', 'Qwen4 Thinking\nthinking replay OFF'),
         ('qwen3-4b-instruct', 'None', 'Qwen4 Instruct'),
         ('ouro-1.4b', 'None', 'Ouro1.4'), ('ouro-2.6b', 'None', 'Ouro2.6')]
COLUMNS = [(1, 'C_raw', '1D self-consistency'), (2, 'C_raw', '2D self-consistency'),
           (1, 'A', '1D cross-order agreement'), (2, 'A', '2D cross-order agreement')]
OLD_COLOR = '#D55E00'
NEW_COLOR = '#0072B2'


def save(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=180, bbox_inches='tight')
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def historical_old(data):
    fig, axes = plt.subplots(3, 4, figsize=(17, 10), sharex=True, sharey=True)
    xs = data['n_values']
    for i, (replay, label) in enumerate(style.REPLAY):
        handles = []
        for j, (dim, metric, col_label) in enumerate(COLUMNS):
            ax = axes[i, j]
            for model in MODELS:
                rows = {s['n']: s for s in data['historical'] if (s['model'], s['replay'], s['dim']) == (model, replay, dim)}
                ys = [rows[n][metric] * 100 if n in rows and rows[n][metric] is not None else np.nan for n in xs]
                if all(np.isnan(v) for v in ys):
                    continue
                ax.plot(xs, ys, color=COLORS[model], marker=MARKERS[model], ms=3, lw=1.1, alpha=.9)
            ax.set(xticks=xs, xlim=(2.6, 12.4), ylim=(-4, 104), yticks=[0, 50, 100])
            ax.grid(axis='y', alpha=.25)
            ax.tick_params(axis='x', labelbottom=True, labelsize=8)
            if j == 0:
                ax.set_ylabel('Rate (%)')
                ax.text(-.32, .5, label, transform=ax.transAxes, rotation=90, ha='center', va='center', weight='bold')
            if i == 0:
                ax.text(.5, 1.06, col_label, transform=ax.transAxes, ha='center', fontsize=10)
            if i == 2:
                ax.set_xlabel('Number of objects N')
        for model in MODELS:
            if any(s['model'] == model and s['replay'] == replay for s in data['historical']):
                handles.append(Line2D([0], [0], color=COLORS[model], marker=MARKERS[model], lw=1.2, label=LABELS[model], ms=4))
        axes[i, 0].legend(handles=handles, loc='lower left', bbox_to_anchor=(-.02, -.6 if i == 2 else -.48),
                          ncol=7, frameon=False, fontsize=8.5, columnspacing=.9)
    fig.text(.09, .98, 'Historical old questions | all 13 models | no privacy filtering', fontsize=13)
    fig.text(.09, .015, 'Historical source: audited summary.csv. Recorded historical configurations retained; not labelled as the new temperature-zero run.\n'
             'No imputation or interpolation across missing N. Final-answer history is retained in both thinking replay arms.', fontsize=9)
    fig.subplots_adjust(left=.09, right=.99, top=.93, bottom=.17, hspace=.77, wspace=.14)
    save(fig, 'historical_old_questions')


def focus_compare(data, regime, matched=False, effective=False):
    fig, axes = plt.subplots(5, 4, figsize=(15, 11), sharex=True, sharey=True)
    xs = [4, 8] if matched else data['n_values']
    cols = [(dim, 'C_effective' if effective and metric == 'C_raw' else metric,
             title.replace('self-consistency', 'effective self-consistency') if effective else title)
            for dim, metric, title in COLUMNS]
    for i, (model, replay, label) in enumerate(FOCUS):
        for j, (dim, metric, col_label) in enumerate(cols):
            ax = axes[i, j]
            if matched:
                rows = {s['n']: s for s in data['matched'] if (s['model'], s['replay'], s['dim'], s['regime']) == (model, replay, dim, regime)}
                left = {n: s['old'] for n, s in rows.items()}
                right = {n: s['new'] for n, s in rows.items()}
            else:
                left = {s['n']: s for s in data['historical'] if (s['model'], s['replay'], s['dim']) == (model, replay, dim)}
                right = {s['n']: s for s in data['new'] if (s['model'], s['replay'], s['dim'], s['regime']) == (model, replay, dim, regime)}
            for values, color, linestyle, marker in [(left, OLD_COLOR, '--', 's'), (right, NEW_COLOR, '-', 'o')]:
                ys = [values[n][metric] * 100 if n in values and values[n][metric] is not None else np.nan for n in xs]
                ax.plot(xs, ys, color=color, ls=linestyle, lw=1.6, zorder=2)
                for n, y in zip(xs, ys):
                    if np.isnan(y):
                        continue
                    denom = values[n]['order_comparisons' if metric == 'A' else 'valid']
                    full = denom == (48 if metric == 'A' else 32)
                    ax.plot(n, y, marker=marker, color=color, mec=color,
                            mfc=color if full else 'white', ms=4.3, mew=1, zorder=3)
            ax.set(xticks=xs, xlim=(3.4, 8.6) if matched else (2.6, 12.4), ylim=(-5, 105), yticks=[0, 50, 100])
            ax.tick_params(labelsize=8, axis='x', labelbottom=True)
            ax.grid(axis='y', alpha=.25)
            if j == 0:
                ax.set_ylabel('Rate (%)', fontsize=8)
                ax.text(-.37, .5, label, transform=ax.transAxes, ha='right', va='center', fontsize=9.5)
            if i == 0:
                ax.text(.5, 1.09, col_label, transform=ax.transAxes, ha='center', fontsize=10)
            if i == 4:
                ax.set_xlabel('Number of objects N', fontsize=9)
    prefix = 'Matched within-run orientation control' if matched else 'Historical old vs revised new questions'
    sampling = 'new run: temperature=0' if regime == 'greedy' else 'new run: model-default sampling'
    fig.text(.17, .985, f'{prefix} | {sampling} | no privacy filtering', fontsize=12)
    old_label = 'Old orientation, rerun with same S0' if matched else 'Old questions, historical run'
    new_label = 'New orientation, same retained endpoints' if matched else 'New questions, current run'
    handles = [Line2D([0], [0], color=OLD_COLOR, ls='--', marker='s', label=old_label, lw=1.8),
               Line2D([0], [0], color=NEW_COLOR, ls='-', marker='o', label=new_label, lw=1.8)]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.165, .057), frameon=False, ncol=2, fontsize=10)
    note = ('N4/N8 controls only. C uses identical valid old/new endpoints; A uses identical same-S0 order-pair sets.\n'
            'Validity conditioning excludes failed endpoints; see matched_points.csv. Small samples; descriptive, no significance claim.') if matched else (
            'Historical and new runs also differ in token budgets/templates/configuration: this is NOT a pure question-change effect.\n'
            'Missing N stays blank; zero is a measured zero. Only the four completed pilot models are shown here.')
    fig.text(.17, .012, note + '\nFilled: 32 trajectories / 48 order-pairs; hollow: partial. Thinking replay OFF retains historical final answers.', fontsize=8.5, color='#444444')
    fig.subplots_adjust(left=.23, right=.99, top=.93, bottom=.14, hspace=.38, wspace=.17)
    name = ('matched' if matched else 'historical_vs_new') + '_' + regime + ('_effective' if effective else '')
    save(fig, name)


def main():
    data = json.loads((OUT / 'plot_data.json').read_text())
    historical_old(data)
    focus_compare(data, 'greedy', matched=False)
    for regime in ['greedy', 'model_default']:
        focus_compare(data, regime, matched=True)
        focus_compare(data, regime, matched=True, effective=True)
    files = list(OUT.glob('*.png')) + list(OUT.glob('*.pdf'))
    result = dict(matplotlib=matplotlib.__version__, input_sha256=hashlib.sha256((OUT / 'plot_data.json').read_bytes()).hexdigest(),
                  files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / 'figure_manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Generated', len(files), 'PNG/PDF files')


if __name__ == '__main__':
    main()

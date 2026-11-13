"""Per-scene macro F1 curves, five planned scenes per N; no missing imputation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
LABELS = {'G_V_image': 'Image readable', 'G_H_text_KV': 'Retained text KV',
    'G_text_reset_matched': 'Same-token matched reset', 'G_text_fresh': 'Same-token fresh text',
    'G_instruction_only': 'Instruction KV only', 'G_assistant_only': 'Preparation KV only'}


def main():
    LABELS.update({'C_native_direct':'Native image direct','C_description_KV':'Description native KV','C_description_reset_matched':'Same-token text reset','C_description_fresh':'Description fresh text','C_image_description':'Image plus description'})
    data = json.loads((ROOT / 'scoring/scores.json').read_text())
    (ROOT / 'curves').mkdir(exist_ok=True)
    for kind in ['base8', 'base32', 'cvrr8']:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
        for ax, (metric, label) in zip(axes, [('object_f1', 'Object inventory F1'),
            ('horizontal_type_pair_f1', 'Typed horizontal relation F1'), ('exact_ordered_scene', 'Exact ordered scene')]):
            for arm, title in LABELS.items():
                rows = sorted([r for r in data['by_n'] if r['kind'] == kind and r['arm'] == arm and r[metric] is not None], key=lambda r: r['n_objects'])
                if rows:
                    ax.plot([r['n_objects'] for r in rows], [r[metric] for r in rows], marker='o', markersize=3, label=title)
            ax.set(xlabel='Objects (5 planned scenes per N)', ylabel=label, ylim=(-.03, 1.03), xticks=range(3, 11))
            ax.grid(alpha=.2)
        if axes[-1].lines:
            axes[-1].legend(fontsize=7)
        fig.suptitle(kind + ' | Generated preparation, then visual-key intervention')
        for suffix in ['png', 'pdf', 'svg']:
            fig.savefig(ROOT / 'curves' / f'{kind}.{suffix}', dpi=170)
        plt.close(fig)


if __name__ == '__main__':
    main()

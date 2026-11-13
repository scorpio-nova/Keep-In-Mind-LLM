from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ['nanbeige33', 'llama70', 'qwen122']
NAMES = ['Nanbeige 33B', 'Llama 70B', 'Qwen 122B-A10B']
COLORS = ['#0072B2', '#D55E00', '#009E73']
plt.rcParams.update({'font.family':'serif', 'font.serif':['DejaVu Serif'], 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'savefig.dpi':300, 'pdf.fonttype':42, 'ps.fonttype':42})


def load():
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot', type=Path)
    args=p.parse_args()
    folder=args.snapshot or Path(json.loads((HERE/'LATEST.json').read_text())['path'])
    return folder, json.loads((folder/'DATA.json').read_text())


def save(fig, folder, name):
    for suffix in ['pdf','png','svg']:
        fig.savefig(folder/'figures'/(name+'.'+suffix), bbox_inches='tight', pad_inches=.15)
    plt.close(fig)


def greedy(data):
    return [next(r for r in data['overview'] if r['model']==m and r['regime']=='greedy') for m in MODELS]

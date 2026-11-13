from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)
DATA=json.loads((HERE/'ANALYSIS.json').read_text())
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight',
                     'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
COLORS={'nanbeige33':'#0072B2','llama70':'#D55E00','qwen122':'#009E73'}
NAMES={'nanbeige33':'Nanbeige 33B','llama70':'Llama 70B','qwen122':'Qwen 122B-A10B'}

def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(FIG/(name+'.'+ext))
    plt.close(fig)

"""Read-only re-export of the sealed old 2200 episodes and frozen MiMo labels."""
from pathlib import Path
import importlib.util
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]

def main():
    source=ROOT/'rebuttal/random_pairwise_v3_20261108/reports/mimo_paper_curves_20261109_v1/build_figures.py'
    spec=importlib.util.spec_from_file_location('old_export',source)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rows,_,_,provenance=mod.load_rows()
    compact=[]
    for r in rows:
        keep={k:r.get(k) for k in ['episode_id','model','regime','unit','n','dim','order','replay',
              's0_sha256','status','source_sha256','graph_valid','consistent','clean','strict']}
        keep['canonical']=[[list(k),v] for k,v in r['canonical'].items()] if r['canonical'] is not None else None
        compact.append(keep)
    (HERE/'OLD_SOURCE_RECORDS.json').write_text(json.dumps(dict(rows=compact,provenance=provenance),ensure_ascii=False,separators=(',',':'))+'\n')
    print(f'Verified/exported {len(compact)} sealed episodes; no API requests')

if __name__=='__main__':main()

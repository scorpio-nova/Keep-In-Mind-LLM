"""Build concise, explicitly scoped rerun tables from the sealed audit."""
from pathlib import Path
import csv,json,hashlib
from write_appendix import LABELS

HERE=Path(__file__).resolve().parent

def main():
    m=json.loads((HERE/'manifest.json').read_text())
    audit=json.loads((HERE/'final_audit/sealed_grid_audit.json').read_text())
    selected=[x for x in audit['models'] if x['recorded_trajectories']]
    params=[];losses=[];templates={}
    categories=['scoreable','repetition','output_limit','context_limit','no_final_answer','invalid_json','invalid_answer_schema','scheduling_unfinished','infrastructure_or_missing']
    for x in selected:
        model=x['model'];spec=m['models'][model];profile=m['serving_profiles'][model]
        e=json.loads((HERE/'templates'/model/'evidence.json').read_text())
        assert e['revision']==spec['model_revision']
        custom=e.get('raw_python_format') is not None
        renderer='src/runner.py' if custom else 'src/native_prompts.py'
        templates[model]=dict(tokenizer_template_used=not custom,
            renderer_source=renderer,renderer_sha256=m['source_sha256'][renderer],
            transformers_version=e['transformers_version'],
            evidence_sha256=hashlib.sha256((HERE/'templates'/model/'evidence.json').read_bytes()).hexdigest(),
            tokenizer_template_sha256=e['template_sha256'],
            raw_python_format=e.get('raw_python_format'),
            rendered_prompt_sha256={arm:v['prompt_sha256'] for arm,v in e['renderings'].items()})
        published=(HERE/'evaluation'/model/'publication.json').exists()
        row=dict(model=model,publication_status='replaced' if published else 'archived_partial',
                 completed_units=x['complete_units'],planned_units=144,replay='on/off' if len(m['arms'][model])==2 else 'on' if m['arms'][model]==[True] else 'n/a',
                 context=m['context_limits'][model],output_budget=m['budget_policies'][model],temperature=0,request_seed=2026,
                 backend=spec['backend'],dtype='bfloat16',steps=spec['recurrent_steps'],revision=spec['model_revision'],
                 serving_profile=json.dumps(profile,sort_keys=True),prompt_method='Python serializer' if e.get('raw_python_format') else 'Tokenizer Jinja',
                 tokenizer_template_sha256=e['template_sha256'],template_evidence='templates/'+model+'/evidence.json')
        params.append(row)
        row.update(renderer_source=renderer,renderer_sha256=m['source_sha256'][renderer],
                   transformers_version=e['transformers_version'],tokenizer_template_used=not custom,
                   template_evidence_sha256=templates[model]['evidence_sha256'])
        c={k:x['categories'].get(k,0) for k in categories};assert sum(c.values())==x['planned']
        losses.append(dict(model=model,planned=x['planned'],**c))
    (HERE/'all_rerun_template_registry.json').write_text(json.dumps(templates,indent=2)+'\n')
    for name,rows in [('all_rerun_parameters.csv',params),('all_rerun_loss_counts.csv',losses)]:
        with (HERE/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text=r'''\section{Local inference settings and sample availability}
\label{app:local-alignment}
Each rerun below uses one pinned checkpoint and one fixed configuration:
greedy decoding, temperature 0, seed 2026, and bfloat16. A saved initial
response is shared by all query orders and both replay conditions, when present.
The per-call output budget is $C-P$, where $P$ counts the fully rendered input;
this budget includes reasoning and final-answer tokens. Inputs are not truncated.

\begin{table}[htbp]
\centering\scriptsize
\caption{Fixed rerun settings. J: pinned tokenizer Jinja; P: custom Python
serializer. Complete cohorts replace their old results after judging. Partial
cohorts are archived separately and are not combined with historical results.}
\label{tab:aligned-local-settings}
\begin{tabular}{llrrll}
\toprule
Model & Replay & Context $C$ & Depth & Prompt & Units \\
\midrule
'''
    for p in params:
        text+=f"{LABELS[p['model']]} & {p['replay']} & {p['context']} & {p['steps'] or '--'} & {'P' if p['prompt_method']=='Python serializer' else 'J'} & {p['completed_units']}/144 \\\\\n"
    text+=r'''\bottomrule
\end{tabular}
\end{table}

Qwen3-4B and Ouro-2.6B Thinking use vLLM with tensor parallelism 2;
the other vLLM models use 1. Each server allows eight sequences and eight
clients. Huginn uses one native client. Exact revisions, software versions,
templates, stop tokens, source hashes and tokenized examples are included
in the experiment archive. Jinja files are distinguished from custom
serializers; unused tokenizer templates are not treated as executed prompts.

\begin{table}[htbp]
\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\caption{Exhaustive trajectory counts for these reruns, including partial
cohorts. Rep.: repetition; Empty: no complete final answer; JSON: invalid JSON;
Schema: invalid IDs, relation labels or reveal structure; Time: unfinished
at the scheduling cutoff. No trajectory was assigned an output- or context-limit
failure. Failed initializations count once for each dependent trajectory.}
\label{tab:aligned-local-losses}
\begin{tabular}{lrrrrrrr}
\toprule
Model & Planned & Valid & Rep. & Empty & JSON & Schema & Time \\
\midrule
'''
    for x in losses:
        keys=['planned','scoreable','repetition','no_final_answer','invalid_json','invalid_answer_schema','scheduling_unfinished']
        assert not any(x[k] for k in ['output_limit','context_limit','infrastructure_or_missing'])
        text+=LABELS[x['model']]+' & '+' & '.join(str(x[k]) for k in keys)+r' \\'+'\n'
    text+=r'''\bottomrule
\end{tabular}
\end{table}

A valid output answers every requested query; it need not be consistent.
Time-budget gaps are not model failures, and partial coverage may be unbalanced
across task sizes and conditions. Qwen3.8-27B and non-thinking Ouro-2.6B were
not rerun within this budget. This table describes reruns, not the settings of
retained historical cohorts; those remain documented in the archived audit.

For scoring, we extract complete JSON containers or complete query-ID records
from surrounding text. We do not fill missing answers, repair JSON syntax,
translate relation labels, or select among duplicate records. Duplicate keys
and invalid schemas are rejected. Original outputs are retained; manually
stopped loops may retain only diagnostic tails and are never scored.
MiMo-v2.5-pro judging uses the frozen V3.7 prompt, temperature 0 and an
8192-token output limit. Only complete trajectories are submitted; missing
judgments are not negative judgments. Raw attempts and recovery records are saved.
'''
    (HERE/'appendix_local_alignment.tex').write_text(text)
    scope=dict(configuration_sha256=m['configuration_sha256'],published=[p['model'] for p in params if p['publication_status']=='replaced'],partial=[p['model'] for p in params if p['publication_status']=='archived_partial'],not_started=[x['model'] for x in audit['models'] if not x['recorded_trajectories']])
    existing=HERE/'closeout_scope.json'
    if existing.exists():
        scope={**json.loads(existing.read_text()),**scope}
    (HERE/'closeout_scope.json').write_text(json.dumps(scope,indent=2)+'\n')
    print('Wrote',len(params),'one-row rerun configurations and exhaustive loss counts')

if __name__=='__main__':main()

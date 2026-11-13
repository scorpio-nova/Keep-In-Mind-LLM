#!/usr/bin/env python3
"""Write one row per completed rerun model and disjoint reasons for unscoreable outputs."""
from pathlib import Path
import argparse,csv,json,hashlib
HERE=Path(__file__).resolve().parent
LABELS={'qwen3-4b-thinking':'Qwen3-4B Thinking','qwen3-4b-instruct':'Qwen3-4B Instruct','qwen3.8-27b':'Qwen3.8-27B','ouro-1.4b':'Ouro-1.4B','ouro-2.6b':'Ouro-2.6B','ouro-1.4b-thinking':'Ouro-1.4B Thinking','ouro-2.6b-thinking':'Ouro-2.6B Thinking','huginn-3.5b':'Huginn-3.5B','mimo-7b':'MiMo-7B','nemotron-nano-9b':'Nemotron-Nano-9B','phi4-mini-reasoning':'Phi-4-mini-reasoning'}
CATEGORIES=['scoreable','repetition','output_limit','context_limit','no_final_answer','invalid_json','invalid_answer_schema','infrastructure_or_missing']

def main():
 p=argparse.ArgumentParser();p.add_argument('--publish',action='store_true');args=p.parse_args()
 m=json.loads((HERE/'manifest.json').read_text());models=[model for model in m['models'] if (HERE/'evaluation'/model/'completion_audit.json').exists()]
 rows=[];params=[];templates={}
 for model in models:
  f=json.loads((HERE/'evaluation'/model/'failure_counts.json').read_text());c=f['categories'];assert sum(c.values())==f['planned']
  rows.append(dict(model=model,planned=f['planned'],**{k:c.get(k,0) for k in CATEGORIES}))
  s=m['models'][model];params.append(dict(model=model,replay='on/off' if len(m['arms'][model])==2 else 'on' if m['arms'][model]==[True] else 'n/a',context=m['context_limits'][model],output_budget=m['budget_policies'][model],steps=s['recurrent_steps'] or '--',temperature=0,request_seed=2026,engine_seed=2026 if s['backend']=='vllm' else 'n/a',dtype='bfloat16',backend=s['backend'],tensor_parallel=2 if model in ['qwen3-4b-thinking','qwen3-4b-instruct','ouro-2.6b-thinking'] else 1,revision=s['model_revision'],template=s['prompt_format']))
  evidence_path=HERE/'templates'/model/'evidence.json'
  evidence=json.loads(evidence_path.read_text());assert evidence['revision']==s['model_revision']
  custom=evidence.get('raw_python_format') is not None
  renderer='src/runner.py' if custom else 'src/native_prompts.py'
  templates[model]=dict(method='custom Python serializer' if custom else 'pinned tokenizer Jinja with replay arguments',
      evidence_path=str(evidence_path.relative_to(HERE)),evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
      tokenizer_template_sha256=evidence['template_sha256'],tokenizer_template_used=not custom,
      renderer_source=renderer,renderer_sha256=m['source_sha256'][renderer],
      transformers_version=evidence['transformers_version'],raw_python_format=evidence.get('raw_python_format'),
      rendered_prompt_sha256={arm:render['prompt_sha256'] for arm,render in evidence['renderings'].items()})
  params[-1].update(prompt_method=templates[model]['method'],renderer_source=renderer,
                    renderer_sha256=templates[model]['renderer_sha256'],
                    tokenizer_template_sha256=evidence['template_sha256'],
                    template_evidence=templates[model]['evidence_path'])
 (HERE/'final_template_registry.json').write_text(json.dumps(templates,ensure_ascii=False,indent=2)+'\n')
 for name,data in [('failure_counts.csv',rows),('final_model_parameters.csv',params)]:
  if data:
   with (HERE/name).open('w') as f:w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
 text=r'''\section{Inference settings and sample availability}
\label{app:inference-settings}
The aligned local runs use greedy decoding, temperature 0, seed 2026, and bfloat16.
Each model uses one fixed configuration. Each task starts with one saved
initial response (S0), shared by all query orders and both replay conditions
when applicable. Replay removes only past reasoning, not current-turn reasoning.
Let $C$ be the context limit and $P$ the token count of the fully rendered input.
The output budget is $C-P$, including reasoning and the final answer;
inputs are never silently truncated. Model-specific limits are listed below.

\begin{table}[htbp]
\centering\scriptsize
\caption{One inference configuration per model. Depth is recurrent depth;
TP is tensor parallelism.}
\label{tab:model-hparams}
\begin{tabular}{llrrl}
\toprule
Model & Replay & Context $C$ & Depth & Backend \\
\midrule
'''
 for r in params:
  backend='vLLM, TP'+str(r['tensor_parallel']) if r['backend']=='vllm' else 'native'
  text+=f"{LABELS[r['model']]} & {r['replay']} & {r['context']} & {r['steps']} & {backend} \\\\\n"
 text+=r'''\bottomrule
\end{tabular}
\end{table}

We retain every planned trajectory, including failures. Table~\ref{tab:sample-failures}
counts scoreable relation/reveal outputs and mutually exclusive failure reasons.
A failed S0 affects all its branches, so these are trajectory counts, not API-call
counts. Each trajectory is assigned one failure reason. A scoreable
output requires complete generation and valid answers for every requested query;
it need not be consistent. Behavioral judgments use all complete trajectories,
so their denominators can differ. Missing judgments are not negative judgments.

\begin{table}[htbp]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Planned trajectories, scoreable outputs, and reasons for missing scores.
Rep.: repeated output; Out.: output limit; Ctx.: context limit; Empty: no complete
final answer; JSON: invalid JSON; Schema: missing/duplicate IDs, invalid relation
labels, or invalid reveal structure; Other: infrastructure or missing records.}
\label{tab:sample-failures}
\begin{tabular}{lrrrrrrrrr}
\toprule
Model & Planned & Valid & Rep. & Out. & Ctx. & Empty & JSON & Schema & Other \\
\midrule
'''
 for r in rows:
  text+=LABELS[r['model']]+' & '+' & '.join(str(r[k]) for k in ['planned',*CATEGORIES])+r' \\'+'\n'
 text+=r'''\bottomrule
\end{tabular}
\end{table}

We save complete model outputs unchanged and retain the exact prompt templates.
Operator-stopped loops may retain only diagnostic tails; these are never scored.
Some models require a custom Python serializer to retain past reasoning;
others use their pinned tokenizer's Jinja template. The release records both,
including replay settings, stop tokens, source hashes, and tokenized prompt examples.
The template register distinguishes tokenizer Jinja files from custom serializers;
an unused tokenizer template is not reported as the executed prompt format.
For scoring, we extract complete JSON
from surrounding text and accept complete JSON records with matching query IDs.
We do not fill missing answers, repair model JSON syntax, translate labels, or
select among duplicate records. Duplicate keys and invalid schemas are rejected.
Severe repeated-output loops are stopped and retained as failures.
MiMo-v2.5-pro judges use the same frozen V3.7 prompt, temperature 0, and an
8192-token output limit; raw attempts and any recovery operations are retained.
'''
 (HERE/'inference_appendix.tex').write_text(text)
 if args.publish:
  assert models,'No completed judged model is available'
  # A rerun-only draft must not silently replace a paper table containing retained models.
  index=json.loads((HERE.parents[1]/'visualization/cases/data/index.json').read_text())
  active={r['model'] for r in index['records'] if r.get('lifecycle')!='archived' and r['model'] in m['models']}
  assert active<=set(models),'Retained models need a reconciled appendix: '+', '.join(sorted(active-set(models)))
  target=HERE.parents[1]/'paper/manuscript/sections/inference_appendix.tex'
  target.write_text(text)
 pending=[model for model in m['models'] if model not in models]
 (HERE/'TODO.md').write_text('# Pending or deferred local models\n\nThese models have no completed new generation-and-judge batch yet. Partial rerun data must not replace a complete old batch silently. The 8-hour budget takes priority.\n\n'+'\n'.join('- '+LABELS[x] for x in pending)+'\n')
 print('Completed models',models,'Pending',pending)

if __name__=='__main__':main()

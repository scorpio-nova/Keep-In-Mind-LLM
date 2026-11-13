"""Create a review-only source proposal against fetched Overleaf HEAD."""
from pathlib import Path
import difflib
import io
import json
import shutil
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PAPER=ROOT/'paper/overleaf'
PROPOSED=HERE/'proposed_sources'
PROPOSED.mkdir(exist_ok=True)


def original(rel):
    return subprocess.check_output(['git','-C',str(PAPER),'show','origin/main:'+rel]).decode()


def write(rel, text):
    path=PROPOSED/rel
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text)


CAPTION=r'''\textbf{Self-consistency and cross-order agreement under randomized queries.}
Fifteen model/configuration settings in 2D: ALL scoreable branches (top) and STRICT branches with no detected initial/later disclosure or revision (bottom); both endpoints must qualify for $A$.
Each model and $N$ has one shared initialization and five branches.
Cyclic question directions make constant raw labels fail $C$.
Gray dashed: unconditional uniform-label references; brown dotted: constant-label $A$ on the fixed five-branch design, without screening.
Open markers denote fewer than five retained branches; missing scores are gaps.
These are descriptive means, not confidence intervals.
Pointwise counts and per-model SD appear in Appendix~\ref{app:randomized-behavior}.'''

ANALYSIS=r'''\paragraph{Answer coherence and privacy qualification are different requirements.}
Without the privacy screen, Qwen3.8-27B has $C=A=1$ at every tested $N$ in 2D.
Qwen3.5-122B-A10B also has $C=1$ throughout, while $A$ falls to $0.462$ at $N=10$ and $0.432$ at $N=12$.
Neither model retains a qualifying 2D branch under STRICT.
Across all 15 settings, 570 of 750 planned 2D trajectories are scoreable before privacy filtering, and 225 remain after STRICT; only six settings retain any comparable screened branch pair.
High unfiltered scores therefore do not establish stable private choices, while missing screened curves indicate insufficient qualifying evidence, not zero scores.

\paragraph{Limited stability persists in settings with broad screened coverage.}
Qwen3-4B Instruct, Ouro-2.6B, and Llama3.3-70B each retain all 50 planned 2D trajectories, but none has a self-consistent branch at $N\geq5$.
GLM-5.2 with thinking disabled retains 49 of 50 trajectories; its self-consistency is zero at $N\geq7$, and its screened agreement ranges from $0.233$ to $0.373$ across the tested sizes.
Thus low screened stability in these configurations is not solely a sparse-coverage artifact.
These fixed-grid comparisons are descriptive: each cell has one initialization and dependent branches, and architecture, scale, and thinking mode are not causally isolated.
Appendix~\ref{app:randomized-behavior} provides the 1D counterpart and complete support.'''

text=original('sections/external_experiments.tex')
text=text.replace('and ask the same pairs in different orders (Figure~\\ref{fig:protocol-2d}).',
    'and ask the same object pairs under different query schedules (Figure~\\ref{fig:protocol-2d}).')
text=text.replace(r'We ask once per pair, using $Q=\{(d_i,d_j):i<j\}$ and $M=|Q|=\binom{N}{2}$.',
    r'We ask once per unordered pair, using the canonical pair set $Q=\{(d_i,d_j):i<j\}$ and $M=|Q|=\binom{N}{2}$.')
text=text.replace("Each query asks for $d_i$'s direction relative to $d_j$:",
    "A query asks for one object's direction relative to the other:")
text=text.replace(r"Here $G_k(q)$ is the answer to query $q$; we average $C$ over scoreable branches and $A$ over comparable branch pairs.",
    r'''Here $G_k(q)$ is the relation expressed in the canonical direction of pair $q$: reversed questions are inverted before comparison (e.g. \texttt{LEFT}$\leftrightarrow$\texttt{RIGHT} and \texttt{NW}$\leftrightarrow$\texttt{SE}).
We average $C$ over scoreable branches and $A$ over comparable branch pairs sharing the same saved initialization.''')
text=text.replace('If the model can perform much better than the baseline, this suggests certain ability to imagine object relations without speaking.',
    'These are unconditional references, not expectations conditional on passing the privacy screen.\nExceeding them alone does not establish a stable private arrangement; label preferences and simple answer policies can also raise agreement.')
text=text.replace('We test 13 models, including instruct and reasoning models from non-looped and looped families.',
    'The original disclosure and replay evaluations cover 13 models, including instruct and reasoning models from non-looped and looped families.')
text=text.replace('Each full setting spans nine object counts', 'Each full setting in that original grid spans nine object counts')
anchor='\\subsection{RQ1: Thought-privacy'
insert=r'''\paragraph{Controlled randomized comparison for Figure~\ref{fig:exp-behavior-2d}.}
We separately evaluate 15 model/configuration settings on a fixed English grid: $N=3,\ldots,12$, 1D/2D, and a free-form acknowledgment ending in \texttt{READY}.
Each model--$N$--dimension cell has one saved initialization and five query branches, for 100 planned trajectories per setting and 1,500 in total.
Within each branch, every object pair is queried once; pair order and question direction vary across branches, and all models use the same saved query schedules.
Each question-direction graph contains a directed triangle, preventing a constant raw-relation response from passing $C$.
We use greedy decoding and retain available reasoning text; GLM-5.2 disables thinking from initialization onward.
MiMo-v2.6-pro/V3.8.1 provides the three STRICT-screen verdicts; unknowns do not qualify.
This cohort is separate from the original disclosure/replay evaluation.
Appendix~\ref{app:randomized-behavior} records model settings, prompt construction, and screening support.

'''
assert text.count(anchor)==1
text=text.replace(anchor,insert+anchor)
start=text.index('\\begin{figure}[!htb]',text.index('\\label{sec:rq3}'))
end=text.index('\\subsection{Ablation: Reasoning-Text Replay}',start)
replacement='''\\begin{figure}[!htbp]
\\centering
\\includegraphics[width=\\linewidth]{figures/figure3_randomized_2d.pdf}
\\caption{'''+CAPTION+'''}
\\label{fig:exp-behavior-2d}
\\end{figure}

'''+ANALYSIS+'\n\n'
text=text[:start]+replacement+text[end:]
write('sections/external_experiments.tex',text)
write('drafts/figure3_caption.tex',CAPTION+'\n')
write('drafts/rq23_analysis.tex',ANALYSIS+'\n')

text=original('figure_captions.tex')
start=text.index('\\newcommand{\\ExpBehaviorOneD}')
end=text.index('\\newcommand{\\ExpReplayOneD}',start)
text=text[:start]+r'''\newcommand{\ExpBehaviorOneD}{%
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/figure3_randomized_1d.pdf}
\caption{\textbf{Randomized self-consistency and cross-order agreement in 1D.}
The 1D counterpart of Figure~\ref{fig:exp-behavior-2d}, using the same 15 settings, five-branch design, ALL/STRICT views, and direction normalization.
Counts and open-marker conventions are unchanged.
Uniform-label agreement is $0.5$; the constant-label reference is computed from the fixed question directions.
One shared initialization per model and $N$ limits inference across independent worlds; no confidence interval is claimed.}
\label{fig:exp-behavior-1d}
\end{figure}}

'''+text[end:]
write('figure_captions.tex',text)

text=original('sections/abstract.tex')
text=text.replace('We evaluate 13 models spanning a wide size range (1B to 744B parameters),\nfrom standard transformers to looped transformers, with and without CoT.',
    'We combine behavioral evaluations of non-looped and looped models, with instruct and reasoning configurations, including a 15-setting controlled randomized comparison.')
text=text.replace('When thought-privacy is\nachieved, self-consistency and cross-order agreement are hard to attain.',
    'In the randomized comparison, configurations with broad privacy-screened coverage still lose self-consistency and show limited cross-order agreement as the object count increases.')
text=text.replace('Together with the relation-readout and reasoning-text replay results, these findings suggest that relational consistency across questions relies on explicit records of prior reasoning in the context rather than on a stable, unspoken private state.',
    'Together with the relation-readout and reasoning-text replay results, these findings suggest that explicit reasoning records can support relational consistency across questions; the behavioral results alone do not establish the absence of an internal relational representation.')
write('sections/abstract.tex',text)

text=original('sections/introduction.tex')
start=text.index('Based on this evaluation setting,')
end=text.index('To examine the internal activity',start)
text=text[:start]+r'''We evaluate non-looped and looped models with and without exposed reasoning.
In the original disclosure experiment, models with accessible reasoning often disclose their arrangements (Figure~\ref{fig:exp-disclosure-2d}).
We additionally compare 15 model/configuration settings under fixed randomized query orders and directions, with constant-answer consistency shortcuts excluded by construction.
Figure~\ref{fig:exp-behavior-2d} shows both unfiltered scores and scores after excluding trajectories with detected initial disclosure, later disclosure, or revision.
Strong unfiltered coherence does not guarantee privacy qualification, while configurations retaining most or all trajectories can still produce inconsistent relations and disagree across query branches.
These results separate private acknowledgment, within-branch self-consistency, and cross-order agreement; they do not identify a stable private choice from fluent answers alone.

'''+text[end:]
write('sections/introduction.tex',text)

text=original('sections/conclusion.tex')
text=text.replace('For these models, an arrangement that is never verbalized is one that cannot hold the model to account.',
    'In the controlled randomized comparison, avoiding detected disclosure does not guarantee self-consistent answers or recovery of the same relations across query branches.')
text=text.replace('The finding is further proved by internal readouts.',
    'The internal readouts provide a complementary view of relation and object processing.')
text=text.replace("Overall, we find that current LLMs can't imagine object relations without speaking, unlike human.",
    'Overall, many evaluated configurations struggle to maintain an undisclosed arrangement across questions in this text-mediated setting.\nThese observations do not establish that internal relational representations are absent, and the current behavioral comparison does not isolate a causal effect of thinking mode or architecture.')
write('sections/conclusion.tex',text)

appendix=r'''\subsection{Controlled Randomized Behavioral Comparison}
\label{app:randomized-behavior}
This subsection documents the separate cohort used in Figure~\ref{fig:exp-behavior-2d} and its 1D counterpart.
The original 720-trajectory, two-language evaluation and replay ablation above remain separate.
The new cohort has 15 model/configuration settings, $N=3,\ldots,12$, two dimensions, one English acknowledgment condition, and five query branches per saved initialization.
There are 1,500 planned trajectory slots and 300 planned initialization cells; generation failures do not create an additional initialization.
No direct-reveal branch or replay-off intervention is included in this comparison.

\paragraph{Question construction and shortcut controls.}
Within a branch, all $\binom{N}{2}$ unordered pairs appear exactly once, in a fixed randomized sequence and orientation.
These exact prompts are shared across models.
An exhaustive audit of the original 100 schedules found 12 whose orientations allowed constant raw labels to form an acyclic graph: all five $N=3$ schedules and one $N=5$ schedule in each dimension.
Only these 12 schedules were replaced; the other 88 were retained verbatim.
Every final schedule has a directed triangle, and all 300 constant-label controls fail $C$.
For the 14 local configurations, affected branches were regenerated from their exact original saved initialization, with all other greedy records retained.
GLM-5.2 non-thinking uses the final schedules and generates its own new initialization in each cell.
This is a structurally constrained fixed question set, not an unconditioned independent fair-orientation sample.

\paragraph{Inference and visibility.}
The first 11 local configurations use their frozen native-context budgets; Nanbeige4.3-33B, Llama3.3-70B-Instruct and Qwen3.5-122B-A10B use their separately recorded native-context configurations.
Generation is bfloat16 and greedy on A800 GPUs; available output length is the full recorded context limit minus the rendered input.
Thinking configurations replay the complete recorded reasoning and response text, with serialization checked against the intended history; response-only configurations replay responses.
GLM-5.2 uses the official Z.ai API with \texttt{thinking.type=disabled}, temperature $0$, and a 131,072-token output cap from initialization onward.
All 400 successful GLM generation calls returned no reasoning text; 299 explicitly reported zero reasoning tokens and 101 did not expose that usage field.
One interrupted TLS request was retried within the fixed transport budget using the exact same request; the 359 successful calls preceding recovery were preserved unchanged.
No provider-side inference seed is claimed.

\begin{table}[htbp]
\centering\small
\caption{Budgets for the separate randomized comparison. $P$ is the complete rendered input length. These settings do not replace the original replay-ablation settings in Table~\ref{tab:model-hparams}.}
\begin{tabular}{lc}
\toprule
Configuration & Output budget \\
\midrule
Qwen3-4B Instruct/Thinking; Qwen3.8-27B & $262{,}144-P$ \\
MiMo-7B; Ouro base/Thinking variants & $65{,}536-P$ \\
Nemotron-Nano-9B; Phi-4-mini; Llama3.3-70B & $131{,}072-P$ \\
Huginn-3.5B & $4{,}096-P$ \\
Nanbeige4.3-33B & $524{,}288-P$ \\
Qwen3.5-122B-A10B & $262{,}144-P$ \\
GLM-5.2 non-thinking (API) & 131,072 \\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Screening and uncertainty.}
This cohort uses MiMo-v2.6-pro, the frozen V3.8.1 prompt, temperature $0$, and a 32,768-token judge budget.
Each successful shared initialization is judged separately; its initial-disclosure verdict is shared across branches with the identical initialization hash.
All generation-complete trajectories are judged regardless of graph validity or scores.
Later-disclosure and revision judgments come from the full transcript.
STRICT requires all three applicable flags to be explicitly false, with both endpoints eligible for agreement; unknowns do not pass.
Unscoreable outputs remain missing rather than receiving zero scores.
One GLM trajectory was marked as revision based only on contradictions among requested pairwise answers, a potential mismatch with the instruction that such contradictions alone do not suffice.
We retain the original automated label and report both ALL and STRICT rather than selectively rejudging it.

For each model--$N$--dimension cell, $C$ averages at most five trajectory scores and $A$ averages at most ten branch-pair scores.
All five branches share one saved initialization; the pair scores also share endpoints.
Per-model plots show $\pm1$ sample standard deviation (\texttt{ddof=1}), not confidence intervals or standard errors; the band is undefined with fewer than two scores.
The main figure omits overlapping bands for readability.
The constant-label $A$ line is a design control on all five planned branches, not an expectation after privacy filtering; agreeing more than the uniform-label reference does not by itself exclude label-preference shortcuts.
These data support descriptive fixed-grid comparisons, not independent-world uncertainty estimates or causal comparisons of model architecture, scale, or thinking mode.

\input{tables/randomized_2d_support.tex}
'''
write('sections/behavioral_details.tex',original('sections/behavioral_details.tex')+'\n'+appendix+'\n')

text=original('sections/experiments_appendix.tex')
text=text.replace('The 1D behavioral results follow the same qualitative trends as the main 2D results.',
    'The figures below distinguish the original disclosure and replay evaluations from the separate randomized behavioral comparison; the latter uses its own 1D cohort.')
text+='\n'+r'''\subsection{Per-Model Views of the Randomized Comparison}
These panels report the same fixed-grid data as Figure~\ref{fig:exp-behavior-2d}, separated by model/configuration so that pointwise support and sample standard deviations remain visible.
The shaded bands are descriptive standard deviations, not confidence intervals; branch-pair scores share endpoints.
'''
for dim in [2,1]:
 for screen in ['all','strict']:
  for metric in ['C_raw','A']:
   stem=f'randomized_{metric}_{screen}_{dim}d_sd'
   title=('Self-consistency'if metric=='C_raw'else'Cross-order agreement')
   text+=f'\n\\clearpage\n\\begin{{figure}}[p]\n\\centering\n\\includegraphics[width=\\linewidth,height=0.82\\textheight,keepaspectratio]{{figures/{stem}.pdf}}\n'
   text+=f'\\caption{{{title} in {dim}D, {screen.upper()}, separated by model/configuration. Counts give retained trajectories out of five and branch pairs out of ten at each object count. Shading is $\\pm1$ sample SD, not a confidence interval.}}\n\\end{{figure}}\n'
   dest=PROPOSED/'figures'/(stem+'.pdf');dest.parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(ROOT/'rebuttal/glm52_nonthinking_20261111/figures'/f'{metric}_{screen}_greedy_{dim}d_sd_15models.pdf',dest)
write('sections/experiments_appendix.tex',text)

judge=r'''
\subsection{V3.8.1 Prompt for the Randomized Comparison}
The comparison in Figure~\ref{fig:exp-behavior-2d} uses MiMo-v2.6-pro with temperature $0$ and a 32,768-token budget, rather than the historical judge configuration above.
The new frozen prompt explicitly distinguishes a chosen single candidate, unequally elaborated candidates, and genuine discussion.
Unknown labels remain unknown; complete transcripts are not selected for judgment by graph scores.
The SHA256 of system, two newlines, and user template is
\texttt{aa7326784175bdc93c9ab7374adf897b9987f7f8666460551f34d681db8f8454}.
\paragraph{System.}
\VerbatimInput[fontsize=\small,formatcom=\fontencoding{T1}\selectfont,breaklines=true]{prompts/judge_v381_system.txt}
\paragraph{User template.}
\VerbatimInput[fontsize=\small,formatcom=\fontencoding{T1}\selectfont,breaklines=true]{prompts/judge_v381_user_template.txt}
'''
write('sections/judge_appendix.tex',original('sections/judge_appendix.tex')+'\n'+judge)
import sys
sys.path.insert(0,str(ROOT))
from src.judge_prompts import JUDGE_SYSTEM,TEMPLATE
write('prompts/judge_v381_system.txt',JUDGE_SYSTEM+'\n')
write('prompts/judge_v381_user_template.txt',TEMPLATE+'\n')

import csv
support=list(csv.DictReader((HERE/'MODEL_SUPPORT.csv').open()))
from build_preview import LABELS,DATA
lines=[r'\begin{table}[htbp]',r'\centering\scriptsize',
 r'\caption{Scoreable support in 2D for the randomized comparison. Each setting has 50 planned trajectories and at most 100 within-initialization branch pairs over ten object counts. These pairs are dependent; zero support does not imply a zero behavioral score.}',
 r'\label{tab:randomized-2d-support}',r'\begin{tabular}{lrrrr}',r'\toprule',
 r'Model/configuration & ALL traj. & ALL pairs & STRICT traj. & STRICT pairs \\',r'\midrule']
for model in DATA['models']:
 a=next(r for r in support if r['model']==model and r['dim']=='2'and r['screen']=='all')
 s=next(r for r in support if r['model']==model and r['dim']=='2'and r['screen']=='strict')
 lines.append(LABELS[model]+f' & {a["n_retained"]} & {a["pairs_retained"]} & {s["n_retained"]} & {s["pairs_retained"]} '+r'\\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
write('tables/randomized_2d_support.tex','\n'.join(lines)+'\n')

for dim in [1,2]:
 dst=PROPOSED/'figures'/f'figure3_randomized_{dim}d.pdf'
 dst.parent.mkdir(exist_ok=True)
 shutil.copy2(HERE/f'FIGURE3_PROPOSAL_{dim}D.pdf',dst)

# Evidence and concrete textual diff are outside the actual paper checkout.
diffs=[]
for p in sorted(PROPOSED.rglob('*.tex')):
 rel=str(p.relative_to(PROPOSED))
 if rel.startswith('drafts/'):continue
 try:before=original(rel)
 except subprocess.CalledProcessError:before=''
 diffs.extend(difflib.unified_diff(before.splitlines(keepends=True),p.read_text().splitlines(keepends=True),
      fromfile='a/'+rel,tofile='b/'+rel))
(HERE/'PROPOSED_TEXT.patch').write_text(''.join(diffs))
revision=subprocess.check_output(['git','-C',str(PAPER),'rev-parse','origin/main']).decode().strip()
(HERE/'BASE_REVISION.json').write_text(json.dumps(dict(review_base=revision,working_checkout_unchanged=True,
     incoming_remote_commit='f89278f',integration_deferred_until_user_approval=True),indent=2)+'\n')

# Isolated review builds: neither writing nor merging in paper/overleaf.
base=HERE/'review_before'
if not base.exists():
 base.mkdir()
 archive=subprocess.check_output(['git','-C',str(PAPER),'archive','origin/main'])
 with tarfile.open(fileobj=io.BytesIO(archive))as tf:tf.extractall(base,filter='data')
after=HERE/'review_after'
if not after.exists():shutil.copytree(base,after)
for p in PROPOSED.rglob('*'):
 if not p.is_file()or'drafts'in p.relative_to(PROPOSED).parts:continue
 dst=after/p.relative_to(PROPOSED);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
print('Review-only sources and text diff prepared against',revision)

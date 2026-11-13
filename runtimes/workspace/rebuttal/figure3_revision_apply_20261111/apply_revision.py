"""Apply the approved Figure 3 revision with auditable LaTeX change markup."""
from pathlib import Path
import difflib
import hashlib
import json
import re
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PAPER=ROOT/'paper/overleaf'
CLEAN=HERE/'clean'
BASE=HERE/'base'

MACROS=r'''% Review version requested by the authors: old text struck out, new text red.
% Switch to \revisionmarkingfalse for the clean accepted manuscript.
\usepackage[normalem]{ulem}
\newif\ifrevisionmarking
\revisionmarkingtrue
\DeclareRobustCommand{\DIFadd}[1]{\ifrevisionmarking{\color{red}#1}\else#1\fi}
\DeclareRobustCommand{\DIFdel}[1]{\ifrevisionmarking\sout{#1}\fi}
\newcommand{\DIFaddbegin}{}
\newcommand{\DIFaddend}{}
\newcommand{\DIFdelbegin}{}
\newcommand{\DIFdelend}{}
\newcommand{\DIFaddFL}[1]{\DIFadd{#1}}
\newcommand{\DIFdelFL}[1]{\DIFdel{#1}}
\newcommand{\DIFaddbeginFL}{}
\newcommand{\DIFaddendFL}{}
\newcommand{\DIFdelbeginFL}{}
\newcommand{\DIFdelendFL}{}
\newenvironment{RevisionAdded}{\ifrevisionmarking\color{red}\fi}{}
\newsavebox{\RevisionGraphicBox}
\newcommand{\RevisionAddedGraphic}[2][]{%
  \ifrevisionmarking
    {\setlength{\fboxsep}{2pt}\setlength{\fboxrule}{0.6pt}%
    \fcolorbox{red}{white}{\includegraphics[#1]{#2}}}%
  \else\includegraphics[#1]{#2}\fi}
\newcommand{\RevisionDeletedGraphic}[2][]{%
  \ifrevisionmarking
  \par\smallskip{\small\sout{Previous figure (replaced)}}\par\smallskip
  \sbox{\RevisionGraphicBox}{\includegraphics[#1]{#2}}%
  {\setlength{\unitlength}{1pt}%
  \begin{picture}(0,0)%
    \put(0,0){\usebox{\RevisionGraphicBox}}%
    \linethickness{0.9pt}\color{black}%
    \put(0,0){\line(1,1){\strip@pt\wd\RevisionGraphicBox}}%
  \end{picture}}%
  \usebox{\RevisionGraphicBox}\par\medskip
  \fi}
'''
# The picture coordinate slash above is replaced by a bounded rule overlay below.
MACROS=MACROS[:MACROS.index('\\newcommand{\\RevisionDeletedGraphic}')]+r'''\newcommand{\RevisionDeletedGraphic}[2][]{%
  \ifrevisionmarking
  \par\smallskip{\small\sout{Previous figure (replaced)}}\par\smallskip
  \sbox{\RevisionGraphicBox}{\includegraphics[#1]{#2}}%
  \leavevmode\hbox{%
    \rlap{\raisebox{0.33\ht\RevisionGraphicBox}{\rule{\wd\RevisionGraphicBox}{0.7pt}}}%
    \rlap{\raisebox{0.67\ht\RevisionGraphicBox}{\rule{\wd\RevisionGraphicBox}{0.7pt}}}%
    \usebox{\RevisionGraphicBox}}\par\medskip
  \fi}
'''
MACROS+=r'''
% New bibliography records use the same red addition color in review mode.
\ExplSyntaxOn
\NewDocumentCommand{\RevisionBibColor}{m}{
  \ifrevisionmarking
    \clist_if_in:nnTF{expNanbeige43,expLlama33,expQwen35,expGlm52Nonthinking}{#1}
      {\color{red}}{\color{black}}
  \fi
}
\ExplSyntaxOff
\AtBeginDocument{%
  \let\RevisionOriginalBibitem\bibitem
  \RenewDocumentCommand{\bibitem}{o m}{%
    \IfNoValueTF{#1}{\RevisionOriginalBibitem{#2}}{\RevisionOriginalBibitem[#1]{#2}}%
    \RevisionBibColor{#2}}}
'''


def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(line.rstrip()for line in text.splitlines())+'\n')


def flatten_deleted_bold(text):
    # ulem treats a nested formatting argument as an unbreakable box.
    # Keep the removed words struck out, with ordinary font so long lines wrap.
    for name in ['DIFdelFL','DIFdel']:
        position=0
        token='\\'+name+'{'
        while True:
            start=text.find(token,position)
            if start<0:break
            content_start=start+len(token);depth=1;end=content_start
            while depth:
                if text[end]=='{'and text[end-1]!='\\':depth+=1
                if text[end]=='}'and text[end-1]!='\\':depth-=1
                end+=1
            content=text[content_start:end-1]
            content=re.sub(r'\\textbf\{([^{}]*)\}',r'\1',content)
            text=text[:content_start]+content+text[end-1:]
            position=content_start+len(content)+1
    return text


def main():
    changed=[]
    # Text fragments are word-diffed against the actual synchronized Overleaf base.
    for p in CLEAN.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(CLEAN)
        dest=PAPER/rel
        if p.suffix=='.tex'and (BASE/rel).exists() and rel.name!='figure_captions.tex':
            proc=subprocess.run(['latexdiff','--type=CFONT','--floattype=IDENTICAL',
                 '--graphics-markup=none',str(BASE/rel),str(p)],capture_output=True,text=True,check=True)
            marked=proc.stdout
            # Mark every new graphic, without tinting the scientific curves.
            marked=re.sub(r'\\includegraphics(\[[^\]]*\])?\{(figures/(?:figure3_randomized|randomized_)[^}]+)\}',
                 lambda m:'\\RevisionAddedGraphic'+(m[1]or'')+'{'+m[2]+'}',marked)
            if rel.name=='external_experiments.tex':
                needle='\\RevisionAddedGraphic[width=0.96\\linewidth]{figures/figure3_randomized_2d.pdf}'
                assert needle in marked
                marked=marked.replace(needle,'\\RevisionDeletedGraphic[width=0.68\\linewidth]{figures/combined_behavior_2d.pdf}\n'+needle)
                # Show both complete captions rather than interleaving fragments.
                old=(BASE/rel).read_text()
                oldfig=old[old.index('\\includegraphics[width=0.8\\linewidth]{figures/combined_behavior_2d.pdf}'):]
                oldcaption=re.search(r'\\caption\{(.*?)\}\n\\label',oldfig,re.S)[1]
                newfig=p.read_text().split('figures/figure3_randomized_2d.pdf}',1)[1]
                newcaption=re.search(r'\\caption\{(.*?)\}\n\\label',newfig,re.S)[1]
                capstart=marked.index('\\caption',marked.index('figures/figure3_randomized_2d.pdf}'))
                capend=marked.index('\\label{fig:exp-behavior-2d}',capstart)
                marked=marked[:capstart]+'\\caption[Randomized self-consistency and agreement in 2D]{\\DIFdel{'+oldcaption+'}\\quad\\DIFadd{'+newcaption+'}}\n'+marked[capend:]
            if rel.name=='judge_appendix.tex':
                # fvextra verbatim text cannot live in a textcolor argument.
                marked=marked.replace('formatcom=\\fontencoding{T1}\\selectfont,breaklines=true]{prompts/judge_v381',
                     'formatcom=\\fontencoding{T1}\\selectfont\\ifrevisionmarking\\color{red}\\fi,breaklines=true]{prompts/judge_v381')
            write(dest,flatten_deleted_bold(marked))
        elif rel.name=='figure_captions.tex':
            before=(BASE/rel).read_text();new=p.read_text()
            start=before.index('\\newcommand{\\ExpBehaviorOneD}')
            end=before.index('\\newcommand{\\ExpReplayOneD}',start)
            oldblock=before[start:end];newstart=new.index('\\newcommand{\\ExpBehaviorOneD}');newend=new.index('\\newcommand{\\ExpReplayOneD}',newstart)
            block=new[newstart:newend]
            oldcaption=re.search(r'\\caption\{(.*?)\}\n\\label',oldblock,re.S)[1]
            block=block.replace('\\includegraphics[width=\\linewidth]{figures/figure3_randomized_1d.pdf}',
                 '\\RevisionDeletedGraphic[width=0.68\\linewidth]{figures/combined_behavior_1d.pdf}\n\\RevisionAddedGraphic[width=0.96\\linewidth]{figures/figure3_randomized_1d.pdf}')
            caption=re.search(r'\\caption\{(.*?)\}\n\\label',block,re.S)[1]
            block=block.replace('\\caption{'+caption+'}', '\\caption[Randomized self-consistency and agreement in 1D]{\\DIFdel{'+oldcaption+'}\\quad\\DIFadd{'+caption+'}}')
            write(dest,flatten_deleted_bold(before[:start]+block+before[end:]))
        else:
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
            if p.suffix=='.tex':
                write(dest,'\\begin{RevisionAdded}\n'+dest.read_text()+'\n\\end{RevisionAdded}\n')
        changed.append(str(rel))
    write(PAPER/'revision_markup.tex',MACROS)
    main=(BASE/'main.tex').read_text().replace('\\input{figure_captions.tex}',
         '\\input{revision_markup.tex}\n\\input{figure_captions.tex}')
    write(PAPER/'main.tex',main)
    diff=[]
    for rel in changed:
        dest=PAPER/rel
        if dest.suffix not in ['.tex','.txt']:continue
        old=(BASE/rel).read_text()if(BASE/rel).exists()else''
        diff.extend(difflib.unified_diff(old.splitlines(keepends=True),dest.read_text().splitlines(keepends=True),fromfile='a/'+rel,tofile='b/'+rel))
    write(HERE/'APPLIED_MARKUP.patch',''.join(diff))
    write(HERE/'APPLIED_FILES.json',json.dumps(changed+['main.tex','revision_markup.tex'],indent=2)+'\n')
    print('Applied marked changes to',len(changed),'approved files/assets; default mode is redline.')


if __name__=='__main__':main()

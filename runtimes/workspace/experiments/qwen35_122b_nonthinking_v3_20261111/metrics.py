"""Frozen V3 graph metrics and a separately reported strict format audit."""
from pathlib import Path
import sys
import json
import re

sys.path.insert(0,str(Path(__file__).resolve().parent/'frozen'))
from src.sample_tags import decode_answer
from experiments.anti_shortcut_20261107.protocol import score,agreement


def parse(contents,branch,unit,strict=False):
    try:
        assert len(contents)==len(branch['prompts']), 'Incomplete query turns'
        answers={};labels={'LEFT','RIGHT'} if unit['dimension']==1 else {'NW','NE','SW','SE'}
        tags=[]
        for content,prompt in zip(contents,branch['prompts']):
            expected=re.findall(r'^\s*(q\d+):',prompt,re.M)
            if strict:
                def pairs(items):
                    out={}
                    for k,v in items:
                        if k in out:raise ValueError('Duplicate JSON key')
                        out[k]=v
                    return out
                data=json.loads(content.strip(),object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
                ftags=set()
            else:
                data,ftags=decode_answer(content,'pairwise')
                assert 'invalid_json' not in ftags and 'duplicate_json_key' not in ftags
            tags.extend(sorted(ftags))
            assert isinstance(data,list) and len(data)==len(expected), 'Wrong item count or shape'
            assert all(isinstance(x,dict) for x in data)
            ids=[x.get('query_id') for x in data]
            assert len(set(ids))==len(ids) and set(ids)==set(expected), 'Missing/duplicate/extra IDs'
            if strict:
                assert ids==expected, 'Query ID order mismatch'
                assert all(set(x)=={'query_id','relation'} for x in data), 'Unexpected schema fields'
            for item in data:
                assert item['relation'] in labels and item['query_id'] not in answers
                answers[item['query_id']]=item['relation']
        edges=[(q['object_a'],q['object_b'],answers[q['query_id']]) for q in branch['queries']]
        return dict(edges=edges,format_tags=tags,**score(edges,unit['objects'],unit['dimension']))
    except (AssertionError,ValueError,KeyError,TypeError) as exc:
        return dict(valid=False,error=str(exc),consistent=None,nontrivial=None,success=None)

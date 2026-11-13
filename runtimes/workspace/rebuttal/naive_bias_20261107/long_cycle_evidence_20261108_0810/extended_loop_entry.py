"""Explicit termination amendment: exact long periods, still >=12 repeats/1000 tokens."""
import argparse
import hashlib
import math
from pathlib import Path
import sys

RUN=Path('/workspace/2026iclr_private_consistency/anti_shortcut_v2_20261107')
sys.path.insert(0,str(RUN));sys.path.insert(0,str(RUN/'code'))
import native_input_adapter
run=native_input_adapter.run
original_detector=run.detect_loop


def extended(tokens,tokenizer,expected_ids=()):
    found=original_detector(tokens,tokenizer,expected_ids)
    if found:return found
    tail=tokens[-32768:]
    for period in range(257,min(2048,len(tail)//12)+1):
        size=max(12,math.ceil(1000/period))*period
        if size<=len(tail) and tail[-size:-period]==tail[-size+period:]:
            import json
            return dict(kind='exact_long_token_cycle',period=period,evidence_tokens=size,repeats=size//period,
                        policy_amendment='exact_period_up_to2048_v1',evidence_sha256=hashlib.sha256(json.dumps(tail[-size:]).encode()).hexdigest())
    return None


run.detect_loop=extended


def adapt(cls):
    class Client(cls):
        def call(self,messages,system):
            result=super().call(messages,system)
            result.raw_payload.update(termination_policy_amendment='exact_period_up_to2048_v1',
                                      termination_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            return result
    return Client


run.RecordedVLLM=adapt(run.RecordedVLLM)
run.RecordedNative=adapt(run.RecordedNative)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',required=True);p.add_argument('--worker',required=True);p.add_argument('--endpoint');p.add_argument('--limit-units',type=int);p.add_argument('--regime',choices=['greedy','model_default'],required=True);p.add_argument('--pilot-only',action='store_true')
    run.worker(p.parse_args())

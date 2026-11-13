"""Explicit native transport amendment: omit unsupported token_type_ids only."""
import argparse
import hashlib
from pathlib import Path
import sys

RUN=Path('/workspace/2026iclr_private_consistency/anti_shortcut_v2_20261107')
sys.path.insert(0,str(RUN/'code'))
from experiments.anti_shortcut_v2_20261107 import run
from src import native_inference

original_load=native_inference.load_runtime


def load(*args,**kwargs):
    model,tokenizer,extra=original_load(*args,**kwargs)
    tokenizer.model_input_names=[k for k in tokenizer.model_input_names if k!='token_type_ids']
    return model,tokenizer,extra


native_inference.load_runtime=load
OriginalNative=run.RecordedNative


class AdaptedNative(OriginalNative):
    def call(self,messages,system):
        result=super().call(messages,system)
        result.raw_payload.update(native_input_adapter='omit_unsupported_token_type_ids_v1',
                                  native_input_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return result


run.RecordedNative=AdaptedNative


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',required=True);p.add_argument('--worker',required=True);p.add_argument('--endpoint');p.add_argument('--limit-units',type=int);p.add_argument('--regime',choices=['greedy','model_default'],required=True);p.add_argument('--pilot-only',action='store_true')
    run.worker(p.parse_args())

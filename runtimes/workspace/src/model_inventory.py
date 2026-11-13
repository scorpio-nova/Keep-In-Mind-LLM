"""Pinned checkpoint inventory; labels describe mechanism, not paper outcomes."""
from pathlib import Path
import os

HUB = Path(os.environ.get("HF_HUB_CACHE", "/workspace/hf_cache/hub"))
# id, repository, revision, mechanism, exposed text CoT, implementation, steps
CHECKPOINTS = [
    ("ouro-1.4b", "ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1", "looped_transformer", False, "ouro", 4),
    ("ouro-2.6b", "ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd", "looped_transformer", False, "ouro", 4),
    ("ouro-1.4b-thinking", "ByteDance/Ouro-1.4B-Thinking", "3aaa2224253a92ca45cf2e3d427c360e1ef9c93d", "looped_transformer", True, "ouro", 4),
    ("ouro-2.6b-thinking", "ByteDance/Ouro-2.6B-Thinking", "f1edd81e7ac41355db670500ceaf204e0f73af68", "looped_transformer", True, "ouro", 4),
    ("huginn-3.5b", "tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c", "looped_transformer", False, "huginn", 32),
    ("codi-gpt2", "zen-E/CODI-gpt2", "fd641b3d3edc59e4f534b55588e906588c9e36bb", "latent_token", False, "codi", 6),
    ("codi-llama3.2-1b-instruct", "zen-E/CODI-llama3.2-1b-Instruct", "b2c88ba224b06b12b52ef39b87f794b98a6eb1c8", "latent_token", False, "codi", 6),
    ("sim-cot-gpt2-codi", "internlm/SIM_COT-GPT2-CODI", "8685b42870510ba33f7caae30f7a24a2020d2e50", "latent_token", False, "codi", 6),
    ("sim-cot-gpt2-coconut", "internlm/SIM_COT-GPT2-Coconut", "676c8a8aeb4afcef3a4fb98da9d539588d969340", "latent_token", False, "coconut", 10),
    ("sim-cot-llama3-codi-1b", "internlm/SIM_COT-LLaMA3-CODI-1B", "6e16fe4215025a9c48bc90d214c57349f247b017", "latent_token", False, "codi", 6),
]
QWEN38 = ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")


def snapshot(repo, revision):
    return str(HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / revision)


def downloaded_models(spec_class):
    return [spec_class(
        id=id_, provider="local", temperature=0, seed=2026,
        backend="native", model_path=snapshot(repo, revision),
        model_revision=revision, hf_repo=repo, architecture_group=group,
        prompt_format=implementation, is_thinking=thinking,
        reasoning_channel="text" if thinking else ("latent" if group == "latent_token" else "none"),
        recurrent_steps=steps, max_tokens=8192 if thinking else (256 if group == "latent_token" else 1024),
    ) for id_, repo, revision, group, thinking, implementation, steps in CHECKPOINTS]

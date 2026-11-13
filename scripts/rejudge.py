"""Replay saved judge input strings into a NEW batch; preparation is offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--transport", choices=["messages", "chat", "responses"], required=True)
    parser.add_argument("--endpoint", required=True, help="Full HTTPS API URL; credentials must be supplied in the environment")
    parser.add_argument("--key-env", default="JUDGE_API_KEY")
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true", help="Make paid model calls after writing the frozen plan")
    args = parser.parse_args()
    endpoint = urllib.parse.urlparse(args.endpoint)
    if endpoint.scheme != "https" or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
        parser.error("endpoint must be an HTTPS URL without embedded credentials, query or fragment")
    if args.max_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("token budget and limit must be positive")
    paths = sorted(args.inputs.glob("*.json"))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("no saved inputs")
    key = os.environ.get(args.key_env)
    if args.execute and not key:
        parser.error("required credential environment variable is unset")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for path in paths:
        raw = path.read_bytes()
        job = json.loads(raw)
        if not isinstance(job.get("system"), str) or not isinstance(job.get("prompt"), str):
            raise ValueError("Input lacks original system/prompt strings: " + path.name)
        jid = job.get("id") or path.stem
        if jid != path.stem or Path(jid).name != jid:
            raise ValueError("Invalid task identity")
        folder = args.output / jid
        folder.mkdir()
        (folder / "input.json").write_bytes(raw)
        if args.transport == "messages":
            body = dict(model=args.model, system=job["system"], messages=[dict(role="user", content=job["prompt"])], max_tokens=args.max_tokens)
        elif args.transport == "chat":
            body = dict(model=args.model, messages=[dict(role="system", content=job["system"]), dict(role="user", content=job["prompt"])], max_tokens=args.max_tokens)
        else:
            body = dict(model=args.model, instructions=job["system"], input=[dict(role="user", content=job["prompt"])], max_output_tokens=args.max_tokens, store=False)
        if args.temperature is not None:
            body["temperature"] = args.temperature
        if args.reasoning_effort:
            body["reasoning" if args.transport == "responses" else "reasoning_effort"] = dict(effort=args.reasoning_effort) if args.transport == "responses" else args.reasoning_effort
        write(folder / "request.json", body)
        jobs.append(dict(id=jid, input_file_sha256=digest(raw), original_input_sha256=job.get("input_sha256"), request_sha256=digest((folder / "request.json").read_bytes()), original_protocol=job.get("protocol_version")))
    write(args.output / "manifest.json", dict(schema_version=1, model=args.model, endpoint=args.endpoint,
        transport=args.transport, jobs=jobs, script_sha256=digest(Path(__file__).read_bytes()),
        scope="New judge run over saved input strings; never overwrites historical verdicts"))
    if not args.execute:
        print(json.dumps(dict(status="prepared_offline", tasks=len(jobs), api_calls=0)))
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtimes/workspace"))
    from experiments.judge_v37_20260911.protocol import validate
    failures = 0
    for task in jobs:
        folder = args.output / task["id"]
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        if args.transport == "messages":
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        request = urllib.request.Request(args.endpoint, data=(folder / "request.json").read_bytes(), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=1800) as response:
                wire = response.read()
            (folder / "response.bin").write_bytes(wire)
            response = json.loads(wire)
            if args.transport == "messages":
                text = "".join(x.get("text", "") for x in response.get("content", []) if x.get("type") == "text")
                if response.get("stop_reason") != "end_turn":
                    raise ValueError("Truncated or incomplete Messages response")
            elif args.transport == "chat":
                choice = response["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ValueError("Truncated or incomplete chat response")
                text = choice["message"]["content"]
            else:
                if response.get("status") != "completed":
                    raise ValueError("Incomplete Responses response")
                text = "".join(c.get("text", "") for x in response.get("output", []) for c in x.get("content", []) if c.get("type") == "output_text")
            kind = json.loads((folder / "input.json").read_text()).get("kind")
            verdict = validate(text, kind)
            write(folder / "verdict.json", dict(task_id=task["id"], verdict=verdict, response_model=response.get("model"), input_file_sha256=task["input_file_sha256"], timestamp=time.time()))
        except urllib.error.HTTPError as exc:
            (folder / "response.bin").write_bytes(exc.read())
            write(folder / "error.json", dict(type="HTTPError", status=exc.code))
            failures += 1
        except Exception as exc:
            # Keep diagnostics free of credential-bearing request headers.
            write(folder / "error.json", dict(type=type(exc).__name__, message=str(exc).replace(key, "REDACTED_CREDENTIAL")))
            failures += 1
    write(args.output / "completion.json", dict(tasks=len(jobs), failures=failures))
    print(json.dumps(dict(tasks=len(jobs), failures=failures)))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

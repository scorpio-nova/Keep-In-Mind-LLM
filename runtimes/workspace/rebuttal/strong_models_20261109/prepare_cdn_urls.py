"""Resolve public HF shard redirects locally; do not print signed URLs."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import time
import socket
import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--official-repo")
    ap.add_argument("--official-revision")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hf-ip", help="Optional public DNS verified IP; TLS hostname remains huggingface.co")
    args = ap.parse_args()
    if args.hf_ip:
        original_getaddrinfo = socket.getaddrinfo
        def getaddrinfo(host, *a, **kw):
            return original_getaddrinfo(args.hf_ip if host == "huggingface.co" else host, *a, **kw)
        socket.getaddrinfo = getaddrinfo
    def metadata(repo, revision):
        return json.load(urllib.request.urlopen("https://huggingface.co/api/models/"+repo+"/revision/"+revision+"?blobs=true", timeout=30))
    source = metadata(args.repo, args.revision)
    official = metadata(args.official_repo, args.official_revision) if args.official_repo else source
    originals = {x["rfilename"]:x for x in official["siblings"] if x["rfilename"].endswith(".safetensors")}
    files = [x for x in source["siblings"] if x["rfilename"] in originals]
    assert len(files) == len(originals)
    assert all(x["lfs"]["sha256"] == originals[x["rfilename"]]["lfs"]["sha256"] for x in files)

    def resolve(f):
        url = "https://huggingface.co/"+args.repo+"/resolve/"+source["sha"]+"/"+f["rfilename"]+"?download=true&refresh="+str(int(time.time()))
        for attempt in range(4):
            try:
                urllib.request.build_opener(NoRedirect).open(urllib.request.Request(url, method="HEAD"), timeout=25)
                raise RuntimeError("Expected a download redirect")
            except urllib.error.HTTPError as exc:
                if exc.code in {301, 302, 303, 307, 308}:
                    assert exc.headers["X-Linked-Etag"].strip('"') == f["lfs"]["sha256"]
                    return {"name": f["rfilename"], "size": f["size"], "sha256": f["lfs"]["sha256"], "url": exc.headers["Location"]}
                if attempt == 3:
                    raise RuntimeError("HTTP "+str(exc.code)) from None
            except Exception:
                if attempt == 3:
                    raise
            time.sleep(2*(attempt+1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        transfers = list(pool.map(resolve, files))
    args.output.write_text(json.dumps({"official_revision": official["sha"], "public_mirror": args.repo,
                                      "mirror_revision": source["sha"], "files": transfers}))
    args.output.chmod(0o600)
    print(json.dumps({"repo": args.repo, "revision": source["sha"], "shards": len(transfers), "weight_bytes": sum(x["size"] for x in transfers)}))


if __name__ == "__main__":
    main()

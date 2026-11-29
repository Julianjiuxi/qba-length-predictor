"""Download immutable public models or authorized LMSYS data; verify every file.

Dataset authentication is sent only to the official Hugging Face endpoint.
Public model downloads may use an explicitly configured HF_ENDPOINT mirror.
"""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, get_token, snapshot_download


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(spec, destination, *, repo_type="model", token=False, endpoint=None):
    api = HfApi(endpoint=endpoint, token=token)
    info = api.repo_info(spec["repo_id"], revision=spec["revision"], repo_type=repo_type,
                         files_metadata=True)
    if info.sha != spec["revision"]:
        raise ValueError("Expected an immutable repository commit")
    upstream = {f.rfilename: f for f in info.siblings}
    if any(name not in upstream for name in spec["files"]):
        raise ValueError("Pinned repository is missing a declared file")
    destination = Path(destination)
    snapshot_download(spec["repo_id"], repo_type=repo_type, revision=spec["revision"],
                      local_dir=destination, allow_patterns=spec["files"], max_workers=3,
                      token=token, endpoint=endpoint)
    files = {}
    for name in spec["files"]:
        path, remote = destination / name, upstream[name]
        actual = sha256(path)
        expected = getattr(remote.lfs, "sha256", None)
        if path.stat().st_size != remote.size or (expected and actual != expected):
            raise ValueError(f"Downloaded file failed verification: {name}")
        files[name] = {"bytes": path.stat().st_size, "sha256": actual,
                       "upstream_lfs_sha256": expected}
    manifest = {"schema_version": 1, "repo_id": spec["repo_id"], "revision": info.sha,
                "repo_type": repo_type, "endpoint": api.endpoint, "files": files}
    (destination / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {spec['repo_id']} @ {info.sha}: {len(files)} files", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["models", "dataset"], required=True)
    p.add_argument("--assets", default="configs/asset_versions.json")
    p.add_argument("--out", required=True)
    p.add_argument("--token-file", help="Optional local HF token file; never written to manifests")
    args = p.parse_args()
    assets = json.loads(Path(args.assets).read_text(encoding="utf-8"))
    if args.kind == "models":
        for spec in assets["models"]:
            download(spec, Path(args.out) / spec["directory"])
    else:
        token = Path(args.token_file).read_text(encoding="utf-8-sig").strip() if args.token_file else get_token()
        if not token:
            p.error("LMSYS requires an authorized HF account: log in or provide --token-file")
        download(assets["dataset"], args.out, repo_type="dataset", token=token,
                 endpoint="https://huggingface.co")


if __name__ == "__main__":
    main()

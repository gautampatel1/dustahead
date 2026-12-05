"""Publish the live feed to the public web applications.

The live worker (scripts/36_live_worker.py) writes the newest forecasts to docs/data/live on the project computer.
The public site (GitHub Pages) cannot see that folder, so this script copies it to the branch `live` of the project
repository through the GitHub API (Application Programming Interface). The web applications read that branch when
no local feed exists (docs/shared/core.js, loadLive).

Each run replaces the branch with ONE new commit that has no parent, so the repository history does not grow.
Only files GitHub does not already hold are uploaded (a file is recognised by its git blob hash).

Needs a GitHub access token with "Contents: read and write" on this repository only, saved by the repository owner
in .secrets/github_token.txt (that folder is never committed).

    python scripts/38_publish_live.py                       # publish docs/data/live once
    python scripts/36_live_worker.py --publish              # publish after every forecast
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com"


def call(token: str, method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "dustahead-live"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"{}")


def blob_sha(data: bytes) -> str:
    """The hash git gives a file: sha1 of 'blob <length>\\0' followed by the bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def publish(folder: Path, repo: str, branch: str, token: str, message: str) -> str:
    files = sorted(p for p in folder.iterdir() if p.is_file())
    if not any(p.name == "meta.json" for p in files):
        raise FileNotFoundError(f"{folder} holds no meta.json: nothing to publish")
    try:
        have = {e["sha"] for e in call(token, "GET", f"/repos/{repo}/git/trees/{branch}")["tree"]}
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        have = set()                                    # first run: the branch does not exist yet
    tree, sent = [], 0
    for p in files:
        data = p.read_bytes()
        sha = blob_sha(data)
        if sha not in have:
            sha = call(token, "POST", f"/repos/{repo}/git/blobs", {"content": base64.b64encode(data).decode(), "encoding": "base64"})["sha"]
            sent += 1
        tree.append({"path": p.name, "mode": "100644", "type": "blob", "sha": sha})
    t = call(token, "POST", f"/repos/{repo}/git/trees", {"tree": tree})["sha"]
    c = call(token, "POST", f"/repos/{repo}/git/commits", {"message": message, "tree": t, "parents": []})["sha"]
    try:
        call(token, "PATCH", f"/repos/{repo}/git/refs/heads/{branch}", {"sha": c, "force": True})
    except urllib.error.HTTPError as e:
        if e.code not in (404, 422):
            raise
        call(token, "POST", f"/repos/{repo}/git/refs", {"ref": f"refs/heads/{branch}", "sha": c})
    print(f"published {len(files)} files ({sent} new) to {repo}@{branch}: {c[:10]}", flush=True)
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(ROOT / "docs" / "data" / "live"))
    ap.add_argument("--repo", default="gautampatel1/dustahead")
    ap.add_argument("--branch", default="live")
    ap.add_argument("--token-file", default=str(ROOT / ".secrets" / "github_token.txt"))
    a = ap.parse_args()
    tf = Path(a.token_file)
    if not tf.exists():
        print(f"no token at {tf}: the live feed was not published (see the top of this file)", flush=True)
        return 2
    meta = json.loads((Path(a.folder) / "meta.json").read_text(encoding="utf-8"))
    try:
        publish(Path(a.folder), a.repo, a.branch, tf.read_text(encoding="utf-8").strip(), f"Live forecast {meta['t0'][-1]}")
    except urllib.error.HTTPError as e:                 # never print the token; the status and GitHub's message are enough
        print(f"publish failed: HTTP {e.code} {e.read()[:200].decode(errors='replace')}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

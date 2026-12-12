"""A local stand-in for the Hugging Face Hub: hf://datasets/<org>/<name>@<sha> is the directory
<root>/<org>/<name>/<sha>/. snapshot_download copies the files allow_patterns select into a
snapshot directory and records the call. No network.

``hub_style=True`` lays the snapshot out as huggingface_hub does: each file's bytes live once in
``<snapshots>/<repo>/blobs/<sha256>`` and the snapshot entry is a RELATIVE symlink to it."""
import fnmatch
import hashlib
import os
import shutil


class FakeHub:
    def __init__(self, root, hub_style=False):
        self.root, self.calls, self.hub_style = str(root), [], hub_style

    def publish(self, repo: str, sha: str, src_dir: str) -> str:
        shutil.copytree(src_dir, os.path.join(self.root, repo, sha))
        return f"hf://datasets/{repo}@{sha}"

    def snapshot_download(self, repo_id, *, repo_type, revision, allow_patterns=None, **_):
        self.calls.append(dict(repo_id=repo_id, repo_type=repo_type, revision=revision,
                               allow_patterns=sorted(allow_patterns or [])))
        src = os.path.join(self.root, repo_id, revision)
        if repo_type != "dataset" or not os.path.isdir(src):
            raise FileNotFoundError(f"fake hub: no dataset {repo_id}@{revision}")
        repo_dir = os.path.join(self.root, "_snapshots", repo_id.replace("/", "--"))
        out = os.path.join(repo_dir, "snapshots" if self.hub_style else "", revision)
        for d, _, names in os.walk(src):
            for n in names:
                rel = os.path.relpath(os.path.join(d, n), src).replace(os.sep, "/")
                if allow_patterns is None or any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                    dst = os.path.join(out, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    if not self.hub_style:
                        shutil.copy2(os.path.join(d, n), dst)
                        continue
                    with open(os.path.join(d, n), "rb") as f:
                        h = hashlib.sha256(f.read()).hexdigest()
                    blob = os.path.join(repo_dir, "blobs", h)
                    os.makedirs(os.path.dirname(blob), exist_ok=True)
                    shutil.copy2(os.path.join(d, n), blob)
                    if os.path.lexists(dst):
                        os.remove(dst)
                    os.symlink(os.path.relpath(blob, os.path.dirname(dst)), dst)
        return out

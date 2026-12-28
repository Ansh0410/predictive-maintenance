"""Publish a trusted local champion export. Run from src beside verify_package.py."""
import argparse
import hashlib
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from verify_package import DEFAULT, check, read, verify

HUB = "https://huggingface.co"
FILES = {
    "metadata.json", "manifest.json", "decision_config.json", "prediction_example.json",
    "model/MLmodel", "model/model.pkl", "model/requirements.txt", "model/conda.yaml",
    "model/python_env.yaml", "model/input_example.json", "model/serving_input_example.json",
}


def publish(repo, upload, root=DEFAULT):
    check(re.fullmatch(r"[\w.-]+/[\w.-]+", repo), "Use owner/repository, not a URL.")
    api = HfApi(endpoint=HUB, token=True)
    info = api.model_info(repo_id=repo)
    check(info.private is True, "Destination must be private.")
    check(info.id.lower() == repo.lower(), "Repository redirected. Check its exact ID.")
    print(f"Private destination: {HUB}/{info.id}")
    check(root.is_dir() and not root.is_symlink(), "Missing or linked model_package folder.")
    paths = list(root.rglob("*"))
    check(not any(p.is_symlink() or getattr(p, "is_junction", lambda: False)() for p in paths),
          "Unexpected link in package.")
    names = {p.relative_to(root).as_posix() for p in paths if p.is_file()}
    check(names == FILES, f"Review missing or extra files: {sorted(names ^ FILES)}")
    # Verify the exact bytes used in the commit, independent of later local edits.
    with TemporaryDirectory() as tmp:
        stage = Path(tmp) / "model_package"
        payload = {}
        for name in sorted(names):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            payload[name] = (root / name).read_bytes()
            target.write_bytes(payload[name])
        verify(stage)
        meta = read(stage / "metadata.json")
    version = str(meta["model_version"])
    check(re.fullmatch(r"[1-9][0-9]*", version), "Invalid model version.")
    prefix = f"releases/v{version}/model_package/"
    print(f"Remote folder: {prefix}")
    print(f"Promotion: {meta['promotion_run_id']}")
    print("Manifest SHA-256:", hashlib.sha256(payload["manifest.json"]).hexdigest())
    for name, data in payload.items():
        print(f"{len(data):>10,} bytes  {name}")
    print("Includes approval metadata and example sensor readings.")
    remote = {s.rfilename for s in info.siblings or [] if s.rfilename.startswith(prefix)}
    expected = {prefix + name for name in payload}
    check(not remote or remote == expected, "Different remote file list. Refusing to overwrite.")
    if not upload:
        print("Existing release: upload mode will only compare." if remote else "New release.")
        print("Preview only. No files uploaded.")
        return
    if remote:
        revision = info.sha
        print("Existing release. Checking without overwriting.")
    else:
        ops = [CommitOperationAdd(path_in_repo=prefix + name, path_or_fileobj=data)
               for name, data in payload.items()]
        revision = api.create_commit(
            repo_id=repo, repo_type="model", operations=ops, parent_commit=info.sha or None,
            commit_message=f"Publish approved {meta['model_name']} v{version}"
        ).oid
    check(revision, "No revision returned.")
    print("Hub commit:", revision)
    print(f"{HUB}/{repo}/tree/{revision}/{prefix}")
    # Compare raw bytes, never execute a downloaded pickle.
    with TemporaryDirectory() as cache:
        for name, data in payload.items():
            path = hf_hub_download(repo_id=repo, filename=prefix + name, revision=revision,
                                   endpoint=HUB, token=True, cache_dir=cache)
            check(Path(path).read_bytes() == data, f"Remote mismatch: {name}. Do not deploy.")
    print(f"PASS: All {len(payload)} remote files match the verified local export byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Hugging Face owner/model-repository")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    try:
        publish(args.repo, args.upload)
    except Exception as exc:
        print(f"STOP: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

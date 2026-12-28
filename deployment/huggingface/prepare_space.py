"""Create a clean upload folder outside the project. Optional CI publication."""
import argparse
import os
from pathlib import Path
import re
import tempfile
from startup import DIGEST, REPO, VERSION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    "README.md": HERE / "README.md", "Dockerfile": HERE / "Dockerfile",
    "startup.py": HERE / "startup.py",
    "requirements-serving.txt": ROOT / "requirements-serving.txt",
    "src/api.py": ROOT / "src/api.py",
    "src/verify_package.py": ROOT / "src/verify_package.py",
}


def assemble(target):
    workflow = (ROOT / ".github/workflows/docker-ci.yml").read_text(encoding="utf-8")
    for marker in [DIGEST, REPO, f"VERSION: '{VERSION}'"]:
        if marker not in workflow:
            raise SystemExit("Space model pin differs from docker-ci.yml. Review both before deployment.")
    bundle = {}
    for name, source in SOURCES.items():
        if source.is_symlink() or not source.is_file():
            raise SystemExit(f"Missing file or link: {source}")
        data = source.read_bytes()
        if re.search(rb"hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", data):
            raise SystemExit(f"Possible credential in {name}. Inspect before sharing.")
        bundle[name] = data
    target.mkdir(parents=True, exist_ok=False)
    for name, data in bundle.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(name)
    return bundle


def publish(files):
    from huggingface_hub import HfApi, CommitOperationAdd
    space = os.getenv("HF_SPACE_ID", "").strip()
    token = os.getenv("HF_SPACE_WRITE_TOKEN", "").strip()
    if not re.fullmatch(r"Ansh0410/[a-zA-Z0-9_.-]+", space) or not token:
        raise SystemExit("Use HF_SPACE_ID=Ansh0410/space-name and a Space-only write credential.")
    api = HfApi(endpoint="https://huggingface.co", token=token)
    info = api.space_info(space)
    if info.id != space or info.private is not False or info.sdk != "docker":
        raise SystemExit("Expected the exact existing public Docker Space.")
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=b) for n, b in files.items()]
    commit = api.create_commit(repo_id=space, repo_type="space", operations=ops,
                               parent_commit=info.sha or None,
                               commit_message=f"Deploy engine API v{VERSION} from {os.getenv('GITHUB_SHA','local')[:12]}")
    print("Space commit:", commit.oid)
    print("Check the Space build and runtime separately at https://huggingface.co/spaces/" + space)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.preview:
        folder = Path(tempfile.mkdtemp(prefix="space-preview-")) / "space"
        assemble(folder)
        print("Local preview only. No upload. Review the contents of", folder)
    else:
        with tempfile.TemporaryDirectory() as temp:
            publish(assemble(Path(temp) / "space"))

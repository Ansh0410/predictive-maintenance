"""Docker Space entry point. The model is fetched only at runtime."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

# Pin an independently verified export before unpickling anything.
REPO = "Ansh0410/predictive-maintenance-engine-classifier"
VERSION = "1"
DIGEST = "33c979df745f0b4f8444f7e7d56c8c0589e1f6f67ea97eed168e7622804f34ce"
FILES = {
    "metadata.json", "decision_config.json", "prediction_example.json",
    "model/MLmodel", "model/model.pkl", "model/requirements.txt",
    "model/conda.yaml", "model/python_env.yaml", "model/input_example.json",
    "model/serving_input_example.json",
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def prepare(work, download):
    repo = os.getenv("HF_MODEL_REPO", "").strip()
    version = os.getenv("MODEL_VERSION", "").strip()
    revision = os.getenv("HF_MODEL_REVISION", "").strip()
    token = os.environ.pop("HF_READ_TOKEN", "").strip()
    check(token, "Missing Space secret HF_READ_TOKEN")
    check(repo.lower() == REPO.lower(), "Check HF_MODEL_REPO against the approved repository")
    check(version == VERSION, "MODEL_VERSION differs from the approved release")
    check(re.fullmatch("[0-9a-f]{40}", revision), "HF_MODEL_REVISION needs the full model commit ID")
    folder = work / "model_package"
    folder.mkdir()
    prefix = f"releases/v{version}/model_package/"

    def fetch(name, expected):
        try:
            path = download(repo_id=REPO, filename=prefix + name, revision=revision,
                            endpoint="https://huggingface.co", token=token,
                            cache_dir=str(work / "cache"))
            data = Path(path).read_bytes()
        except Exception as exc:
            raise RuntimeError(f"Download failed for {name} ({type(exc).__name__}). "
                               "Check read access, revision and network.") from None
        check(hashlib.sha256(data).hexdigest() == expected, f"Integrity failure: {name}")
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return data

    manifest = json.loads(fetch("manifest.json", DIGEST))
    check(manifest["algorithm"] == "sha256" and manifest["package_version"] == "1.0"
          and set(manifest["files"]) == FILES, "Unexpected release layout")
    for name in sorted(FILES):
        fetch(name, manifest["files"][name])
    meta = json.loads((folder / "metadata.json").read_bytes())
    check(str(meta["model_version"]) == version, "Model version mismatch")
    print(f"Verified manifest and {len(FILES)} files for v{version}")
    return folder


def application(folder):
    os.environ.update(MODEL_SOURCE="package", MODEL_PACKAGE_DIR=str(folder.resolve()))
    from fastapi.responses import RedirectResponse
    from src.api import app
    app.description = "Educational engine classification demo. Use non-sensitive sample readings only."

    @app.get("/", include_in_schema=False)
    def homepage():
        return RedirectResponse("/docs")

    return app


if __name__ == "__main__":
    import uvicorn
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory(prefix="engine-") as work:
        package = prepare(Path(work), hf_hub_download)
        # FastAPI's lifespan checks approval, feature order and three sample predictions.
        uvicorn.run(application(package), host="0.0.0.0", port=7860, access_log=False)

# Deploy the engine API to a public Docker Space

Extract this archive directly into your predictive-maintenance repository. It adds deployment files only. Leave the original Dockerfile, .dockerignore and CI workflows intact. Use a dedicated Docker Space. This kit serves the backend only. Public visitors can call the API, see the six source files and see model/run identifiers returned by your existing API. Never submit private sensor data. No user authentication or usage limits are added.

## First deployment from Windows CMD

Run from the project root on a branch containing the restored Docker CI. The preview reads the existing model pins in .github/workflows/docker-ci.yml. It creates a new temporary folder outside the repository on every run.

```cmd
python deployment\huggingface\prepare_space.py --preview
```

Open the printed folder and review every file, including both Python files inside src. Only these six files go into the public Space.

- README.md (Space settings, replaces the starter README)
- Dockerfile (cloud variant)
- requirements-serving.txt (from your repository)
- startup.py
- src/api.py (from your repository)
- src/verify_package.py (from your repository)

In the Space, open Files and versions, Add file, Upload files. Drag the contents of the preview folder into the upload area. Check that README.md and Dockerfile are at the root and the two src files retain their paths. Commit the files together. Never upload the whole GitHub project or the ZIP. The preview excludes weights, model examples, approval files, local databases and credentials. Review the source yourself for any project-specific details before making it public.

## Startup and verification

In Space Settings, HF_READ_TOKEN is a private secret with read permission only for the model. HF_MODEL_REPO is Ansh0410/predictive-maintenance-engine-classifier, MODEL_VERSION is 1 and HF_MODEL_REVISION is the full 40-character model repository commit. Use the exact revision from GitHub Docker CI. The manifest checksum in startup.py must independently match the approved export. Do not replace it just to bypass a failure.

Look at the Space build logs for installation errors and runtime logs for successful manifest and prediction checks. The Space rebuilds on code commits. Restart after changing model settings. Files in temporary storage are downloaded again on cold start. Uvicorn listens on port 7860. Open the app directly in a new tab to find its https://...hf.space URL. The root opens Swagger. GET /health should return ready. The following test uses your local model_package and sends only the three demonstration readings to the API. Replace the example host.

```cmd
python deployment\huggingface\check_space.py https://your-space-host.hf.space
```

For your local Streamlit frontend in the same CMD window, set ENGINE_API_URL to the direct app URL without /docs and restart Streamlit.

```cmd
set "ENGINE_API_URL=https://your-space-host.hf.space"
python -m streamlit run frontend\app.py --server.address 127.0.0.1
```

## Optional GitHub publishing after the first deployment

Commit deployment/huggingface, DEPLOY-SPACE.md and .github/workflows/deploy-hf.yml via a pull request. The automatic publication switch starts off. Review all changes to these files, the serving requirements and the two src files before merging. The workflow publishes these six files to an existing public Docker Space and replaces matching paths. Unrelated Space files remain. The workflow never changes your Space settings.

1. Set GitHub Actions repository variable HF_SPACE_ID to the exact owner/Space-name, including case. This kit expects owner Ansh0410.
2. Create a separate fine-grained token with read and write access only to that Space. Save it as the GitHub Actions secret HF_SPACE_WRITE_TOKEN. Never use a model write token or store it in the Space.
3. After both main push workflows pass on the same commit, select Actions, Publish engine API to Hugging Face, Run workflow, main. Check the Space runtime and run check_space.py. Publication success only confirms the upload. Hugging Face builds the cloud Dockerfile separately.
4. For automatic publication on future successful main pushes set GitHub variable ENABLE_SPACE_DEPLOY to true. Each CI completion can trigger the gate. The earlier job may skip publication while the other check is pending. Look for the publish step and a Space commit. Re-run manually if necessary. Set the variable to false to disable automatic publication.

For a new approved release update the version and independently verified digest in both startup.py and docker-ci.yml and coordinate the revision and version settings in the Space and GitHub. Use a staging Space for testing upgrades. To roll back restore the previous six files and matching model settings. A mismatch blocks startup.

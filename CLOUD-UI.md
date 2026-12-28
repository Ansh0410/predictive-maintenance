# Test the local Streamlit interface against the hosted engine API

Extract into the project root. This edition replaces frontend/app.py, frontend/check_ui.py and requirements-frontend.txt from the original starter. Save any local edits first. The new client, launcher and simulated tests belong in frontend.

In Windows Command Prompt with .venv active, run from the project directory.

```cmd
python -m pip install -r requirements-frontend.txt
python frontend\check_ui.py
python frontend\check_cloud_client.py
python frontend\run_cloud.py
```

The first two tests use simulated responses. The launcher sends three demonstration readings to the hosted Space. Use --check-only to stop before starting Streamlit. The launcher checks the original v1 release and may require updated reference results if you deploy a different champion. These reference values are used only for tests. The app displays the actual API response.

If prompted, enter a dedicated fine-grained token with read access only to Ansh0410/predictive-maintenance-api (Space). Never commit a token. The launcher uses an environment variable in the process and its child. It does not write the token to disk. Stop the process with Ctrl+C. Use only a trusted local computer.

Open http://127.0.0.1:8501 and check the displayed API host. If another Streamlit server occupies port 8501 stop it in its terminal first. For local Docker mode use python -m streamlit run frontend/app.py with ENGINE_API_URL unset.

HTTP 404 can indicate missing access, a renamed Space or the wrong host. Verify the direct .hf.space URL in Swagger. If the Space is waking up, wait for Running before retrying. For a mismatch, compare /model-info to the approved v1 export. Do not share passwords, tokens or request headers.

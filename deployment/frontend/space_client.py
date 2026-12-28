"""Keep the private Space credential on the Python server."""
import os
import requests

SPACE = "https://ansh0410-predictive-maintenance-api.hf.space"


def call(api, path, reading=None):
    if api != SPACE or path not in ("/health", "/predict"):
        raise ValueError("Unexpected destination.")
    token = os.getenv("ENGINE_SPACE_TOKEN", "").strip()
    if not token or not token.isascii() or not token.isprintable():
        raise ValueError("Check ENGINE_SPACE_TOKEN in Space secrets.")
    headers = {"X-HF-Authorization": "Bearer " + token} if token else {}
    try:
        response = requests.request("GET" if reading is None else "POST", api + path,
                                    headers=headers, json=reading, allow_redirects=False,
                                    timeout=(10,90) if api == SPACE else (2,10))
        status = response.status_code
        if status != 200:
            if status in (401,403,404) or 300 <= status < 400:
                raise PermissionError(f"HTTP {status}. Check Space access and the app URL.")
            if status == 422:
                raise ValueError("HTTP 422. Check all six readings.")
            raise ValueError(f"HTTP {status}. Check the service status and runtime logs.")
        data = response.json()
    except requests.RequestException:
        raise ValueError("API did not return readable JSON. Check connectivity and Space readiness.") from None
    if not isinstance(data,dict):
        raise ValueError("Unexpected API response.")
    return data

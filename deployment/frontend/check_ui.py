"""Run from project root with python check_ui.py. Uses simulated API responses."""
import os
from pathlib import Path
from unittest.mock import patch
import requests
from streamlit.testing.v1 import AppTest

os.environ["ENGINE_SPACE_TOKEN"]="offline-fixture"
app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30)
samples = [
    (1200, 3.2, 6.5, 2.1, 85, 92, .5588821),
    (1800, 2.1, 8.4, 1.5, 105, 110, .3501491),
    (900, 4.2, 5.8, 2.8, 78, 85, .4532878),
]
keys = "engine_rpm lub_oil_pressure fuel_pressure coolant_pressure lub_oil_temp coolant_temp".split()
def request(method, url, json, **kw):
    from unittest.mock import Mock
    assert url.startswith("https://ansh0410-predictive-maintenance-api.hf.space/")
    assert kw["headers"] == {"X-HF-Authorization":"Bearer offline-fixture"}
    assert not kw["allow_redirects"]
    if method == "GET":
        assert url.endswith("/health")
        data = dict(status="ready", model_version="1")
    else:
        assert method == "POST" and url.endswith("/predict")
        row = next(row for row in samples if dict(zip(keys, row)) == json)
        p = row[-1]
        data = dict(model_version="1", promotion_run_id="test", threshold=.45958396792411804,
                    probability_class_1=p, predicted_class=int(p >= .45958396792411804))
    response = Mock(status_code=200)
    response.json.return_value = data
    return response

with patch("requests.request", side_effect=request):
    app.run()
    assert not app.exception
    for i, label in enumerate([1, 0, 0]):
        app.selectbox[0].select(f"Engine {i+1}").run()
        next(b for b in app.button if b.label=="Predict condition").click().run()
        assert not app.exception and not app.error
        assert app.session_state["result"][1]["predicted_class"] == label
    app.number_input[0].set_value(1000.).run()
    assert "result" not in app.session_state
    next(b for b in app.button if b.label=="Reset").click().run()
    assert app.number_input[0].value == 900.
with patch("requests.request", side_effect=requests.ConnectionError()):
    next(b for b in app.button if b.label=="Refresh API").click().run()
    assert app.error and not app.exception
print("PASS: Three POST requests, class results, input changes, reset and offline handling")

# A missing credential must never prompt visitors to type a token.
os.environ.pop("ENGINE_SPACE_TOKEN")
with patch("requests.request") as http:
    empty = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
    assert empty.warning and not empty.exception and not http.called
os.environ["ENGINE_SPACE_TOKEN"]="offline-fixture"
with patch("requests.request") as http:
    http.return_value.status_code = 403
    blocked = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
    assert blocked.error and "403" in blocked.error[0].value and not blocked.exception
print("PASS: Missing credential and denied access")

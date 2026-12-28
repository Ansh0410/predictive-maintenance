"""Offline test of private Space handling. No real token or network required."""
from unittest.mock import patch, Mock
import os
import run_cloud as c

def reply(method, url, headers, json, allow_redirects, **kw):
    assert not allow_redirects
    if not headers:
        return Mock(status_code=404)
    assert headers == {"X-HF-Authorization":"Bearer hf_fixture"}
    response = Mock(status_code=200)
    data = dict(model_name="EngineConditionClassifier", model_source="package", model_version="1",
                promotion_run_id=c.PROMOTION, threshold=c.THRESHOLD, positive_class=1,
                comparison_operator=">=", status="ready")
    if method=="POST":
        row=next(r for r in c.SAMPLES if dict(zip(c.KEYS,r[:6]))==json)
        data.update(probability_class_1=row[6],predicted_class=row[7])
    response.json.return_value=data
    return response

with patch.dict(os.environ, ENGINE_SPACE_TOKEN=""), patch("getpass.getpass",return_value="hf_fixture"), patch("requests.request",side_effect=reply) as http:
    c.verify()
    assert http.call_count==6
    try:
        c.call("http://127.0.0.1:8002","/health")
    except PermissionError:
        assert http.call_args.kwargs["headers"]=={}
    else:
        raise AssertionError
print("PASS simulated private Space authentication and credential isolation")

"""Compare a running Space with the local export without sending credentials."""
import json
import math
from pathlib import Path
import sys
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

def check(ok, text):
    if not ok:
        raise SystemExit(text)

if len(sys.argv) != 2:
    raise SystemExit("Supply the app URL, e.g. https://owner-space.hf.space")
url = urlsplit(sys.argv[1])
check(url.scheme == 'https' and url.netloc.endswith('.hf.space') and not url.username,
      'Use the direct HTTPS app URL ending in .hf.space')
base = 'https://' + url.netloc
def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = Request(base + path, data=body, headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=90) as response:
        return json.load(response)

root = Path(__file__).resolve().parents[2] / 'model_package'
def read(name):
    return json.loads((root / name).read_bytes())

meta = read("metadata.json")
cases = read("prediction_example.json")["examples"]
check(len(cases) == 3, "Expected three reference readings")
check(request('/health').get('status') == 'ready', 'Space is not ready')
info = request('/model-info')
check(info['model_source'] == 'package', 'Unexpected model source')
for key in ('model_version','model_name','training_run_id','promotion_run_id','evaluation_run_id','threshold'):
    check(info[key] == meta[key], 'Unexpected ' + key)
for i, case in enumerate(cases, 1):
    result = request('/predict', case['input'])
    expected = case['expected_output']
    score = result['probability_class_1']
    check(all(result[k] == meta[k] for k in ('model_version','threshold','promotion_run_id'))
          and math.isclose(score, expected['probability_class_1'], abs_tol=1e-6, rel_tol=0)
          and result['predicted_class'] == expected['predicted_class'] == int(score >= meta['threshold']),
          f'Engine {i} did not match the local export')
    print(f"PASS Engine {i} | score {score:.7f} | class {result['predicted_class']}")

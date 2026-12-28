---
title: Engine Condition API
emoji: ⚙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Engine condition API

Open the app to try Swagger. Use GET /health to check readiness, GET /model-info
for the loaded version and POST /predict for a single reading. Only submit
non-sensitive demonstration readings. Scores refer to class 1 in the training
data. This educational demo must not be used to make safety or maintenance decisions.

The model is fetched at startup from a private repository. Duplicating this
Space requires separate authorized access to the pinned model.

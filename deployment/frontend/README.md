---
title: Engine Condition Monitor
emoji: ⚙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Engine condition monitor

Use one of three reference engines or edit the six inputs. Choose **Predict condition** to send a reading to the FastAPI Space. The orange line marks the decision threshold supplied by the model. These scores are for education. Do not base real maintenance decisions on this demo.

## Deployment

Use a separate, blank Docker Space for this interface. Upload the six extracted files at the root. In the **frontend** Space settings add a secret called ENGINE_SPACE_TOKEN. Use a fine-grained token that can read the Ansh0410/predictive-maintenance-api Space. No model repository access is required. Keep the frontend private during testing. Visitors to a public frontend can request predictions through it.

The Docker build runs offline UI checks with simulated responses. To test the real service, select each example and predict. The original champion v1 gave scores of 55.89%, 35.01% and 45.33%, with classes 1, 0 and 0. Reference results only apply to that export.

If the API is waking up, open the backend Space and wait for Running before refreshing. A 401, 403 or 404 can indicate insufficient Space access or the wrong URL. Check the read token scope, the exact secret name and the backend hostname in space_client.py. Never paste credentials into the app, code or logs.

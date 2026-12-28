# Predictive maintenance · Engine condition classification

**Anshul Garg · Machine learning and MLOps capstone**

Can six sensor readings help flag an engine for inspection? This project trains five classifiers, evaluates a saved decision rule on held-out data, and serves the selected XGBoost pipeline through FastAPI and Streamlit.

On **2,931 test readings**, champion v1 identified **1,640 of 1,848 class 1 cases**. Lowering the decision threshold caught **83 additional cases** and generated **133 additional false alarms**. That trade-off is the central question for anyone considering this model for maintenance screening.

[**Launch live demo**](https://ansh0410-predictive-maintenance-ui.hf.space/) · [Walkthrough](#try-the-demo) · [Test results](#test-results) · [Architecture](#architecture) · [Run locally](#run-locally) · [Training and release](#training-and-release) · [CI runs](https://github.com/Ansh0410/predictive-maintenance/actions)

> **Scope** — This educational prototype classifies a single sensor snapshot. It does not estimate time to failure or remaining useful life. The project treats class 1 as the fault label for evaluation. Confirm the label definition and sensor units with the data provider before interpreting scores operationally.

## Try the demo

Open [**Engine Condition Monitor**](https://ansh0410-predictive-maintenance-ui.hf.space/) in your browser. The [FastAPI Space](https://huggingface.co/spaces/Ansh0410/predictive-maintenance-api) is the backend and may require separate access.

1. Select **Engine 1** and click **Predict condition**.
2. Expand **Reading and scores** to inspect the inputs, class 1 score and decision threshold.
3. Repeat with **Engine 3**. Its score sits just below the cutoff, so the result is class 0.

| Example | Expected class 1 score | Predicted class |
| --- | ---: | ---: |
| Engine 1 | 55.89% | 1 |
| Engine 2 | 35.01% | 0 |
| Engine 3 | 45.33% | 0 |

These reference predictions apply to champion v1. The API returns class 1 when the unrounded score is at least **0.45958396792411804**. The examples check that the deployed system behaves consistently. Model quality is measured separately on the test split.

## Test results

The training run selected a threshold on validation data to target **90% class 1 recall**. It achieved **90.04%** on validation. The evaluator then applied that saved threshold to test data without fitting the model again.

| Test metric | Default threshold 0.50 | Saved threshold ≈ 0.459584 |
| --- | ---: | ---: |
| ROC AUC | 0.7060 | 0.7060 |
| Class 1 recall | 84.25% | **88.74%** |
| Class 1 precision | 70.20% | 67.38% |
| Class 0 recall (specificity) | 38.97% | 26.69% |
| Class 1 F1 | 0.7659 | 0.7660 |
| Accuracy | 67.52% | 65.81% |
| Missed class 1 cases | 291 | **208** |
| False alarms | 661 | **794** |

### How to read the decision

| Actual label | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Class 0 | 289 | 794 |
| Class 1 | 208 | 1,640 |

The saved rule flagged 794 of 1,083 class 0 readings, a **73.31% false-positive rate**. A team acting on every alert would face a substantial inspection workload. ROC AUC stays the same because both columns use the same underlying scores.

**Approval history.** The initial 90% test recall requirement failed. After reviewing the result, the project set the acceptance minimum to 88% in [params.yaml](params.yaml). The same result then qualified for a **GO** recommendation under the revised rule. A person separately approved version 1 as champion. The threshold and predictions stayed unchanged.

Because the acceptance rule changed after seeing the test result, the GO decision is retrospective. A future release should set recall and false-alarm limits in advance and evaluate them on fresh, independently collected data.

## Architecture

### From data to an approved model

```mermaid
flowchart TD
    A["Engine CSV tracked by DVC"] --> B["Validate data and split rows"]
    B --> C["Validate split integrity"]
    C --> D["Train five classifiers"]
    D --> E["Compare validation runs in MLflow"]
    E --> F["Register a candidate"]
    F --> G["Resolve candidate version"]
    C --> H["Evaluate on test rows"]
    G --> H
    H --> I{"Acceptance criteria met?"}
    I -->|No| J["Record NO-GO and retain current champion"]
    I -->|Yes| K["Review results and request approval"]
    K -->|Approved| L["Assign champion alias"]
    L --> M["Export and verify model package"]
    M --> N["Versioned Hugging Face model repository"]
```

DVC tracks data, stage dependencies and parameters. MLflow records runs, reports, model versions and promotion history. Training a new model leaves the current champion in place until a reviewer approves a replacement.

### From a browser to a prediction

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Streamlit Space
    participant A as Uvicorn and FastAPI
    participant M as Model package
    A->>M: Load verified release at startup
    B->>S: Submit six readings
    S->>A: POST /predict over HTTPS
    A->>A: Validate fields and order features
    A->>M: Run preprocessing and XGBoost
    M-->>A: Class 1 score
    A->>A: Apply saved threshold
    A-->>S: Return score, threshold, class and version
    S-->>B: Display prediction
```

The frontend and backend run in separate Hugging Face Spaces. The Streamlit server handles backend authentication. The API Space downloads a pinned model release at startup and verifies it before serving requests. A prediction does not contact the developer's laptop or local MLflow registry.

| Component | Responsibility |
| --- | --- |
| [Streamlit frontend](deployment/frontend/) | Collect readings, submit requests and display scores |
| [FastAPI service](src/api.py) | Validate requests, load the pipeline and apply the decision rule |
| [Space startup](deployment/huggingface/startup.py) | Retrieve the pinned release and check its integrity |
| [Package verifier](src/verify_package.py) | Verify files, feature order and reference predictions |
| [Local Docker image](Dockerfile) | Include the exported package at build time for local testing |

## Data and experiments

The supplied engine dataset contains **19,535 rows** with six inputs and one binary target, `Engine Condition`. The inspected CSV contained no missing fields or duplicate full rows. Class 1 accounts for 12,317 rows and class 0 for 7,218.

| Sensor group | Features |
| --- | --- |
| Rotation | Engine rpm |
| Pressure | Lub oil pressure, Fuel pressure, Coolant pressure |
| Temperature | lub oil temp, Coolant temp |

The [split script](src/data_split.py) uses stratified random sampling with seed 42. The split checks verify that records are preserved and that the partitions do not overlap.

| Partition | Rows | Purpose |
| --- | ---: | --- |
| Training | 13,674 | Fit preprocessing and classifiers |
| Validation | 2,930 | Compare models and choose the decision threshold |
| Test | 2,931 | Evaluate the registered candidate at its saved threshold |

The [notebooks](notebooks/) explore sensor distributions, associations and redundancy. Exploratory analysis included the full dataset. Engine identifiers and timestamps were unavailable, so these row-level results cannot establish performance on unseen machines or future operating periods.

[Training](src/train_models.py) compares logistic regression, a decision tree, an optimized decision tree, random forest and XGBoost. The selected pipeline uses median imputation, no scaling and XGBoost with 200 estimators, maximum depth 3 and learning rate 0.05. MLflow retains historical runs and reports. The local `reports/latest_training/` directory holds the latest comparison.

## Run locally

The commands below use Windows Command Prompt from the repository root. Choose the path that matches your access. A Git clone alone does not include the private champion package, the author's MLflow database or DVC remote credentials.

### 1. Test the interface offline

```cmd
git clone https://github.com/Ansh0410/predictive-maintenance.git
cd predictive-maintenance
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-frontend.txt
python frontend\check_ui.py
python frontend\check_cloud_client.py
```

These tests use simulated responses. They exercise the interface and client error handling without needing a model or cloud credentials.

### 2. Use the hosted API

With access to the backend Space, run the [cloud launcher](frontend/run_cloud.py) in the same environment.

```cmd
python frontend\run_cloud.py
```

The launcher checks the reference examples before starting Streamlit. Open [localhost on port 8501](http://127.0.0.1:8501). For a private Space, use a dedicated read token when prompted. See [cloud client setup](CLOUD-UI.md).

### 3. Run the API in Docker

This route requires Linux containers on x86-64 and a trusted v1 export in `model_package/` at the project root. The approved release lives under `releases/v1/model_package/` in the [model repository](https://huggingface.co/Ansh0410/predictive-maintenance-engine-classifier). Access may be restricted. Use the approved revision and manifest, since the package contains a serialized Python model.

```cmd
docker build -t predictive-maintenance:local .
docker run -d --name engine-api -p 127.0.0.1:8002:8000 predictive-maintenance:local
python scripts\check_container.py
```

Open [Swagger UI](http://127.0.0.1:8002/docs). To connect the local Streamlit interface to this container, run the following in the frontend environment.

```cmd
set "ENGINE_API_URL=http://127.0.0.1:8002"
python -m streamlit run frontend\app.py
```

Stop the container with `docker stop engine-api`. See [Docker setup](DOCKER.md) for restart and verification commands.

### API example

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health` | Confirm the service is ready |
| GET | `/model-info` | Inspect the model source, version, features and threshold |
| POST | `/predict` | Classify one reading |

In Swagger UI, open **POST /predict**, choose **Try it out**, paste the Engine 1 example and select **Execute**.

```json
{
  "engine_rpm": 1200,
  "lub_oil_pressure": 3.2,
  "fuel_pressure": 6.5,
  "coolant_pressure": 2.1,
  "lub_oil_temp": 85,
  "coolant_temp": 92
}
```

For v1, expect HTTP 200 with `probability_class_1` near `0.5588821` and `predicted_class` equal to `1`. An empty JSON object should return HTTP 422.

## Training and release

Use a separate training environment with access to the DVC data remote. The recorded v1 environment used Python 3.15.3, MLflow 3.19.0, scikit-learn 1.10.0 and XGBoost 3.5.0. The [serving requirements](requirements-serving.txt) describe the CPU inference environment.

```cmd
python -m pip install -r requirements.txt
dvc pull
dvc dag
dvc repro train
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open [MLflow](http://127.0.0.1:5000) and inspect the **Predictive Maintenance** experiment. Expand **Model Comparison** to compare the five child runs. DVC may skip stages whose inputs are unchanged. Restoring data alone cannot recreate a missing MLflow run history.

1. **Select a candidate.** Register the chosen logged model as `EngineConditionClassifier` and assign its version the `candidate` alias.
2. **Evaluate.** Run `dvc repro evaluate` from another activated terminal. The resolver checks the current alias and writes a snapshot. If the snapshot and other inputs stay unchanged, DVC can skip evaluation. The evaluator checks dataset fingerprints and logs results in **Predictive Maintenance - Test Evaluation**.
3. **Review.** Run `python src\promote_model.py --preview`. Inspect the acceptance rules, false alarms and evaluation lineage. Only an authorized reviewer should run `python src\promote_model.py --approve`. Verify the assignment with `python src\promote_model.py --status`.
4. **Package.** Run `python src\export_champion.py --inspect`, then `python src\export_champion.py --export` and `python src\verify_package.py`. The export includes preprocessing, the classifier, decision rule, metadata, manifest and reference examples.
5. **Release.** Review [the upload script](src/upload_champion.py) and publish the approved package to the model repository. Update the pinned release, revision and trusted digest for CI and the backend Space together. Verify the deployed version and example predictions after restart.

In registry mode, the API checks the MLflow champion alias. In package mode, the API serves a fixed export. Changing the alias alone leaves the deployed model unchanged.

## Automation and deployment

| Workflow | When it runs | What it checks or publishes |
| --- | --- | --- |
| [Predictive Maintenance CI](.github/workflows/ci.yml) | Pull requests to main and configured pushes | API tests with a simulated champion, validation scenarios and synthetic split checks |
| [Champion Docker CI](.github/workflows/docker-ci.yml) | Pushes to main or manual runs on main | Download the pinned champion, verify files, build the image and test predictions over HTTP |
| [Space publishing](.github/workflows/deploy-hf.yml) | Manual or opt-in after successful main checks | Publish backend files to an eligible public Docker Space |

The publishing helper expects a public backend Space. A private backend requires a compatible deployment process. The frontend has its own [Space deployment guide](deployment/frontend/README.md). See [backend deployment](DEPLOY-SPACE.md) for the six-file bundle and startup settings.

Keep access tokens in the relevant GitHub or Space secrets. The frontend needs access to the API, while the backend needs access to the model release. Keep local databases, credentials and model binaries out of Git.

## Review the implementation

- **Data checks** — [Raw data validation](src/data_validation.py) · [Split validation](src/validate_splits.py) · [Automated tests](tests/)
- **Reproducibility** — [DVC stages](dvc.yaml) · [Locked dependencies](dvc.lock) · [Parameters](params.yaml)
- **Model governance** — [Candidate evaluation](src/evaluate_registered_model.py) · [Manual promotion](src/promote_model.py) · [Champion export](src/export_champion.py)
- **Serving checks** — [Registry and package comparison](src/compare_apis.py) · [Container tests](scripts/check_container.py) · [Space checks](deployment/huggingface/check_space.py)

**Next experiment.** Agree on an acceptable false-alarm budget with maintenance teams, collect time-stamped readings with engine IDs, then compare models on later observations from separate engines. Report both missed faults and inspections generated per 100 readings.

# Run the engine API with Docker Desktop

Use Linux containers on an x86-64 machine. Extract these files into the project root alongside src and model_package. The kit uses the existing dual-mode src/api.py and src/verify_package.py. Supply your own trusted model_package from export_champion.py. This ZIP contains no model, database or training data.

## Build from Windows Command Prompt

Run the commands from the project root with your existing virtual environment active.

```cmd
docker version
docker info --format "{{.OSType}}/{{.Architecture}}"
python src\verify_package.py
docker build -t predictive-maintenance:local .
```

The Dockerfile copies the model into the image. The build checks every file against the manifest and runs the reference examples. Use a trusted export only. Anyone with access to the image can extract its model and metadata. Keep it local until you have reviewed the contents for sharing.

## Run and test

```cmd
docker run -d --name engine-api -p 127.0.0.1:8002:8000 predictive-maintenance:local
python scripts\check_container.py
docker ps
docker logs engine-api
```

Open http://127.0.0.1:8002/docs for Swagger UI. The script waits up to 90 seconds for startup and compares responses with the local export. This tests the API over HTTP. Check docker ps separately to verify the container port mapping. Docker may show health as starting until its first probe.

## Stop and restart

```cmd
docker stop engine-api
docker start engine-api
```

To replace this container after a new build, stop it and run docker rm engine-api before repeating docker run. This removes that container. The local export and image remain. Changing the MLflow champion requires exporting again, checking dependency compatibility and rebuilding the image. A GitHub runner will need a separate way to obtain the package.

## Troubleshooting

- If the Docker server is unavailable, start Docker Desktop and wait for its Linux engine.
- If host port 8002 is busy, replace 8002 with 8003 in docker run and use python scripts\check_container.py --port 8003.
- If the build fails during model loading, review the first error and the model's recorded Python and package versions. Keep the verification step enabled.

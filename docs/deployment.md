# Deployment Guide

## Local Development

1. Copy `.env.example` to `.env`.
2. Set `GOOGLE_API_KEY` if Gemini-backed embeddings and generation are required.
3. Start the backend:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
uvicorn app.main:app --reload
```

4. Start the frontend:

```bash
cd frontend
npm install
npm run dev
```

5. Open `http://localhost:3000`.

## Docker Compose

```bash
docker compose up --build
```

Backend: `http://localhost:8000`

Frontend: `http://localhost:3000`

## Render

Create two services:

- Web service `rag-api`
  - Runtime: Docker
  - Dockerfile: `Dockerfile`
  - Health check path: `/health`
  - Add `GOOGLE_API_KEY`, `VECTOR_STORE=chroma`, `CORS_ORIGINS=https://<frontend>.onrender.com`

- Web service `rag-frontend`
  - Root directory: `frontend`
  - Runtime: Docker
  - Add `NEXT_PUBLIC_API_BASE_URL=https://<api>.onrender.com`

Attach a persistent disk to the API service at `/app/storage`.

## Railway

1. Create a new project from the repository.
2. Add an API service using the root Dockerfile.
3. Add a frontend service using `frontend/Dockerfile`.
4. Configure:

```text
GOOGLE_API_KEY=<secret>
VECTOR_STORE=chroma
NEXT_PUBLIC_API_BASE_URL=https://<api-service>.up.railway.app
```

5. Add a volume for `/app/storage`.

## Kubernetes

Build and push images:

```bash
docker build -t <registry>/rag-assistant-api:latest .
docker build -t <registry>/rag-assistant-frontend:latest ./frontend
docker push <registry>/rag-assistant-api:latest
docker push <registry>/rag-assistant-frontend:latest
```

Update image names in `k8s/api.yaml` and `k8s/frontend.yaml`, then apply:

```bash
kubectl create secret generic rag-api-secrets --from-literal=GOOGLE_API_KEY=<secret>
kubectl create configmap rag-api-config --from-literal=VECTOR_STORE=chroma
kubectl apply -f k8s/api.yaml
kubectl apply -f k8s/frontend.yaml
```

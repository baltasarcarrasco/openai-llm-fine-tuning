# Docker Deployment Guide

This directory contains Docker configurations for deploying fine-tuned OpenAI models.

## Quick Start

### 1. Basic Deployment

Deploy the API service only:

```bash
# Build and run
docker-compose up -d

# Check logs
docker-compose logs -f api

# Stop
docker-compose down
```

The API will be available at `http://localhost:8000`

### 2. With Cache (Redis)

Deploy with Redis for caching:

```bash
docker-compose --profile with-cache up -d
```

### 3. With Database (PostgreSQL)

Deploy with PostgreSQL for experiment tracking:

```bash
docker-compose --profile with-db up -d
```

### 4. Full Stack (API + Redis + PostgreSQL + Nginx)

```bash
docker-compose --profile with-cache --profile with-db --profile with-proxy up -d
```

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=your-api-key-here

# Optional
OPENAI_ORG_ID=your-org-id
API_PORT=8000
LOG_LEVEL=INFO
ENVIRONMENT=production

# Database (if using --profile with-db)
POSTGRES_DB=finetuning
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your-secure-password

# Redis (if using --profile with-cache)
REDIS_PORT=6379
```

### Load Models on Startup

Set the `DEFAULT_MODELS` environment variable:

```env
DEFAULT_MODELS=ft:gpt-3.5-turbo:org:suffix:id1,ft:gpt-4o-mini:org:suffix:id2
```

## Using the API

### Health Check

```bash
curl http://localhost:8000/health
```

### List Models

```bash
curl http://localhost:8000/models
```

### Load a Model

```bash
curl -X POST "http://localhost:8000/models/load?model_id=ft:gpt-3.5-turbo:org:suffix:id&alias=my-model"
```

### Generate Completion

```bash
curl -X POST "http://localhost:8000/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-model",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ],
    "temperature": 0.7,
    "max_tokens": 150
  }'
```

### Streaming Completion

```bash
curl -X POST "http://localhost:8000/chat/completions/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-model",
    "messages": [
      {"role": "user", "content": "Tell me a story"}
    ],
    "stream": true
  }'
```

## Jupyter Notebook Environment

Run Jupyter notebooks in a containerized environment:

```bash
# Build and run
docker build -f docker/Dockerfile.notebook -t openai-finetuning-notebook .
docker run -p 8888:8888 -v $(pwd):/workspace -e OPENAI_API_KEY=$OPENAI_API_KEY openai-finetuning-notebook

# Access at http://localhost:8888
```

## Production Deployment

### 1. Use Nginx Reverse Proxy

Enable the Nginx profile for load balancing and SSL:

```bash
docker-compose --profile with-proxy up -d
```

### 2. Configure SSL

Add your SSL certificates to `docker/nginx-certs/`:

```bash
# Copy certificates
cp fullchain.pem docker/nginx-certs/
cp privkey.pem docker/nginx-certs/

# Update nginx.conf to enable HTTPS server block
```

### 3. Scale API Services

Scale the API to multiple instances:

```bash
docker-compose up -d --scale api=3
```

### 4. Resource Limits

Add resource limits to `docker-compose.yml`:

```yaml
services:
  api:
    # ...
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 2G
        reservations:
          cpus: '1'
          memory: 1G
```

## Monitoring

### View Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f api

# Last 100 lines
docker-compose logs --tail=100 api
```

### Container Stats

```bash
docker stats
```

### Health Check

```bash
# API health
curl http://localhost:8000/health

# Container health
docker ps
```

## Troubleshooting

### API won't start

1. Check logs: `docker-compose logs api`
2. Verify environment variables in `.env`
3. Ensure OPENAI_API_KEY is set
4. Check port 8000 is not in use

### Out of memory

1. Increase Docker memory limit
2. Add resource limits in docker-compose.yml
3. Reduce concurrent requests

### Connection refused

1. Check if container is running: `docker ps`
2. Verify port mapping: `docker-compose ps`
3. Check firewall settings

## Clean Up

### Stop and remove containers

```bash
docker-compose down
```

### Remove volumes (deletes data)

```bash
docker-compose down -v
```

### Remove images

```bash
docker-compose down --rmi all
```

### Full cleanup

```bash
docker-compose down -v --rmi all
docker system prune -a
```

## Building for Different Architectures

### ARM64 (Apple Silicon, AWS Graviton)

```bash
docker buildx build --platform linux/arm64 -t openai-finetuned-api:arm64 -f docker/Dockerfile .
```

### AMD64 (Intel/AMD)

```bash
docker buildx build --platform linux/amd64 -t openai-finetuned-api:amd64 -f docker/Dockerfile .
```

### Multi-platform

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t openai-finetuned-api:latest -f docker/Dockerfile .
```

## Docker Hub

### Tag and push

```bash
docker tag openai-finetuned-api:latest yourusername/openai-finetuned-api:latest
docker push yourusername/openai-finetuned-api:latest
```

## Kubernetes Deployment

See `k8s/` directory for Kubernetes manifests (coming soon).

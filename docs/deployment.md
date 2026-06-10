# SmartSpace — Deployment Guide

## Production Checklist

Before deploying to production, complete every item in this list:

- [ ] Set `SECRET_KEY` to a cryptographically random value: `python -c "import secrets; print(secrets.token_hex(32))"`
- [ ] Set `ADMIN_PASSWORD` to a strong password
- [ ] Set `DATABASE_URL` to a PostgreSQL connection string
- [ ] Configure `POSTGRES_PASSWORD` to a strong value
- [ ] Point `BACKEND_URL` to the publicly accessible backend address
- [ ] Place the stack behind a TLS-terminating reverse proxy (nginx/Traefik)
- [ ] Set up automated database backups
- [ ] Configure log aggregation
- [ ] Set resource limits in `docker-compose.yml` (already included)

---

## Docker Compose Deployment

### Prerequisites

- Linux server with Docker 20.10+ and Docker Compose 2.0+
- Minimum 2 GB RAM, 2 vCPU
- Ports 8000 and 8501 available (or use a reverse proxy)

### Steps

```bash
# 1. Copy project files to server
scp -r ./smartspace user@server:/opt/smartspace

# 2. SSH into server
ssh user@server
cd /opt/smartspace

# 3. Configure environment
cp .env.example .env
nano .env  # Set SECRET_KEY, ADMIN_PASSWORD, POSTGRES_PASSWORD

# 4. Pull images or build
docker compose pull         # if using pre-built images from registry
docker compose up --build -d  # if building on server

# 5. Verify all services are healthy
docker compose ps

# 6. Confirm admin user was created
docker compose logs backend | grep "Admin user"

# 7. Run database migrations (optional — app uses create_all by default)
docker compose exec backend alembic upgrade head
```

### Updating

```bash
cd /opt/smartspace
git pull origin main
docker compose up --build -d --remove-orphans
docker image prune -f
```

---

## Nginx Reverse Proxy

Place the frontend at a domain root and proxy the API:

```nginx
# /etc/nginx/sites-available/smartspace

server {
    listen 80;
    server_name smartspace.example.com;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl;
    server_name smartspace.example.com;

    ssl_certificate     /etc/letsencrypt/live/smartspace.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/smartspace.example.com/privkey.pem;

    # Streamlit dashboard
    location / {
        proxy_pass         http://localhost:8501;
        proxy_http_version 1.1;
        proxy_set_header   Upgrade $http_upgrade;
        proxy_set_header   Connection "upgrade";
        proxy_set_header   Host $host;
        proxy_set_header   X-Real-IP $remote_addr;
        proxy_read_timeout 86400;
    }

    # FastAPI backend
    location /api/ {
        proxy_pass         http://localhost:8000;
        proxy_http_version 1.1;
        proxy_set_header   Host $host;
        proxy_set_header   X-Real-IP $remote_addr;
        proxy_set_header   X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header   X-Forwarded-Proto $scheme;
    }
}
```

After configuring nginx, update `.env`:
```
BACKEND_URL=https://smartspace.example.com/api
```
And update `CORS` origins in `backend/main.py` to include your domain.

---

## SSL/TLS with Let's Encrypt

```bash
apt install certbot python3-certbot-nginx
certbot --nginx -d smartspace.example.com
# Auto-renew is set up by certbot automatically
```

---

## PostgreSQL Backup

### Manual backup

```bash
docker compose exec db pg_dump -U smartspace smartspace > backup_$(date +%Y%m%d).sql
```

### Automated daily backup (cron)

```bash
# Add to crontab: crontab -e
0 2 * * * cd /opt/smartspace && docker compose exec -T db pg_dump -U smartspace smartspace | gzip > /backups/smartspace_$(date +\%Y\%m\%d).sql.gz
# Retain 30 days
0 3 * * * find /backups -name "smartspace_*.sql.gz" -mtime +30 -delete
```

### Restore from backup

```bash
gunzip < backup_20240115.sql.gz | docker compose exec -T db psql -U smartspace smartspace
```

---

## Monitoring

### Container health

```bash
docker compose ps          # All container states
docker stats               # Live CPU/memory per container
docker compose logs -f --tail=100 backend  # Backend logs
```

### Application metrics

The `/api/health` endpoint is suitable for uptime monitoring:

```bash
# Simple uptime check
curl -sf http://localhost:8000/api/health || alert "SmartSpace backend down"
```

Configure this in your monitoring tool (UptimeRobot, Pingdom, Datadog, etc.).

### Log aggregation

For production, redirect logs to a centralised system:

```yaml
# In docker-compose.yml, add to each service:
logging:
  driver: "json-file"
  options:
    max-size: "10m"
    max-file: "3"
```

Or use Loki + Grafana by adding a Promtail sidecar.

---

## Scaling

### Horizontal scaling (backend)

The FastAPI backend is stateless (all state in PostgreSQL). Scale horizontally with a load balancer:

```yaml
# docker-compose.yml
backend:
  deploy:
    replicas: 3
```

Use nginx upstream with `least_conn` strategy to distribute requests.

### Vertical scaling (database)

For high-traffic deployments, tune PostgreSQL:
```sql
-- postgresql.conf
max_connections = 200
shared_buffers = 256MB
effective_cache_size = 1GB
work_mem = 4MB
```

### ML training isolation

Run training jobs on a separate worker container to prevent CPU contention with inference:

```bash
docker compose run --rm backend python scripts/run_training.py --model all
```

---

## CI/CD (GitHub Actions)

The included `.github/workflows/ci.yml` pipeline:

1. **Lint** — ruff format and lint checks
2. **Test** — pytest with coverage against SQLite
3. **Build** — Docker images pushed to GitHub Container Registry
4. **Deploy** — SSH into production server and `docker compose up`

### Required GitHub Secrets

| Secret | Description |
|---|---|
| `DEPLOY_HOST` | Production server IP or hostname |
| `DEPLOY_USER` | SSH username |
| `DEPLOY_SSH_KEY` | Private SSH key (ed25519 recommended) |

### Setting up SSH deployment key

```bash
# Generate key pair (on local machine)
ssh-keygen -t ed25519 -f ~/.ssh/smartspace_deploy -C "smartspace-ci"

# Add public key to server
ssh-copy-id -i ~/.ssh/smartspace_deploy.pub user@server

# Add private key to GitHub Secrets as DEPLOY_SSH_KEY
cat ~/.ssh/smartspace_deploy
```

---

## Security Hardening

| Concern | Mitigation |
|---|---|
| JWT secret exposure | Use env var, never commit to git; rotate annually |
| Admin default password | Change `ADMIN_PASSWORD` before first deployment |
| Database exposure | PostgreSQL port 5432 should not be publicly accessible; use Docker network isolation |
| CORS | Update allowed origins in `backend/main.py` to match your actual domain |
| Container privileges | Both service containers run as non-root user (uid 1001) |
| Dependency vulnerabilities | Run `pip audit` regularly; GitHub Dependabot on the repo |
| SQL injection | All queries use SQLAlchemy parameterised statements — no raw SQL |
| Password storage | bcrypt with work factor 12 (passlib default) |

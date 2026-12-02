# ServeBeforeSpoil Deployment Guide

## Option 1: Local Run

### 1A. One-Command Run with Docker Compose

From the repository root:

```bash
docker compose up --build
# or: make up
```

The backend Dockerfile copies the vendored raw CSVs (`backend/data/raw/`) and builds `orders.parquet` and `volunteers.parquet` during image build (`python -m app.engine.cleaning`).

- **Dashboard UI**: `http://localhost:3000`
- **FastAPI Swagger Docs**: `http://localhost:8000/docs`

Stop and remove containers with:

```bash
docker compose down
# or: make down
```

### 1B. Native Local Run (Without Docker)

From the repository root:

```bash
make setup
make data
```

Then run the backend and frontend in separate terminals:

```bash
make dev-backend
make dev-frontend
```

- **Dashboard UI**: `http://localhost:5173`
- **FastAPI Swagger Docs**: `http://localhost:8000/docs`

> **Note:** Even if `make data` is skipped, the backend automatically generates the Parquet files from `backend/data/raw/` on first request and logs a warning.

---

## Option 2: Free Cloud Hosting Fallback (Render + Vercel / Netlify)

If you do not want to run Docker, you can deploy the backend to **Render** (free tier) and the frontend to **Vercel** or **Netlify** (free tier).

### 1. Deploy Backend on Render
1. Push your repository to GitHub (the raw FoodGo CSVs are vendored in `backend/data/raw/`, so no external data fetch is required).
2. In Render, click **New + -> Web Service** and connect your repository.
3. Configure:
   - **Root Directory**: `backend`
   - **Runtime**: `Python 3`
   - **Build Command**:
     ```bash
     pip install -r requirements.txt && python -m app.engine.cleaning
     ```
   - **Start Command**:
     ```bash
     uvicorn app.main:app --host 0.0.0.0 --port $PORT
     ```
4. Note your Render service URL (e.g., `https://servebeforespoil-api.onrender.com`).
5. After deploying the frontend below, add an Environment Variable on Render:
   - `CORS_ORIGINS=https://your-app.vercel.app` (or your Netlify URL).

> **Note:** Render's free tier spins down after 15 minutes of inactivity; visit `<your-render-url>/health` 30–60 seconds before presenting to wake the service.

### 2. Deploy Frontend on Vercel (or Netlify)
1. Import the same GitHub repository in **Vercel** (or **Netlify**).
2. Configure:
   - **Root Directory** (Vercel) / **Base directory** (Netlify): `frontend`
   - **Framework Preset**: `Vite`
   - **Build Command**: `npm run build`
   - **Output Directory** (Vercel) / **Publish directory** (Netlify): `dist`
3. Add Environment Variable:
   - `VITE_API_BASE_URL=https://servebeforespoil-api.onrender.com` (no trailing slash).
4. Deploy and copy the live frontend URL back into Render's `CORS_ORIGINS`.

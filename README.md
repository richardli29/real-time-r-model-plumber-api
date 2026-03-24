# Real-Time R Model Inference on Databricks Classic Compute

Demonstrates a **synchronous request/response REST API** for R-based ML models running on a Databricks classic (non-serverless) cluster, using [R Plumber](https://www.rplumber.io/) and the [Databricks Driver Proxy](https://docs.databricks.com/en/driver-proxy.html).

This pattern is designed for workloads where:

- Models are written in **R** (not Python)
- **Serverless compute** is not available or not approved
- The interaction pattern requires **"send a request, get a response"** (real-time, not batch)

## Architecture

```
Client (curl / VOS / any HTTP client)
    │
    │  HTTPS + Bearer token
    ▼
Databricks Driver Proxy
    │
    │  Forwards to driver node
    ▼
R Plumber API (port 8080 on driver)
    │
    ├── /health        → health check
    ├── /model-info    → model metadata
    └── /score         → property valuation + reliability
            │
            ├── Stage 1: Regression Model (randomForest)
            │   └── Predicts baseline property value
            │
            └── Stage 2: Reliability Model (randomForest classifier)
                └── Predicts confidence level (High / Medium / Low)
```

The API runs on the **driver node** of a classic all-purpose cluster. External clients reach it through the Databricks Driver Proxy, which handles authentication and forwards requests.

## What's Included

| File | Description |
|------|-------------|
| `01_generate_data.r` | Databricks R notebook -- generates ~5,000 synthetic UK property records and writes to a Delta table |
| `02_train_and_log_models.r` | Databricks R notebook -- trains a regression model and a reliability classifier, logs both to MLflow |
| `03_serve_plumber_api.r` | Databricks R notebook -- loads models from MLflow, starts a Plumber REST API on port 8080 |
| `run_on_cluster.py` | Deployment script -- installs dependencies, trains models in-memory, and starts the API via the Command Execution API |
| `test_api.sh` | Test script -- sends curl requests to every endpoint and prints results |
| `init_install_packages.sh` | Cluster init script -- pre-installs R packages (`plumber`, `jsonlite`, `randomForest`, `caret`) |

## Prerequisites

- A Databricks workspace (AWS or Azure)
- [Databricks CLI](https://docs.databricks.com/en/dev-tools/cli/install.html) installed and authenticated
- Python 3.8+ (for the deployment script)
- `curl` (for testing)

## Configuration

Before running anything, identify the following values for your environment:

| Variable | Where to find it | Example |
|----------|-------------------|---------|
| `WORKSPACE_URL` | Your Databricks workspace URL (browser address bar) | `https://adb-1234567890.12.azuredatabricks.net` |
| `CLUSTER_ID` | Cluster detail page URL, or `databricks clusters list` | `0324-133145-u1r04kxs` |
| `ORG_ID` | The number after `/o/` in any workspace URL | `7474654706714892` |
| `PROFILE` | The name you chose when running `databricks auth login` | `my-profile` |
| `YOUR_EMAIL` | Your Databricks login email (for workspace notebook paths) | `user@example.com` |
| `PORT` | Port for the Plumber API (default `8080`, change if port is in use) | `8080` |

These values are used across the scripts:

- **`run_on_cluster.py`** -- accepts `--workspace`, `--cluster`, `--profile`, `--port` as CLI arguments (or reads from `DATABRICKS_WORKSPACE`, `DATABRICKS_CLUSTER_ID`, `DATABRICKS_PROFILE`, `API_PORT` environment variables)
- **`test_api.sh`** -- accepts positional arguments: `<workspace_url> <org_id> <cluster_id> [port] [profile]` (or reads from `DATABRICKS_WORKSPACE`, `ORG_ID`, `CLUSTER_ID`, `API_PORT`, `DATABRICKS_PROFILE` environment variables)
- **Notebook paths** (`02_train_and_log_models.r`, `03_serve_plumber_api.r`) -- auto-detect the current user at runtime, no manual edits needed

You can set these once in your shell to avoid repeating them:

```bash
export DATABRICKS_WORKSPACE="https://your-workspace.cloud.databricks.com"
export DATABRICKS_CLUSTER_ID="your-cluster-id"
export DATABRICKS_PROFILE="my-profile"
export ORG_ID="your-org-id"
export API_PORT="8080"
```

## Quick Start

### 1. Authenticate with Databricks CLI

```bash
databricks auth login --host $DATABRICKS_WORKSPACE --profile $DATABRICKS_PROFILE
```

### 2. Create a Classic Cluster

Create a single-node interactive cluster through the Databricks UI or CLI:

- **Runtime:** DBR 15.4 LTS (or any version with R support)
- **Node type:** A general-purpose instance with at least 4 cores and 16 GB RAM
- **Workers:** 0 (single-node / driver-only)
- **Auto-termination:** Disabled (the API needs the cluster to stay running)

Optionally, attach `init_install_packages.sh` as a cluster-scoped init script to pre-install R packages at startup.

### 3. Import and Run the Notebooks (Interactive Method)

Import the three `.r` files as Databricks notebooks (format: SOURCE, language: R):

```bash
YOUR_EMAIL="user@example.com"  # <-- replace with your Databricks login email
WORKSPACE_PATH="/Users/${YOUR_EMAIL}/hmrc-avm-demo"

databricks workspace mkdirs "$WORKSPACE_PATH" --profile $DATABRICKS_PROFILE

databricks workspace import "$WORKSPACE_PATH/01_generate_data" \
  --format SOURCE --language R --overwrite \
  --file 01_generate_data.r --profile $DATABRICKS_PROFILE

databricks workspace import "$WORKSPACE_PATH/02_train_and_log_models" \
  --format SOURCE --language R --overwrite \
  --file 02_train_and_log_models.r --profile $DATABRICKS_PROFILE

databricks workspace import "$WORKSPACE_PATH/03_serve_plumber_api" \
  --format SOURCE --language R --overwrite \
  --file 03_serve_plumber_api.r --profile $DATABRICKS_PROFILE
```

Then attach all three notebooks to your cluster and run them in order:

1. **`01_generate_data`** -- creates the `default.uk_properties` Delta table
2. **`02_train_and_log_models`** -- trains both models, logs to MLflow
3. **`03_serve_plumber_api`** -- starts the Plumber API (this cell blocks while the server runs)

### 3b. Automated Deployment (Alternative)

The `run_on_cluster.py` script handles everything in one command -- installs dependencies, trains models in memory, and starts the API:

```bash
python3 run_on_cluster.py \
  --workspace $DATABRICKS_WORKSPACE \
  --cluster $DATABRICKS_CLUSTER_ID \
  --profile $DATABRICKS_PROFILE \
  --port $API_PORT
```

> **Note:** The automated script trains models directly in the R session rather than loading from MLflow. For production use, the notebook-based approach with MLflow tracking is recommended.

### 4. Find Your Driver Proxy URL

The API is accessible at:

```
${DATABRICKS_WORKSPACE}/driver-proxy-api/o/${ORG_ID}/${DATABRICKS_CLUSTER_ID}/${API_PORT}/
```

To find your **ORG_ID**: open any page in your Databricks workspace and look at the URL -- the number after `/o/` is your org ID (e.g., in `https://...azuredatabricks.net/?o=1234567890`, the org ID is `1234567890`).

To find your **CLUSTER_ID**: open the cluster detail page -- the ID is in the URL, or run `databricks clusters list --profile $DATABRICKS_PROFILE`.

### 5. Test the API

```bash
bash test_api.sh $DATABRICKS_WORKSPACE $ORG_ID $DATABRICKS_CLUSTER_ID $API_PORT $DATABRICKS_PROFILE
```

Or test individual endpoints with curl:

```bash
# Get a token
TOKEN=$(databricks auth token --profile $DATABRICKS_PROFILE -o json | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
BASE=${DATABRICKS_WORKSPACE}/driver-proxy-api/o/${ORG_ID}/${DATABRICKS_CLUSTER_ID}/${API_PORT}

# Health check
curl -s "$BASE/health" -H "Authorization: Bearer $TOKEN" | python3 -m json.tool

# Score a property
curl -s -X POST "$BASE/score" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 3,
    "bathrooms": 2,
    "sqft": 1200,
    "garden_sqft": 300,
    "latitude": 51.5074,
    "longitude": -0.1278,
    "property_type": "terrace"
  }' | python3 -m json.tool
```

## API Reference

### `GET /health`

Returns the API status.

```json
{
    "status": "healthy",
    "timestamp": "2026-03-24T14:18:21Z",
    "runtime": "Databricks Classic Compute",
    "language": "R"
}
```

### `GET /model-info`

Returns metadata about the loaded models.

```json
{
    "regression": { "type": "randomForest.formula", "ntree": 200 },
    "reliability": { "type": "randomForest.formula", "ntree": 150, "classes": ["High", "Low", "Medium"] },
    "reference_properties_count": 5000
}
```

### `POST /score`

Scores a single property through the full AVM pipeline.

**Request body:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `bedrooms` | integer | yes | Number of bedrooms (1-6) |
| `bathrooms` | integer | yes | Number of bathrooms (1-4) |
| `sqft` | integer | yes | Floor area in square feet |
| `garden_sqft` | integer | no | Garden area in square feet (default: 0) |
| `latitude` | number | yes | Property latitude |
| `longitude` | number | yes | Property longitude |
| `property_type` | string | yes | One of: `detached`, `semi_detached`, `terrace`, `flat` |

**Response:**

```json
{
    "baseline_value": 496066,
    "reliability": "High",
    "reliability_probabilities": { "High": 0.94, "Low": 0.0, "Medium": 0.06 },
    "n_nearby_comparables": 139,
    "latency_ms": 23
}
```

## Performance

Observed on a single-node `m5.xlarge` cluster:

| Metric | Value |
|--------|-------|
| Server-side inference latency | 22-27 ms |
| Round-trip from same cloud region | ~50-100 ms |
| Round-trip from external network | ~500 ms |
| Models supported | Any R model (`randomForest`, `xgboost`, `glm`, custom) |

## Adapting for Your Models

To use this pattern with your own R models:

1. **Replace the synthetic data** in `01_generate_data.r` with your actual training data pipeline
2. **Replace the model training** in `02_train_and_log_models.r` with your model code -- any R model that supports `predict()` works
3. **Update the `/score` endpoint** in `03_serve_plumber_api.r` to match your input/output schema
4. **Scale the cluster** if needed -- for higher throughput, use a larger driver instance or add load balancing via an API gateway

## Production Considerations

- **API Gateway:** For production, front the Driver Proxy with Azure API Management or AWS API Gateway for rate limiting, caching, and public access control
- **Cluster uptime:** Set auto-termination to 0 (disabled) and use an instance pool to speed up restarts
- **Monitoring:** Add logging to the Plumber endpoints; write request/response metadata to a Delta table for observability
- **Model refresh:** To update models without downtime, retrain and save new models, then restart the Plumber API cell
- **Authentication:** The Driver Proxy requires a Databricks PAT or OAuth token -- integrate with your existing identity provider for production callers

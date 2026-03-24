#!/usr/bin/env python3
"""
Deploy the R Plumber AVM API onto a Databricks classic cluster.

Usage:
  python3 run_on_cluster.py --workspace <URL> --cluster <ID> --profile <PROFILE>

Or set environment variables:
  export DATABRICKS_WORKSPACE="https://your-workspace.cloud.databricks.com"
  export DATABRICKS_CLUSTER_ID="0101-123456-abcde123"
  export DATABRICKS_PROFILE="my-profile"
  python3 run_on_cluster.py
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def parse_args():
    p = argparse.ArgumentParser(description="Deploy R Plumber AVM API to a Databricks cluster")
    p.add_argument("--workspace", default=os.environ.get("DATABRICKS_WORKSPACE", ""),
                   help="Databricks workspace URL (or set DATABRICKS_WORKSPACE)")
    p.add_argument("--cluster", default=os.environ.get("DATABRICKS_CLUSTER_ID", ""),
                   help="Cluster ID (or set DATABRICKS_CLUSTER_ID)")
    p.add_argument("--profile", default=os.environ.get("DATABRICKS_PROFILE", ""),
                   help="Databricks CLI profile name (or set DATABRICKS_PROFILE)")
    p.add_argument("--port", type=int, default=int(os.environ.get("API_PORT", "8080")),
                   help="Port for the Plumber API (default: 8080)")
    return p.parse_args()


ARGS = parse_args()
WORKSPACE = ARGS.workspace.rstrip("/")
CLUSTER_ID = ARGS.cluster
PROFILE = ARGS.profile
API_PORT = ARGS.port

if not WORKSPACE or not CLUSTER_ID or not PROFILE:
    print("Error: --workspace, --cluster, and --profile are required.")
    print("Run with --help for usage.")
    sys.exit(1)


def get_token():
    result = subprocess.run(
        ["databricks", "auth", "token", "--profile", PROFILE, "-o", "json"],
        capture_output=True, text=True,
    )
    return json.loads(result.stdout)["access_token"]


def api_request(method, path, data=None, token=None):
    url = f"{WORKSPACE}{path}"
    body = json.dumps(data).encode() if data else None
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        error_body = e.read().decode() if e.fp else ""
        print(f"  HTTP {e.code}: {error_body[:1000]}")
        raise


def create_context(token):
    resp = api_request("POST", "/api/1.2/contexts/create",
                       {"clusterId": CLUSTER_ID, "language": "r"}, token)
    return resp["id"]


def execute_command(token, context_id, code):
    resp = api_request("POST", "/api/1.2/commands/execute", {
        "clusterId": CLUSTER_ID,
        "contextId": context_id,
        "language": "r",
        "command": code,
    }, token)
    cmd_id = resp["id"]
    print(f"  Command submitted: {cmd_id}")

    while True:
        status_resp = api_request(
            "GET",
            f"/api/1.2/commands/status?clusterId={CLUSTER_ID}&contextId={context_id}&commandId={cmd_id}",
            token=token,
        )
        status = status_resp.get("status", "")
        print(f"  [{time.strftime('%H:%M:%S')}] Status: {status}")

        if status in ("Finished", "Error", "Cancelled"):
            results = status_resp.get("results", {})
            result_type = results.get("resultType", "")
            print(f"  Result type: {result_type}")
            if results.get("data"):
                print(f"  Output: {str(results['data'])[:3000]}")
            if results.get("cause"):
                print(f"  Error: {str(results['cause'])[:3000]}")
            return status, results
        time.sleep(5)


def main():
    token = get_token()
    print("Token acquired.")

    print("\nCreating R execution context...")
    ctx = create_context(token)
    print(f"Context ID: {ctx}")

    # Resolve current user for experiment path
    print("\n=== Looking up MLflow runs via REST API ===")
    me = api_request("GET", "/api/2.0/preview/scim/v2/Me", token=token)
    username = me.get("userName", me.get("emails", [{}])[0].get("value", ""))
    experiment_path = f"/Users/{username}/hmrc-avm-demo/avm-experiment"
    print(f"  User: {username}")
    print(f"  Experiment: {experiment_path}")

    experiment = api_request(
        "GET",
        f"/api/2.0/mlflow/experiments/get-by-name?experiment_name={experiment_path}",
        token=token,
    )
    exp_id = experiment["experiment"]["experiment_id"]
    print(f"  Experiment ID: {exp_id}")

    runs_resp = api_request("POST", "/api/2.0/mlflow/runs/search", {
        "experiment_ids": [exp_id],
        "max_results": 10,
        "order_by": ["start_time DESC"],
    }, token)

    reg_run_id = None
    rel_run_id = None
    for run in runs_resp.get("runs", []):
        tags = {t["key"]: t["value"] for t in run.get("data", {}).get("tags", [])}
        name = tags.get("mlflow.runName", "")
        rid = run["info"]["run_id"]
        if "regression_valuation" in name and not reg_run_id:
            reg_run_id = rid
        if "reliability_scorer" in name and not rel_run_id:
            rel_run_id = rid
    print(f"  Regression run: {reg_run_id}")
    print(f"  Reliability run: {rel_run_id}")

    artifact_root = experiment["experiment"]["artifact_location"]

    # Cell 0: Install system deps and R packages
    print("\n=== Cell 0: Install dependencies ===")
    cell0 = """system("sudo apt-get update -qq && sudo apt-get install -y -qq libsodium-dev > /dev/null 2>&1")
cat("libsodium installed.\\n")
install.packages(c("plumber", "jsonlite"), repos = "https://cloud.r-project.org", quiet = TRUE)
library(plumber); library(jsonlite); library(randomForest)
cat("plumber:", as.character(packageVersion("plumber")), "\\n")"""
    status0, _ = execute_command(token, ctx, cell0)
    if status0 != "Finished":
        print("WARNING: Package install issue, continuing...")

    # Cell 1: Train models in-memory from Delta table (fast, avoids DBFS artifact issues)
    print("\n=== Cell 1: Train models in-memory ===")
    cell1 = """
library(SparkR)
library(randomForest)

df <- collect(sql("SELECT * FROM default.uk_properties"))
df$property_type <- as.factor(df$property_type)
cat("Loaded", nrow(df), "rows\\n")

set.seed(42)
regression_model <<- randomForest(
  sale_price ~ bedrooms + bathrooms + sqft + garden_sqft + latitude + longitude + property_type,
  data = df, ntree = 200, mtry = 3
)
cat("Regression model trained. OOB RMSE:", sqrt(regression_model$mse[200]), "\\n")

df$predicted_price <- predict(regression_model, df)
df$abs_residual <- abs(df$sale_price - df$predicted_price)
df$pct_error <- df$abs_residual / df$sale_price

haversine_km <- function(lat1, lon1, lat2, lon2) {
  R <- 6371; dlat <- (lat2 - lat1) * pi / 180; dlon <- (lon2 - lon1) * pi / 180
  a <- sin(dlat/2)^2 + cos(lat1*pi/180) * cos(lat2*pi/180) * sin(dlon/2)^2
  2 * R * asin(sqrt(a))
}

n_nearby <- numeric(nrow(df))
sd_nearby <- numeric(nrow(df))
for (i in 1:nrow(df)) {
  dists <- haversine_km(df$latitude[i], df$longitude[i], df$latitude, df$longitude)
  nearby <- which(dists < 2 & dists > 0)
  n_nearby[i] <- length(nearby)
  sd_nearby[i] <- if (length(nearby) > 1) sd(df$sale_price[nearby]) else 0
}
df$n_nearby <- n_nearby
df$sd_nearby_price <- sd_nearby
df$reliability <- factor(ifelse(df$pct_error < 0.10, "High",
                         ifelse(df$pct_error < 0.20, "Medium", "Low")))

reliability_model <<- randomForest(
  reliability ~ abs_residual + n_nearby + sd_nearby_price + sqft + bedrooms + property_type,
  data = df, ntree = 150, mtry = 3
)
cat("Reliability model trained. OOB accuracy:", 1 - reliability_model$err.rate[150, "OOB"], "\\n")

reference_properties <<- df[, c("latitude", "longitude", "sale_price", "predicted_price")]
cat("All models ready. Reference properties:", nrow(reference_properties), "\\n")
"""
    status1, _ = execute_command(token, ctx, cell1)
    if status1 != "Finished":
        print("FAILED to train models. Aborting.")
        sys.exit(1)

    # Cell 2: Define and start Plumber API (this will block)
    print("\n=== Cell 2: Start Plumber API on port 8080 ===")
    cell2 = r"""
library(plumber)
library(jsonlite)

haversine_km <- function(lat1, lon1, lat2, lon2) {
  R <- 6371
  dlat <- (lat2 - lat1) * pi / 180
  dlon <- (lon2 - lon1) * pi / 180
  a <- sin(dlat/2)^2 + cos(lat1*pi/180) * cos(lat2*pi/180) * sin(dlon/2)^2
  2 * R * asin(sqrt(a))
}

pr <- plumber::pr()

pr$handle("GET", "/health", function(req, res) {
  list(
    status = "healthy",
    timestamp = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ"),
    runtime = "Databricks Classic Compute",
    language = "R"
  )
})

pr$handle("GET", "/model-info", function(req, res) {
  list(
    regression = list(type = class(regression_model)[1], ntree = regression_model$ntree),
    reliability = list(type = class(reliability_model)[1], ntree = reliability_model$ntree,
                       classes = levels(reliability_model$y)),
    reference_properties_count = nrow(reference_properties)
  )
})

pr$handle("POST", "/score", function(req, res) {
  start_time <- proc.time()
  body <- jsonlite::fromJSON(req$postBody)

  input <- data.frame(
    bedrooms = as.integer(body$bedrooms),
    bathrooms = as.integer(body$bathrooms),
    sqft = as.integer(body$sqft),
    garden_sqft = as.integer(ifelse(is.null(body$garden_sqft), 0, body$garden_sqft)),
    latitude = as.numeric(body$latitude),
    longitude = as.numeric(body$longitude),
    property_type = factor(body$property_type, levels = c("detached", "semi_detached", "terrace", "flat")),
    stringsAsFactors = FALSE
  )

  baseline_value <- predict(regression_model, input)

  dists <- haversine_km(as.numeric(body$latitude), as.numeric(body$longitude),
                         reference_properties$latitude, reference_properties$longitude)
  nearby_idx <- which(dists < 2 & dists > 0)
  n_nearby <- length(nearby_idx)
  sd_nearby_price <- if (n_nearby > 1) sd(reference_properties$sale_price[nearby_idx]) else 0
  abs_residual <- abs(baseline_value) * 0.05

  rel_input <- data.frame(
    abs_residual = abs_residual, n_nearby = n_nearby, sd_nearby_price = sd_nearby_price,
    sqft = as.integer(body$sqft), bedrooms = as.integer(body$bedrooms),
    property_type = factor(body$property_type, levels = c("detached", "semi_detached", "terrace", "flat")),
    stringsAsFactors = FALSE
  )

  reliability_class <- as.character(predict(reliability_model, rel_input))
  reliability_probs <- predict(reliability_model, rel_input, type = "prob")
  elapsed <- (proc.time() - start_time)["elapsed"] * 1000

  list(
    baseline_value = round(as.numeric(baseline_value)),
    reliability = reliability_class,
    reliability_probabilities = as.list(round(reliability_probs[1, ], 3)),
    n_nearby_comparables = n_nearby,
    latency_ms = round(as.numeric(elapsed), 1)
  )
})

port <- {API_PORT}
cat(sprintf("Starting AVM Plumber API on 0.0.0.0:%d ...\\n", port))
pr$run(host = "0.0.0.0", port = port)
"""
    # This command will block (the server keeps running), so we submit and don't wait for finish
    resp = api_request("POST", "/api/1.2/commands/execute", {
        "clusterId": CLUSTER_ID,
        "contextId": ctx,
        "language": "r",
        "command": cell2,
    }, token)
    cmd_id = resp["id"]
    print(f"  Plumber server command submitted: {cmd_id}")
    print("  Waiting 15s for server to start...")
    time.sleep(15)

    # Check if it errored out quickly
    status_resp = api_request(
        "GET",
        f"/api/1.2/commands/status?clusterId={CLUSTER_ID}&contextId={ctx}&commandId={cmd_id}",
        token=token,
    )
    status = status_resp.get("status", "")
    print(f"  Server status: {status}")
    if status == "Running":
        print("  Plumber API is running!")
    elif status == "Error":
        results = status_resp.get("results", {})
        print(f"  Error: {results.get('cause', 'unknown')[:2000]}")
        sys.exit(1)
    else:
        print(f"  Status: {status}")
        if status_resp.get("results", {}).get("cause"):
            print(f"  Details: {status_resp['results']['cause'][:2000]}")

    print("\n=== API should be accessible at: ===")
    print(f"  {WORKSPACE}/driver-proxy-api/o/<ORG_ID>/{CLUSTER_ID}/{API_PORT}/")
    print(f"\n  (Find your org ID in any Databricks workspace URL after /o/)")


if __name__ == "__main__":
    main()

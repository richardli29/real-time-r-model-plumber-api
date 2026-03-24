# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Real-Time AVM Scoring API (R Plumber)
# MAGIC Starts a Plumber REST API on the driver node, accessible via the Databricks Driver Proxy.
# MAGIC
# MAGIC **Endpoints:**
# MAGIC - `GET  /health` -- Health check
# MAGIC - `GET  /model-info` -- Model metadata
# MAGIC - `POST /score` -- Score a single property (full AVM pipeline)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Models from MLflow Artifacts

# COMMAND ----------

library(mlflow)
library(randomForest)

username <- SparkR:::callJStatic("com.databricks.backend.daemon.driver.DBUtils",
                                  "getNotebookContext")$userName()$get()
experiment_path <- paste0("/Users/", username, "/hmrc-avm-demo/avm-experiment")
mlflow_set_experiment(experiment_path)

runs <- mlflow_search_runs(order_by = list("start_time DESC"))

reg_run_id <- NULL
rel_run_id <- NULL
for (i in 1:nrow(runs)) {
  tags <- runs[i, ]
  run_name <- tags$run_name
  if (!is.null(run_name) && !is.na(run_name)) {
    if (grepl("regression_valuation", run_name) && is.null(reg_run_id)) {
      reg_run_id <- runs$run_id[i]
    }
    if (grepl("reliability_scorer", run_name) && is.null(rel_run_id)) {
      rel_run_id <- runs$run_id[i]
    }
  }
}

cat("Regression run:", reg_run_id, "\n")
cat("Reliability run:", rel_run_id, "\n")

reg_artifact_dir <- mlflow_download_artifacts("regression_model", run_id = reg_run_id)
regression_model <- readRDS(file.path(reg_artifact_dir, "model.rds"))
cat("Regression model loaded.\n")

rel_artifact_dir <- mlflow_download_artifacts("reliability_model", run_id = rel_run_id)
reliability_model <- readRDS(file.path(rel_artifact_dir, "model.rds"))
cat("Reliability model loaded.\n")

ref_artifact_dir <- mlflow_download_artifacts("reference_data", run_id = rel_run_id)
reference_properties <- readRDS(file.path(ref_artifact_dir, "reference_properties.rds"))
cat("Reference data loaded:", nrow(reference_properties), "properties\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build and Start the Plumber API

# COMMAND ----------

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
    regression = list(
      type = class(regression_model)[1],
      ntree = regression_model$ntree
    ),
    reliability = list(
      type = class(reliability_model)[1],
      ntree = reliability_model$ntree,
      classes = levels(reliability_model$y)
    ),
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
    property_type = factor(body$property_type,
      levels = c("detached", "semi_detached", "terrace", "flat")),
    stringsAsFactors = FALSE
  )

  baseline_value <- predict(regression_model, input)

  dists <- haversine_km(
    as.numeric(body$latitude), as.numeric(body$longitude),
    reference_properties$latitude, reference_properties$longitude
  )
  nearby_idx <- which(dists < 2 & dists > 0)
  n_nearby <- length(nearby_idx)
  sd_nearby_price <- if (n_nearby > 1) sd(reference_properties$sale_price[nearby_idx]) else 0

  abs_residual <- abs(baseline_value) * 0.05

  rel_input <- data.frame(
    abs_residual = abs_residual,
    n_nearby = n_nearby,
    sd_nearby_price = sd_nearby_price,
    sqft = as.integer(body$sqft),
    bedrooms = as.integer(body$bedrooms),
    property_type = factor(body$property_type,
      levels = c("detached", "semi_detached", "terrace", "flat")),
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

port <- 8080
cat(sprintf("\nStarting AVM Plumber API on port %d...\n", port))
cat("Access via Driver Proxy at:\n")
cat(sprintf("  https://<WORKSPACE_URL>/driver-proxy-api/o/<ORG_ID>/<CLUSTER_ID>/%d/\n\n", port))

pr$run(host = "0.0.0.0", port = port)

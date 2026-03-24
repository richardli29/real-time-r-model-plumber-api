# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Train and Log AVM Models to MLflow
# MAGIC Trains a **regression** model (property valuation) and a **reliability** model (confidence scoring),
# MAGIC then logs both to the MLflow Model Registry.

# COMMAND ----------

library(SparkR)
library(mlflow)
library(randomForest)
install.packages("caret", repos = "https://cloud.r-project.org")
library(caret)

username <- SparkR:::callJStatic("com.databricks.backend.daemon.driver.DBUtils",
                                  "getNotebookContext")$userName()$get()
experiment_path <- paste0("/Users/", username, "/hmrc-avm-demo/avm-experiment")
mlflow_set_experiment(experiment_path)

df <- collect(sql("SELECT * FROM default.uk_properties"))
cat("Loaded", nrow(df), "rows\n")

df$property_type <- as.factor(df$property_type)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 1: Regression Model (Property Valuation)

# COMMAND ----------

features <- c("bedrooms", "bathrooms", "sqft", "garden_sqft",
              "latitude", "longitude", "property_type")

set.seed(42)
train_idx <- createDataPartition(df$sale_price, p = 0.8, list = FALSE)
train_data <- df[train_idx, ]
test_data  <- df[-train_idx, ]

rf_reg <- randomForest(
  sale_price ~ bedrooms + bathrooms + sqft + garden_sqft +
               latitude + longitude + property_type,
  data = train_data,
  ntree = 200,
  mtry = 3,
  importance = TRUE
)

print(rf_reg)

test_preds <- predict(rf_reg, test_data)
test_rmse  <- sqrt(mean((test_data$sale_price - test_preds)^2))
test_mae   <- mean(abs(test_data$sale_price - test_preds))
test_r2    <- 1 - sum((test_data$sale_price - test_preds)^2) /
                  sum((test_data$sale_price - mean(test_data$sale_price))^2)

cat(sprintf("Test RMSE: £%.0f | MAE: £%.0f | R²: %.3f\n", test_rmse, test_mae, test_r2))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Log regression model to MLflow

# COMMAND ----------

mlflow_start_run()
mlflow_set_tag("mlflow.runName", "regression_valuation")

mlflow_log_param("model_type", "randomForest")
mlflow_log_param("ntree", "200")
mlflow_log_param("mtry", "3")
mlflow_log_param("features", paste(features, collapse = ","))
mlflow_log_param("n_train", as.character(nrow(train_data)))

mlflow_log_metric("rmse", test_rmse)
mlflow_log_metric("mae", test_mae)
mlflow_log_metric("r2", test_r2)

model_path <- file.path(tempdir(), "regression_model")
dir.create(model_path, showWarnings = FALSE, recursive = TRUE)
saveRDS(rf_reg, file.path(model_path, "model.rds"), compress = TRUE)
mlflow_log_artifact(model_path)

cat("Regression model logged to MLflow\n")
mlflow_end_run()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 2: Reliability Model (Confidence Scoring)
# MAGIC Predicts how confident we are in the valuation based on the regression residuals
# MAGIC and spatial density of comparable properties.

# COMMAND ----------

df$predicted_price <- predict(rf_reg, df)
df$abs_residual <- abs(df$sale_price - df$predicted_price)
df$pct_error <- df$abs_residual / df$sale_price

haversine_km <- function(lat1, lon1, lat2, lon2) {
  R <- 6371
  dlat <- (lat2 - lat1) * pi / 180
  dlon <- (lon2 - lon1) * pi / 180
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

df$reliability <- ifelse(df$pct_error < 0.10, "High",
                  ifelse(df$pct_error < 0.20, "Medium", "Low"))
df$reliability <- as.factor(df$reliability)

cat("Reliability distribution:\n")
print(table(df$reliability))

# COMMAND ----------

rel_features <- c("abs_residual", "n_nearby", "sd_nearby_price",
                   "sqft", "bedrooms", "property_type")

set.seed(42)
rel_train_idx <- createDataPartition(df$reliability, p = 0.8, list = FALSE)
rel_train <- df[rel_train_idx, ]
rel_test  <- df[-rel_train_idx, ]

rf_rel <- randomForest(
  reliability ~ abs_residual + n_nearby + sd_nearby_price +
                sqft + bedrooms + property_type,
  data = rel_train,
  ntree = 150,
  mtry = 3,
  importance = TRUE
)

print(rf_rel)

rel_preds <- predict(rf_rel, rel_test)
rel_accuracy <- mean(rel_preds == rel_test$reliability)
cat(sprintf("Reliability model accuracy: %.1f%%\n", rel_accuracy * 100))
print(table(Predicted = rel_preds, Actual = rel_test$reliability))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Log reliability model to MLflow

# COMMAND ----------

mlflow_start_run()
mlflow_set_tag("mlflow.runName", "reliability_scorer")

mlflow_log_param("model_type", "randomForest_classifier")
mlflow_log_param("ntree", "150")
mlflow_log_param("mtry", "3")
mlflow_log_param("features", paste(rel_features, collapse = ","))
mlflow_log_param("n_train", as.character(nrow(rel_train)))

mlflow_log_metric("accuracy", rel_accuracy)

model_path <- file.path(tempdir(), "reliability_model")
dir.create(model_path, showWarnings = FALSE, recursive = TRUE)
saveRDS(rf_rel, file.path(model_path, "model.rds"), compress = TRUE)
mlflow_log_artifact(model_path)

ref_data_path <- file.path(tempdir(), "reference_data")
dir.create(ref_data_path, showWarnings = FALSE, recursive = TRUE)
ref_df <- df[, c("latitude", "longitude", "sale_price", "predicted_price")]
saveRDS(ref_df, file.path(ref_data_path, "reference_properties.rds"), compress = TRUE)
mlflow_log_artifact(ref_data_path)

cat("Reliability model logged to MLflow\n")
mlflow_end_run()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Verify models are in MLflow

# COMMAND ----------

runs <- mlflow_search_runs(order_by = list("start_time DESC"))
cat("Recent MLflow runs:\n")
print(runs[, c("run_id", "start_time", "status")])

cat("\nDone! Both models logged to MLflow.\n")
cat("Next: Run 03_serve_plumber_api to start the real-time API.\n")

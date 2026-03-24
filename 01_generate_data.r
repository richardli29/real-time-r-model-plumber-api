# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Generate Synthetic UK Property Data
# MAGIC Creates a realistic dataset of ~5,000 UK properties for the AVM demo.

# COMMAND ----------

set.seed(42)
n <- 5000

uk_cities <- data.frame(
  city = c("London", "London", "London", "Manchester", "Birmingham",
           "Leeds", "Bristol", "Edinburgh", "Cardiff", "Liverpool",
           "Sheffield", "Newcastle", "Nottingham", "Southampton", "Cambridge"),
  lat_center  = c(51.5074, 51.4620, 51.5255, 53.4808, 52.4862,
                   53.8008, 51.4545, 55.9533, 51.4816, 53.4084,
                   53.3811, 54.9783, 52.9548, 50.9097, 52.2053),
  lon_center  = c(-0.1278, -0.1066, -0.0877, -2.2426, -1.8904,
                   -1.5491, -2.5879, -3.1883, -3.1791, -2.9916,
                   -1.4701, -1.6178, -1.1581, -1.4044,  0.1218),
  price_mult  = c(1.8, 1.6, 1.7, 0.85, 0.80,
                   0.78, 1.05, 1.0, 0.75, 0.70,
                   0.68, 0.72, 0.73, 0.90, 1.30),
  stringsAsFactors = FALSE
)

city_idx <- sample(1:nrow(uk_cities), n, replace = TRUE,
                   prob = c(0.15, 0.10, 0.10, 0.10, 0.08,
                            0.07, 0.07, 0.06, 0.05, 0.05,
                            0.04, 0.04, 0.03, 0.03, 0.03))

property_types <- c("detached", "semi_detached", "terrace", "flat")
type_idx <- sample(1:4, n, replace = TRUE, prob = c(0.15, 0.25, 0.35, 0.25))

bedrooms   <- pmax(1, pmin(6, round(rnorm(n, mean = 3, sd = 1))))
bathrooms  <- pmax(1, pmin(4, round(rnorm(n, mean = 1.5, sd = 0.6))))
sqft       <- pmax(300, round(rnorm(n, mean = 900, sd = 300)))
garden_sqft <- ifelse(property_types[type_idx] == "flat", 0,
                      pmax(0, round(rnorm(n, mean = 400, sd = 200))))

latitude  <- uk_cities$lat_center[city_idx] + rnorm(n, 0, 0.05)
longitude <- uk_cities$lon_center[city_idx] + rnorm(n, 0, 0.05)

base_price <- 250000
price <- base_price *
  uk_cities$price_mult[city_idx] *
  (0.7 + 0.15 * bedrooms) *
  (0.9 + 0.1 * bathrooms) *
  (0.5 + 0.5 * sqft / 900) *
  (1 + garden_sqft / 5000) *
  ifelse(property_types[type_idx] == "detached",   1.3,
  ifelse(property_types[type_idx] == "semi_detached", 1.0,
  ifelse(property_types[type_idx] == "terrace",    0.85, 0.70)))

sale_price <- round(price * exp(rnorm(n, 0, 0.12)))

council_bands <- c("A","B","C","D","E","F","G","H")
band_idx <- pmin(8, pmax(1, round(sale_price / 80000)))
council_tax_band <- council_bands[band_idx]

properties <- data.frame(
  property_id    = paste0("PROP-", sprintf("%05d", 1:n)),
  city           = uk_cities$city[city_idx],
  bedrooms       = as.integer(bedrooms),
  bathrooms      = as.integer(bathrooms),
  sqft           = as.integer(sqft),
  garden_sqft    = as.integer(garden_sqft),
  latitude       = round(latitude, 6),
  longitude      = round(longitude, 6),
  property_type  = property_types[type_idx],
  council_tax_band = council_tax_band,
  sale_price     = sale_price,
  stringsAsFactors = FALSE
)

head(properties, 10)

# COMMAND ----------

library(SparkR)

spark_df <- createDataFrame(properties)

saveAsTable(spark_df, "default.uk_properties", mode = "overwrite")

cat("Written", nrow(properties), "rows to default.uk_properties\n")
display(sql("SELECT * FROM default.uk_properties LIMIT 10"))

# COMMAND ----------

display(sql("
  SELECT property_type,
         COUNT(*) as cnt,
         ROUND(AVG(sale_price)) as avg_price,
         ROUND(MIN(sale_price)) as min_price,
         ROUND(MAX(sale_price)) as max_price
  FROM default.uk_properties
  GROUP BY property_type
  ORDER BY avg_price DESC
"))

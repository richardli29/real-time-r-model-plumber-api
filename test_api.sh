#!/bin/bash
# Test the R Plumber AVM API via Databricks Driver Proxy
#
# Usage:
#   bash test_api.sh <workspace_url> <org_id> <cluster_id> [port] [profile]
#
# Example:
#   bash test_api.sh https://my-workspace.cloud.databricks.com 1234567890 0101-123456-abc123
#
# Or set environment variables:
#   export DATABRICKS_WORKSPACE="https://my-workspace.cloud.databricks.com"
#   export ORG_ID="1234567890"
#   export CLUSTER_ID="0101-123456-abc123"
#   export DATABRICKS_PROFILE="my-profile"   # for auto token retrieval
#   bash test_api.sh

WORKSPACE_URL="${1:-$DATABRICKS_WORKSPACE}"
ORG_ID="${2:-$ORG_ID}"
CLUSTER_ID="${3:-$CLUSTER_ID}"
PORT="${4:-${API_PORT:-8080}}"
PROFILE="${5:-${DATABRICKS_PROFILE:-DEFAULT}}"

if [ -z "$WORKSPACE_URL" ] || [ -z "$ORG_ID" ] || [ -z "$CLUSTER_ID" ]; then
  echo "Error: workspace URL, org ID, and cluster ID are required."
  echo "Usage: bash test_api.sh <workspace_url> <org_id> <cluster_id> [port] [profile]"
  exit 1
fi

if [ -z "$DATABRICKS_TOKEN" ]; then
  echo "Getting token from Databricks CLI (profile: ${PROFILE})..."
  DATABRICKS_TOKEN=$(databricks auth token --profile "$PROFILE" -o json 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
fi

BASE_URL="${WORKSPACE_URL}/driver-proxy-api/o/${ORG_ID}/${CLUSTER_ID}/${PORT}"

echo "============================================"
echo "  AVM Real-Time API Test Suite"
echo "============================================"
echo "Base URL: ${BASE_URL}"
echo ""

# Test 1: Health Check
echo "--- Test 1: Health Check ---"
curl -s -X GET "${BASE_URL}/health" \
  -H "Authorization: Bearer ${DATABRICKS_TOKEN}" | python3 -m json.tool
echo ""

# Test 2: Model Info
echo "--- Test 2: Model Info ---"
curl -s -X GET "${BASE_URL}/model-info" \
  -H "Authorization: Bearer ${DATABRICKS_TOKEN}" | python3 -m json.tool
echo ""

# Test 3: Score a London terrace house
echo "--- Test 3: Score London Terrace (3 bed, 2 bath, 1200 sqft) ---"
time curl -s -X POST "${BASE_URL}/score" \
  -H "Authorization: Bearer ${DATABRICKS_TOKEN}" \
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
echo ""

# Test 4: Score a Manchester detached house
echo "--- Test 4: Score Manchester Detached (4 bed, 3 bath, 2000 sqft) ---"
time curl -s -X POST "${BASE_URL}/score" \
  -H "Authorization: Bearer ${DATABRICKS_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 4,
    "bathrooms": 3,
    "sqft": 2000,
    "garden_sqft": 600,
    "latitude": 53.4808,
    "longitude": -2.2426,
    "property_type": "detached"
  }' | python3 -m json.tool
echo ""

# Test 5: Score a Birmingham flat
echo "--- Test 5: Score Birmingham Flat (1 bed, 1 bath, 500 sqft) ---"
time curl -s -X POST "${BASE_URL}/score" \
  -H "Authorization: Bearer ${DATABRICKS_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 1,
    "bathrooms": 1,
    "sqft": 500,
    "garden_sqft": 0,
    "latitude": 52.4862,
    "longitude": -1.8904,
    "property_type": "flat"
  }' | python3 -m json.tool
echo ""

# Test 6: Score an Edinburgh semi-detached
echo "--- Test 6: Score Edinburgh Semi-Detached (3 bed, 2 bath, 1100 sqft) ---"
time curl -s -X POST "${BASE_URL}/score" \
  -H "Authorization: Bearer ${DATABRICKS_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 3,
    "bathrooms": 2,
    "sqft": 1100,
    "garden_sqft": 250,
    "latitude": 55.9533,
    "longitude": -3.1883,
    "property_type": "semi_detached"
  }' | python3 -m json.tool
echo ""

echo "============================================"
echo "  All tests complete"
echo "============================================"

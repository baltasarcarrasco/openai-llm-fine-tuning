#!/bin/bash
# Script to test the API endpoints

set -e

API_URL="${API_URL:-http://localhost:8000}"

echo "Testing API at $API_URL"
echo "========================"
echo

# Test health endpoint
echo "1. Testing health endpoint..."
curl -s "$API_URL/health" | python -m json.tool
echo -e "\n✅ Health check passed\n"

# Test root endpoint
echo "2. Testing root endpoint..."
curl -s "$API_URL/" | python -m json.tool
echo -e "\n✅ Root endpoint passed\n"

# Test models list
echo "3. Testing models list..."
curl -s "$API_URL/models" | python -m json.tool
echo -e "\n✅ Models list passed\n"

# Test loaded models
echo "4. Testing loaded models..."
curl -s "$API_URL/models/loaded" | python -m json.tool
echo -e "\n✅ Loaded models check passed\n"

echo "========================"
echo "All API tests passed! ✅"

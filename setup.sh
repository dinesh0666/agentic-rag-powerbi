#!/usr/bin/env bash
# setup.sh — One-shot setup for PowerBI Agentic RAG
set -e

echo "───────────────────────────────────────────────"
echo " PowerBI Agentic RAG — Environment Setup"
echo "───────────────────────────────────────────────"

# 1. Python version check
PYTHON=$(which python3 || which python)
PY_VER=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✓ Python $PY_VER"
if [[ "$PY_VER" < "3.10" ]]; then
  echo "✗ Python 3.10+ required. Current: $PY_VER" && exit 1
fi

# 2. Create virtual environment
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  $PYTHON -m venv .venv
fi
source .venv/bin/activate

# 3. Install dependencies
echo "Installing Python dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo "✓ Dependencies installed"

# 4. .env file
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo ""
  echo "⚠️  .env created from .env.example"
  echo "    Fill in your Azure AD and Power BI credentials before running."
else
  echo "✓ .env file exists"
fi

# 5. Client config
if [ ! -s "configs/client_config.yaml" ] || grep -q '<YOUR_WORKSPACE_ID>' configs/client_config.yaml; then
  echo ""
  echo "⚠️  configs/client_config.yaml needs your workspace_id and dataset_id."
  echo "    Copy from configs/retail_config.yaml or configs/finance_config.yaml."
fi

# 6. Validate credentials (optional but catches issues early)
echo ""
read -rp "Validate Azure + Power BI credentials now? [y/N] " confirm
if [[ "$confirm" =~ ^[Yy]$ ]]; then
  python -c "
from dotenv import load_dotenv; load_dotenv()
from src.connectors import PowerBIConnector
try:
    c = PowerBIConnector()
    info = c.get_dataset_info()
    tables = c.get_tables()
    print(f'  ✅ Connected — dataset: {info.get(\"name\")}, tables: {len(tables)}')
except Exception as e:
    print(f'  ✗ Validation failed: {e}')
    print('    Check AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET,')
    print('    POWERBI_WORKSPACE_ID, POWERBI_DATASET_ID in .env')
"
fi

echo ""
echo "───────────────────────────────────────────────"
echo " Setup complete!"
echo ""
echo " Next steps:"
echo "   source .venv/bin/activate"
echo "   make run          # Streamlit UI"
echo "   make cli          # Interactive CLI"
echo "   make schema       # Validate schema indexing"
echo "───────────────────────────────────────────────"

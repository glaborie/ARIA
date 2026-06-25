# Fast (no services needed):
pytest tests/ -k "not integration"

# Integration (needs docker compose up -d):
pytest tests/ -m integration

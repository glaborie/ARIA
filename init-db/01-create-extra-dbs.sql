-- =============================================================================
-- ARIA — init-db/01-create-extra-dbs.sql
-- Runs once on first postgres container startup.
-- Creates the mlflow and litellm databases alongside langfuse.
-- =============================================================================

\c postgres

-- MLflow backend store
SELECT 'CREATE DATABASE mlflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\gexec

-- LiteLLM backend store
SELECT 'CREATE DATABASE litellm'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'litellm')\gexec

"""Isolate all tests from deployment settings before app modules import them."""
import os

for variable in (
    "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY",
    "KV_REST_API_URL", "UPSTASH_REDIS_REST_URL", "BINDER_ACCESS_CODE", "BINDER_RETRIEVAL",
):
    os.environ.pop(variable, None)

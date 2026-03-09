import os
from google.cloud import aiplatform
from google.api_core.exceptions import PermissionDenied, GoogleAPICallError

# Load service account key
SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

if not SERVICE_ACCOUNT_FILE:
    raise RuntimeError("Set GOOGLE_APPLICATION_CREDENTIALS environment variable pointing to your service account JSON.")

# Optional: override project from env
PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = os.getenv("LOCATION", "us-central1")

print(f"Using service account: {SERVICE_ACCOUNT_FILE}")
print(f"Target project: {PROJECT_ID}, location: {LOCATION}")

# Initialize Vertex AI client
try:
    aiplatform.init(project=PROJECT_ID, location=LOCATION)

    # Try listing generative models (Gemini / LLMs)
    models = aiplatform.Model.list(filter_="model_type=GENERATIVE_AI_MODEL")
    print(f"✅ Access OK. Found {len(models)} generative model(s):")
    for m in models:
        print(f" - {m.display_name} ({m.resource_name})")

except PermissionDenied as e:
    print("❌ Permission denied. Your service account lacks the required IAM roles.")
    print(e)
except GoogleAPICallError as e:
    print("❌ API call failed. Check if Vertex AI API is enabled and the project is correct.")
    print(e)
except Exception as e:
    print("❌ Unexpected error:")
    print(e)

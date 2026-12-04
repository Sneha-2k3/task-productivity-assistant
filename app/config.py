
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Application settings
APP_NAME = os.getenv(
    "APP_NAME",
    "Task Productivity Assistant"
)

APP_ENV = os.getenv(
    "APP_ENV",
    "development"
)

# Ollama settings
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:4b"
)

# MySQL settings
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "127.0.0.1"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "database": os.getenv(
        "DB_NAME",
        "task_assistant_db"
    ),
    "user": os.getenv("DB_USER", "task_agent"),
    "password": os.getenv("DB_PASSWORD")
}

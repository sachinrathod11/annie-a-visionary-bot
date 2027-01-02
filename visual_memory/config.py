"""Configuration shared by the voice robot and visual-memory interface."""
import os

LLM_MODEL = os.getenv("ANNIE_LLM_MODEL", "qwen2.5:3b")
LLM_BACKEND = os.getenv("ANNIE_LLM_BACKEND", "ollama")
SCENE_MODEL = os.getenv("ANNIE_SCENE_MODEL", "qwen2.5vl:3b")
OPENAI_BASE_URL = os.getenv("ANNIE_OPENAI_BASE_URL", "http://localhost:8088/v1").rstrip("/")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MEMORY_DIR = os.getenv("ANNIE_MEMORY_DIR", "data/visual-memory")
CLIP_MODEL = "ViT-B-32"
CLIP_WEIGHTS = "laion2b_s34b_b79k"
EMBEDDING_ID = f"open_clip:{CLIP_MODEL}:{CLIP_WEIGHTS}"

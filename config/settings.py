# config/settings.py
"""
Central configuration for D.O.G.S. (Deterministic Operational & Generative System).
All paths resolve dynamically relative to the project root so the repository
remains portable across operating systems with zero external dependencies.
"""

import os

# ==========================================
# 1. DYNAMIC BASE & DATA PATHS
# ==========================================
# Resolves: dogs/config/settings.py -> dogs/config -> dogs/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "models")
INCOMING_DIR = os.path.join(BASE_DIR, "incoming_attachments")
OUTGOING_DIR = os.path.join(BASE_DIR, "outgoing_attachments")
RAGDB_DIR = os.path.join(BASE_DIR, "chroma_data")

# Ensure operational directories exist at startup
for _folder in (MODELS_DIR, INCOMING_DIR, OUTGOING_DIR, RAGDB_DIR):
    os.makedirs(_folder, exist_ok=True)

# ==========================================
# 2. ACTIVE LOCAL MODELS (GGUF)
# ==========================================
# Swap to any compatible local GGUF model placed inside models/
ACTIVE_MODEL = os.getenv("DOGS_MODEL", "gemma-4-E4B-it-Q4_K_M.gguf")
ACTIVE_BGE_MODEL = os.getenv("DOGS_BGE_MODEL", "bge-m3-Q4_K_M.gguf")

MODEL_PATH = os.path.join(MODELS_DIR, ACTIVE_MODEL)
BGE_MODEL_PATH = os.path.join(MODELS_DIR, ACTIVE_BGE_MODEL)

# ==========================================
# 3. HARDWARE & CONTEXT SETTINGS
# ==========================================
# n_gpu_layers: 0 forces CPU-only execution; -1 offloads all layers to GPU
LLM_GPU_LAYERS = int(os.getenv("DOGS_LLM_GPU_LAYERS", "0"))
BGE_GPU_LAYERS = int(os.getenv("DOGS_BGE_GPU_LAYERS", "0"))

# CPU thread allocation
LLM_THREADS = int(os.getenv("DOGS_LLM_THREADS", "4"))
BGE_THREADS = int(os.getenv("DOGS_BGE_THREADS", "4"))

# Context window capacities (tokens)
LLM_CONTEXT_WINDOW = int(os.getenv("DOGS_LLM_CTX", "16384"))
BGE_CONTEXT_WINDOW = int(os.getenv("DOGS_BGE_CTX", "2048"))

# ==========================================
# 4. DEFAULT SYSTEM PROMPT (DIRECT INQUIRY)
# ==========================================
BASE_SYSTEM_PROMPT = (
    "You are a capable local AI assistant. "
    "Read the user's instructions and provided content carefully, and produce "
    "a clear, accurate, and directly useful response."
)
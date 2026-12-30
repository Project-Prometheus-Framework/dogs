# core/model_manager.py
"""
Local GGUF model lifecycle manager for D.O.G.S.
Manages the primary LLM and local embedding model independently so the main LLM
can be unloaded or hot-swapped without reloading the embedder.
"""

import gc
import os
import logging
from llama_cpp import Llama
from config import settings

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self):
        self._llm = None
        self._embedder = None

    @property
    def is_loaded(self) -> bool:
        """Returns True if both primary LLM and embedding model are resident in memory."""
        return self._llm is not None and self._embedder is not None

    def ensure_loaded(self):
        """Lazy loader: loads only the models not yet resident in memory."""
        if self._llm is None:
            self.reload_main_model()
        if self._embedder is None:
            self.reload_embedder()

    def unload_main_model(self):
        """Unloads the main LLM to free system RAM/VRAM."""
        if self._llm is not None:
            logger.info("Unloading main LLM from memory...")
            del self._llm
            self._llm = None
            gc.collect()

    def unload_embedder(self):
        """Unloads the embedding model to free system RAM/VRAM."""
        if self._embedder is not None:
            logger.info("Unloading embedding model from memory...")
            del self._embedder
            self._embedder = None
            gc.collect()

    def unload_models(self):
        """Releases memory held by both loaded models."""
        self.unload_main_model()
        self.unload_embedder()

    def reload_main_model(self):
        """Loads the configured main LLM if not already loaded."""
        if self._llm is not None:
            return

        if not os.path.exists(settings.MODEL_PATH):
            raise FileNotFoundError(
                f"Main LLM file not found: {settings.MODEL_PATH}. "
                f"Place a compatible .gguf model in '{settings.MODELS_DIR}' "
                f"and update ACTIVE_MODEL in config/settings.py."
            )

        logger.info(
            "Loading main LLM: %s (threads=%s, gpu_layers=%s, n_ctx=%s)",
            settings.ACTIVE_MODEL,
            settings.LLM_THREADS,
            settings.LLM_GPU_LAYERS,
            settings.LLM_CONTEXT_WINDOW,
        )
        self._llm = Llama(
            model_path=settings.MODEL_PATH,
            n_gpu_layers=settings.LLM_GPU_LAYERS,
            n_threads=settings.LLM_THREADS,
            n_ctx=settings.LLM_CONTEXT_WINDOW,
            verbose=False,
        )
        logger.info("Main LLM loaded successfully.")

    def reload_embedder(self):
        """Loads the configured embedding model if not already loaded."""
        if self._embedder is not None:
            return

        if not os.path.exists(settings.BGE_MODEL_PATH):
            raise FileNotFoundError(
                f"Embedding model file not found: {settings.BGE_MODEL_PATH}. "
                f"Place a compatible embedding .gguf model in '{settings.MODELS_DIR}' "
                f"and update ACTIVE_BGE_MODEL in config/settings.py."
            )

        logger.info(
            "Loading embedding model: %s (threads=%s, gpu_layers=%s, n_ctx=%s)",
            settings.ACTIVE_BGE_MODEL,
            settings.BGE_THREADS,
            settings.BGE_GPU_LAYERS,
            settings.BGE_CONTEXT_WINDOW,
        )
        self._embedder = Llama(
            model_path=settings.BGE_MODEL_PATH,
            n_gpu_layers=settings.BGE_GPU_LAYERS,
            n_threads=settings.BGE_THREADS,
            n_ctx=settings.BGE_CONTEXT_WINDOW,
            embedding=True,
            verbose=False,
        )
        logger.info("Embedding model loaded successfully.")

    def load_models(self):
        """Forces a clean unload and full reload of both primary models."""
        self.unload_models()
        self.reload_main_model()
        self.reload_embedder()

    def hot_reload_llm(self, new_model_filename: str):
        """Hot-swaps only the main LLM while keeping the active embedder resident."""
        safe_name = os.path.basename(new_model_filename)
        new_model_path = os.path.join(settings.MODELS_DIR, safe_name)

        if not os.path.exists(new_model_path):
            raise FileNotFoundError(f"Requested LLM not found: {new_model_path}")

        self.unload_main_model()
        settings.ACTIVE_MODEL = safe_name
        settings.MODEL_PATH = new_model_path
        self.reload_main_model()

    @property
    def llm(self) -> Llama:
        if self._llm is None:
            raise RuntimeError("Main LLM not loaded. Call ensure_loaded() or load_models() first.")
        return self._llm

    @property
    def embedder(self) -> Llama:
        if self._embedder is None:
            raise RuntimeError("Embedder not loaded. Call ensure_loaded() or load_models() first.")
        return self._embedder


# Singleton instance shared across the core pipeline and tools
model_manager = ModelManager()
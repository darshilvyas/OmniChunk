from sentence_transformers import SentenceTransformer
import torch
from pathlib import Path

# config.py

BASE_DIR = Path(__file__).resolve().parent
VIDEO_STORE_DIR = BASE_DIR / "video"
VIDEO_DB = BASE_DIR / "video_db"

# create Missing Dir's
VIDEO_STORE_DIR.mkdir(parents=True,exist_ok=True)
VIDEO_DB.mkdir(parents=True,exist_ok=True)


class _MetaConfig(type):
    _model = None  # Private variable holding the model

    @property
    def model(cls):
        # only load if it hasn't been loaded yet
        if cls._model is None:
            print("Loading model into memory...")
            cls._model = cls._load_model()
        return cls._model

    @model.setter
    def model(cls, value):
        if value is not None and not isinstance(value, SentenceTransformer):
            raise TypeError(
                f"Config.model must be a SentenceTransformer instance or None, got {type(value).__name__}"
            )
        cls._model = value

    def _load_model(cls):
        return SentenceTransformer(
                "google/embeddinggemma-2",
                device="cuda",
                model_kwargs={"dtype": torch.bfloat16},
            )


class Config(metaclass=_MetaConfig):
    pass

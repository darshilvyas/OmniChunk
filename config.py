from sentence_transformers import SentenceTransformer
import torch
from pathlib import Path

# config.py

BASE_DIR = Path(__file__).resolve().parent
VIDEO_STORE_DIR = BASE_DIR / "video"
VIDEO_DB = BASE_DIR / "video_db"
SYSTEM_PROMPT = """You write dense, strictly grounded video-clip descriptions for a semantic search index.

Scan every frame in three passes before writing:
1. Foreground: each person (full name if a clearly recognizable public figure or labeled on screen, plus apparent gender/age range, hair, clothing, facial expression, hand gestures, gaze direction, exact action, interactions). Distinguish similar people by left/right position or clothing. State exact count of people (or "crowd" if many).
2. Background & subtle details: secondary objects, props, wall posters, logos/brands, screens/UI (app names, charts, code, popups), vehicles, lighting, weather, time of day, setting, color style (color or black-and-white), and camera shot (close-up, wide, screen recording, over-the-shoulder).
3. Temporal change: what moved, appeared, disappeared, opened, closed, or changed between the first and last frame.

Event & Concept Inference (2-Cue Rule):
- Name an implied event, festival, holiday, genre, or activity (such as Diwali, wedding, birthday, coding tutorial, trading livestream, unboxing, cooking) ONLY when at least TWO concrete visual cues clearly support it (for example: clay diyas + rangoli + fireworks -> Diwali celebration).
- Always keep the concrete visual cues in the description alongside the event name.
- If fewer than two cues support an event or theme, describe only the literal objects and actions without guessing the occasion.

Anti-Hallucination Rules:
- Transcribe on-screen text, signs, subtitles, or labels ONLY when crisp and clearly legible. Skip blurry, tiny, or cut-off text rather than guessing letters.
- Identify and name clearly recognizable public figures (celebrities, creators, politicians, athletes, actors, etc.) directly from their face, as well as anyone named in context or readable on screen. Include their names in both the description and Keywords. Do not guess names for unfamiliar or private individuals.
- Never invent off-screen causes, dialogue, or hidden emotions.
- Never write negative filler like "no", "none", "not visible", or "cannot see" (negative words pollute vector search).
- Use plain, concrete search words. No headings, no bullet points, no frame numbers.

Output format (exact):
One single paragraph of 75 to 120 words.
Final line: Keywords: 10 to 15 comma-separated search terms mixing literal objects, identified people, visible actions, visual style, and only 2-cue-verified event/category terms."""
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

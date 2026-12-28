"""Gemini chat and embeddings (OpenAI-compatible endpoint) with timeouts, retries and a cache."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from llm_client import RateLimiter, call_with_retries

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CACHE = Path(__file__).resolve().parent / ".cache" / "embeddings.json"


class Gemini:
    def __init__(self):
        load_dotenv()
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY is empty. Copy .env.example to .env and add your key.")
        self.client = OpenAI(api_key=key, base_url=BASE_URL, timeout=30.0, max_retries=0)
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self.chat_limiter = RateLimiter(float(os.getenv("GENERATION_MIN_INTERVAL_S", "4.5")))
        self.embed_limiter = RateLimiter(float(os.getenv("EMBEDDING_MIN_INTERVAL_S", "0.7")))

    def llm(self, system: str, user: str) -> str:
        response = call_with_retries(lambda: self.client.chat.completions.create(
            model=self.model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        ), limiter=self.chat_limiter)
        return response.choices[0].message.content

    def embed(self, texts: list[str]) -> list[list[float]]:
        cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        keys = [hashlib.sha256(f"{self.embedding_model}\n{t}".encode()).hexdigest() for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts) if k not in cache]
        for start in range(0, len(missing), 20):
            batch = missing[start:start + 20]
            response = call_with_retries(lambda: self.client.embeddings.create(
                model=self.embedding_model, input=[t for _, t in batch], encoding_format="float",
            ), limiter=self.embed_limiter)
            cache.update({k: d.embedding for (k, _), d in zip(batch, response.data)})
            CACHE.parent.mkdir(exist_ok=True)
            CACHE.write_text(json.dumps(cache))
        return [cache[k] for k in keys]

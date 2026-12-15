import os
import time
from threading import Lock
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError
from google.genai.types import HttpOptions, HttpRetryOptions
from httpx import TransportError

load_dotenv()

_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=HttpOptions(timeout=20_000, retry_options=HttpRetryOptions(attempts=1)),
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
MODEL_FAST = os.getenv("GEMINI_MODEL_FAST", "gemini-3.5-flash-lite")

_request_lock = Lock()
_last_request = 0.0


def _pace_requests():
    global _last_request
    interval = float(os.getenv("LAMBDA_REQUEST_INTERVAL", "0"))
    if interval <= 0:
        return
    with _request_lock:
        delay = _last_request + interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _last_request = time.monotonic()


def call_llm(prompt, fast=False, retries=3):
    model = MODEL_FAST if fast else MODEL
    if retries < 1:
        raise ValueError("Нужна хотя бы одна попытка запроса.")

    for attempt in range(retries):
        try:
            _pace_requests()
            response = _client.models.generate_content(model=model, contents=prompt)
            return response.text
        except (APIError, TransportError) as error:
            if isinstance(error, APIError) and error.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))

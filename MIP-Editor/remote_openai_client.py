import base64
import time
from io import BytesIO

import requests


DEFAULT_REMOTE_BASE_URL = "http://210.40.56.85:21936/v1"
DEFAULT_REMOTE_MODEL = "Qwen2.5-VL-7B-Instruct"


def pil_image_to_data_url(image, image_format="JPEG"):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{image_format.lower()};base64,{encoded}"


def image_content(image):
    return {
        "type": "image_url",
        "image_url": {
            "url": pil_image_to_data_url(image),
        },
    }


def text_content(text):
    return {
        "type": "text",
        "text": text,
    }


class RemoteOpenAIChatClient:
    def __init__(
        self,
        base_url=DEFAULT_REMOTE_BASE_URL,
        model=DEFAULT_REMOTE_MODEL,
        api_key="dummy",
        timeout=180,
        retries=2,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def chat(self, messages, max_tokens=100, temperature=0.0):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        url = f"{self.base_url}/chat/completions"
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers=self.headers,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception as error:
                last_error = error
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        raise last_error


def get_remote_client(args):
    return RemoteOpenAIChatClient(
        base_url=args.remote_base_url,
        model=args.remote_model,
        api_key=args.remote_api_key,
        timeout=args.remote_timeout,
        retries=args.remote_retries,
    )

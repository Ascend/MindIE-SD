#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import base64
import io
import time

import requests
from PIL import Image, ImageDraw

BASE_URL = "http://127.0.0.1:8091"
MODEL = "Qwen2.5-Omni-3B"


def make_image_url() -> str:
    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 88, 104, 168), fill=(220, 20, 60))
    draw.ellipse((152, 88, 232, 168), fill=(30, 90, 220))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def response_list(response: requests.Response, field: str) -> list:
    try:
        body = response.json()
    except requests.exceptions.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from {response.request.path_url}") from exc
    if not isinstance(body, dict) or not isinstance(body.get(field), list):
        raise RuntimeError(f"Invalid response from {response.request.path_url}: expected a '{field}' array")
    return body[field]


def check_service(client: requests.Session) -> None:
    for path in ("/health", "/v1/models"):
        response = client.get(BASE_URL + path, timeout=10, allow_redirects=False)
        print(f"{path}: HTTP {response.status_code}")
        if response.status_code != 200:
            raise RuntimeError(f"Service not ready: {path} returned HTTP {response.status_code}")
        if path == "/v1/models":
            models = response_list(response, "data")
            if not all(isinstance(item, dict) and isinstance(item.get("id"), str) for item in models):
                raise RuntimeError("Invalid response from /v1/models: expected a string id for each model")
            if not any(item["id"] == MODEL for item in models):
                raise RuntimeError(f"Model not listed: {MODEL}")


def main() -> None:
    content = [
        {
            "type": "text",
            "text": "Describe the main shapes, colors, and their left-right positions in this image.",
        },
        {"type": "image_url", "image_url": {"url": make_image_url()}},
    ]
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "modalities": ["text"],
        "sampling_params_list": [
            {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": 128,
                "seed": 42,
                "detokenize": True,
                "repetition_penalty": 1.1,
            }
        ],
    }
    with requests.Session() as client:
        client.trust_env = False
        check_service(client)
        start = time.perf_counter()
        endpoint = BASE_URL + "/v1/chat/completions"
        response = client.post(endpoint, json=payload, timeout=180, allow_redirects=False)
        elapsed = time.perf_counter() - start
        print(f"/v1/chat/completions: HTTP {response.status_code} in {elapsed:.2f} seconds")
        if response.status_code != 200:
            raise RuntimeError(f"Image request failed: HTTP {response.status_code}")
        choices = response_list(response, "choices")
        if not choices or not isinstance(choices[0], dict) or not isinstance(choices[0].get("message"), dict):
            raise RuntimeError("Invalid response from /v1/chat/completions: expected choices[0].message")
        answer = choices[0]["message"].get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Invalid response from /v1/chat/completions: expected non-empty text in message.content")
        print(answer)
        check_service(client)


if __name__ == "__main__":
    main()

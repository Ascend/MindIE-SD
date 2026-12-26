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
import json
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from PIL import Image

import verify_omni_image as client

MODEL = "Qwen2.5-Omni-3B"
ANSWER = "A red square on the left and a blue circle on the right."
HEALTH = ("GET", "/health")
MODELS = ("GET", "/v1/models")
CHAT = ("POST", "/v1/chat/completions")


class TestImageClient(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.responses = [
            (200, None),
            (200, {"data": [{"id": MODEL}]}),
            (200, {"choices": [{"message": {"content": ANSWER}}]}),
            (200, None),
            (200, {"data": [{"id": MODEL}]}),
        ]
        self.output = io.StringIO()

    def run_client(self):
        calls, responses = self.calls, self.responses

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                calls.append((self.command, self.path, body))
                status, payload = responses[len(calls) - 1]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if payload is not None:
                    self.wfile.write(json.dumps(payload).encode())

            do_GET = respond
            do_POST = respond

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                with patch.object(client, "BASE_URL", url), redirect_stdout(self.output):
                    client.main()
            finally:
                server.shutdown()
                thread.join()

    def check_calls(self, count):
        expected = [HEALTH, MODELS, CHAT, HEALTH, MODELS]
        self.assertEqual([(method, path) for method, path, _ in self.calls], expected[:count])

    def test_image_request(self):
        self.run_client()
        self.check_calls(5)
        self.assertIn(ANSWER, self.output.getvalue())
        self.assertIn("seconds", self.output.getvalue())
        payload = json.loads(self.calls[2][2])
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["modalities"], ["text"])
        params = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 128,
            "seed": 42,
            "detokenize": True,
            "repetition_penalty": 1.1,
        }
        self.assertEqual(payload["sampling_params_list"], [params])
        (message,) = payload["messages"]
        self.assertEqual(message["role"], "user")
        question, image = message["content"]
        self.assertEqual(question["type"], "text")
        self.assertIn("left-right", question["text"])
        self.assertEqual(image["type"], "image_url")
        prefix, encoded = image["image_url"]["url"].split(",", 1)
        self.assertEqual(prefix, "data:image/png;base64")
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as png:
            self.assertEqual(png.format, "PNG")
            self.assertEqual(png.size, (256, 256))
            self.assertEqual(png.getpixel((64, 128)), (220, 20, 60))
            self.assertEqual(png.getpixel((192, 128)), (30, 90, 220))
            self.assertEqual(png.getpixel((24, 88)), (220, 20, 60))
            self.assertEqual(png.getpixel((152, 88)), (255, 255, 255))
            self.assertEqual(png.getpixel((64, 87)), (255, 255, 255))
            self.assertEqual(png.getpixel((192, 87)), (255, 255, 255))

    def check_failure(self, index, response, reason):
        self.responses[index] = response
        with self.assertRaisesRegex(RuntimeError, reason):
            self.run_client()
        self.check_calls(index + 1)

    def test_unhealthy(self):
        self.check_failure(0, (503, None), "Service not ready: /health returned HTTP 503")

    def test_models_unavailable(self):
        self.check_failure(1, (503, None), "Service not ready: /v1/models returned HTTP 503")

    def test_models_unavailable_after_request(self):
        self.check_failure(4, (503, None), "Service not ready: /v1/models returned HTTP 503")

    def test_wrong_model(self):
        self.check_failure(1, (200, {"data": [{"id": "other"}]}), "Model not listed")

    def test_completion_error(self):
        self.check_failure(2, (500, None), "Image request failed: HTTP 500")

    def test_blank_answer(self):
        self.check_failure(2, (200, {"choices": [{"message": {"content": "  "}}]}), "non-empty text")

    def test_unhealthy_after_request(self):
        self.check_failure(3, (503, None), "Service not ready: /health returned HTTP 503")

    def test_model_missing_after_request(self):
        self.check_failure(4, (200, {"data": []}), "Model not listed")


if __name__ == "__main__":
    unittest.main()

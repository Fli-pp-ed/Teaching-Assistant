import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.send_response(200)
        if payload.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"content": "根据课程资料，"}}]},
                {"choices": [{"delta": {"content": "监督学习使用带标签的数据。[资料1]"}}]},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 88,
                        "completion_tokens": 19,
                        "total_tokens": 107,
                    },
                },
            ]
            for event in events:
                self.wfile.write(
                    f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {"choices": [{"message": {"content": "模拟回答。[资料1]"}}]}
            ).encode("utf-8")
        )

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8020), Handler).serve_forever()

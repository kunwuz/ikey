"""The blog, with a live hybrid of two language models: `python demo/server.py --map qwen7_to_mistral7.npz`, then open
http://localhost:8765. Without --map the blog still works; only typing your own sentence needs the models.

The map is the one made in experiments/hybrid: hidden states of ordinary text, Qwen2.5-7B after block 9 to Mistral-7B after block 11.
"""
import argparse
import functools
import http.server
import json
import os
import threading

import numpy as np
import torch

from identifiable_key import Alignment
from identifiable_key.models import DEVICE, capture, edit, load, start_token

HERE = os.path.dirname(os.path.abspath(__file__))


class Hybrid:
    """The first `la` blocks of model A, one rotation, then the blocks of model B after `lb`. Nothing is trained."""

    def __init__(self, path, a="qwen7", b="mistral7", la=9, lb=11):
        self.la, self.lb, self.lock = la, lb, threading.Lock()
        ours = Alignment.load(path)
        db, da = ours.R.shape
        q = np.linalg.qr(np.random.default_rng(0).standard_normal((max(da, db),) * 2))[0][:db, :da].astype(np.float32)
        self.maps = {"ours": ours, "random": Alignment(q, ours.centre_a, ours.centre_b, ours.scale)}
        (self.tok_a, self.a), (self.tok_b, self.b) = load(a, torch.float16), load(b, torch.float16)
        self.a.model.layers = self.a.model.layers[:la]
        with torch.no_grad(), capture(self.b, lb) as box:
            self.b(torch.tensor([[start_token(self.tok_b)]], device=DEVICE))
        self.first = box["h"][0, 0]   # B's own state at the first position, the same whatever the text

    @torch.no_grad()
    def next_token(self, text, arm):
        ids = torch.tensor([[start_token(self.tok_a)] + self.tok_a(text, add_special_tokens=False)["input_ids"]], device=DEVICE)
        with capture(self.a, self.la) as box:
            self.a.model(ids)
        states = self.maps[arm](box["h"])
        states[0, 0] = self.first
        with edit(self.b, self.lb, lambda h: h.copy_(states.to(h.dtype))):   # B never sees the text, only these states
            return int(self.b(torch.full_like(ids, start_token(self.tok_b))).logits[0, -1].argmax())

    def write(self, prompt, arm="ours", n=30):
        start, new = self.tok_b(prompt, add_special_tokens=False)["input_ids"], []
        with self.lock:
            for _ in range(n):
                new.append(self.next_token(self.tok_b.decode(start + new) if new else prompt, arm))
                if new[-1] == self.tok_b.eos_token_id or not self.tok_b.decode(new[-3:]).strip():
                    break
        return self.tok_b.decode(start + new)[len(self.tok_b.decode(start)):]


class Handler(http.server.SimpleHTTPRequestHandler):
    hybrid = None

    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            return self.reply(200, {"status": "ready" if self.hybrid else "static"})
        super().do_GET()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if self.path != "/api/hybrid" or not self.hybrid or n > 10_000:
            return self.reply(404, {"error": "not found"})
        try:
            q = json.loads(self.rfile.read(n))
            prompt, arm = " ".join(str(q["prompt"]).split())[:300], "random" if q.get("arm") == "random" else "ours"
            if not prompt:
                return self.reply(400, {"error": "Type the beginning of a sentence."})
            self.reply(200, {"text": self.hybrid.write(prompt, arm, max(1, min(48, int(q.get("max_new_tokens", 30)))))})
        except (ValueError, KeyError, TypeError):
            self.reply(400, {"error": "bad request"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map")
    ap.add_argument("--front", default="qwen7", help="a name in models.py, a Hugging Face id or a local folder")
    ap.add_argument("--back", default="mistral7")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    Handler.hybrid = Hybrid(args.map, args.front, args.back) if args.map else None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Handler, directory=os.path.join(HERE, "..", "docs")))
    print(f"http://localhost:{args.port}")
    server.serve_forever()

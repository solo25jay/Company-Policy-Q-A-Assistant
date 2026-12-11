"""Prepare the pinned MiniLM files once, then rank passages entirely offline."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .policies import ROOT

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
REVISION = "a091443"
CACHE = ROOT / ".cache" / "models" / MODEL / REVISION
FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model_quantized.onnx": "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe",
}


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def prepare():
    for name, digest in FILES.items():
        path = CACHE / name
        if valid(path, digest):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
        try:
            with (
                urlopen(
                    f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",
                    timeout=120,
                ) as response,
                temporary.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            if not valid(temporary, digest):
                raise ValueError(f"Checksum mismatch for {name}")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class Reranker:
    def __init__(self):
        if not all(valid(CACHE / name, digest) for name, digest in FILES.items()):
            raise RuntimeError("Prepare the MiniLM files with python -m src.reranker")
        self.tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(CACHE / "onnx/model_quantized.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    def rank(self, question, sections):
        pairs = [(question, s.title + "\n" + s.text) for s in sections]
        encodings = self.tokenizer.encode_batch(pairs)
        fields = {
            "input_ids": "ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "type_ids",
        }
        inputs = {
            entry.name: np.asarray(
                [getattr(row, fields[entry.name]) for row in encodings], dtype=np.int64
            )
            for entry in self.session.get_inputs()
        }
        scores = self.session.run(None, inputs)[0].reshape(-1)
        return sorted(
            zip(sections, scores.tolist(), strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )


if __name__ == "__main__":
    prepare()
    print(f"Prepared {MODEL} at {REVISION}.")

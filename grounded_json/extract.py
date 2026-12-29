"""Find the affected products and versions in a security text, with two models.

The encoder answers first, because it is fast. If it is not sure, the language model answers (a GGUF file, with llama.cpp).

    grounded-json --encoder <folder or name> --model <folder or name> --text "Foo Server before 2.1 has a buffer overflow."
"""
import argparse
import atexit
import json
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from grounded_json.confidence import to_confidence
from grounded_json.fields import Field, read_fields
from grounded_json.writer import Shape, write_answer

MODEL_FILE, ABOUT_FILE = "Q6_K.gguf", "confidence.json"

CONTEXT = 4096
"""The longest prompt plus its answer, in tokens. The training had texts of 2,048 tokens or less."""

MAX_NEW_TOKENS = 128
"""The longest answer, in tokens. The value is the same as in our tests."""

PROMPT = ("<|im_start|>system\n"
          "Extract the affected product from the security text. Return only JSON with this shape: "
          '{{"affected_products": [{{"name": string, "version_text": string or null}}]}}. '
          "Copy name and version_text exactly from the text. Use null when the text gives no version.<|im_end|>\n"
          "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
"""The prompt of the training. With a different one, the model gives worse answers."""


class Product(BaseModel):
    """One product that the vulnerability affects."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version_text: str | None
    """The words of the text about the versions, for example "4.0.0 before 4.6.1". None if the text gives no version."""


class Extraction(BaseModel):
    """The full answer for one text."""

    model_config = ConfigDict(extra="forbid")

    affected_products: list[Product]


class LlamaModel:
    """A GGUF file in memory. It has the three methods that writer.py needs."""

    def __init__(self, path: Path):
        import llama_cpp

        self.library = llama_cpp
        # -1 puts all the layers on the GPU. A llama.cpp without GPU support uses the CPU.
        self.model = llama_cpp.Llama(str(path), n_gpu_layers=-1, n_ctx=CONTEXT, n_batch=512, flash_attn=True, verbose=False)
        # llama.cpp stops with an error if Python ends before the model closes.
        atexit.register(self.model.close)

    def read(self, ids: list[int]) -> np.ndarray:
        """Read some more tokens and give the score of each possible next token."""
        self.model.eval(ids)
        return np.ctypeslib.as_array(self.library.llama_get_logits_ith(self.model.ctx, -1), (self.model.n_vocab(),))

    def encode(self, text: bytes) -> list[int]:
        """Divide a fixed part of the answer into tokens."""
        return self.model.tokenize(text, add_bos=False, special=False)

    def piece(self, token: int) -> bytes:
        """Give the bytes of a token."""
        return self.model.detokenize([token], special=False)


def find_folder(name: str, files: list[str]) -> Path:
    """Find the files of a model: in a folder of this computer, or on Hugging Face. The first use downloads them."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, allow_patterns=files))


class Extractor:
    """The two models, or one of them, ready to answer texts."""

    def __init__(self, model: str | None = None, encoder: str | None = None):
        """Load the models.

        Args:
            model: The language model: a folder, or a name on Hugging Face (630 MB). None: the encoder answers all the texts.
            encoder: The encoder, in the same way (600 MB). None: the language model answers all the texts.

        Raises:
            ValueError: There is no model.
        """
        if not model and not encoder:
            raise ValueError("Give the language model, the encoder, or the two of them.")
        self.fields, self.model, self.encoder = read_fields(Extraction), None, None
        if encoder:
            # PyTorch is only necessary for the encoder: pip install ".[encoder]"
            from grounded_json.encoder import Encoder

            self.encoder = Encoder(find_folder(encoder, ["*.json", "*.safetensors"]), self.fields)
        if model:
            folder = find_folder(model, [MODEL_FILE, ABOUT_FILE])
            self.correction = json.loads((folder / ABOUT_FILE).read_text(encoding="utf-8"))["correction"]
            self.model = LlamaModel(folder / MODEL_FILE)

    def extract(self, text: str) -> dict:
        """Answer one text.

        Args:
            text: The text.

        Returns:
            A dict with "result" (the JSON), "confidence" (the same structure, and "overall" for the full answer) and "answered_by"
            ("encoder" or "language model"). The same confidence does not mean the same in the two models, so use two limits.

        Raises:
            ValueError: There is no encoder, and the text or the answer is too long for the language model.
        """
        first = {**self.encoder.extract(text), "answered_by": "encoder"} if self.encoder else None
        if first and (not self.model or self.encoder.is_sure(first, text)):
            return first
        try:
            return {**self.write(text), "answered_by": "language model"}
        except ValueError:
            if first:                                   # A value with a low confidence is better than no answer.
                return first
            raise

    def write(self, text: str) -> dict:
        """Answer one text with the language model only. See extract()."""
        ids = self.model.model.tokenize(PROMPT.format(text=text).encode(), add_bos=False, special=True)
        if len(ids) + MAX_NEW_TOKENS > CONTEXT:
            raise ValueError(f"The text needs {len(ids)} tokens, and the maximum is {CONTEXT - MAX_NEW_TOKENS}.")
        self.model.model.reset()
        answer = write_answer(self.model, ids, Shape(self.fields, text), MAX_NEW_TOKENS)
        if not answer["finished"]:
            raise ValueError(f"The answer is longer than {MAX_NEW_TOKENS} tokens.")
        result = Extraction.model_validate_json(answer["answer"]).model_dump()
        chances = iter([(path, chance) for path, chance in answer["chances"] if path])

        def visit(part: Field, value):
            if part.kind == "object":
                return {name: visit(child, value[name]) for name, child in part.children.items()}
            if part.kind == "list":
                return [visit(part.item, item) for item in value]
            path, chance = next(chances)
            return to_confidence(self.correction[path], chance)

        overall = to_confidence(self.correction["overall"], sum(chance for _, chance in answer["chances"]))
        return {"result": result, "confidence": {"overall": overall, **visit(self.fields, result)}}


def main() -> None:
    """Read the options and answer one text."""
    parser = argparse.ArgumentParser(description="Find the affected products and versions in a security text.")
    parser.add_argument("--model", help="the language model: a folder, or a name on Hugging Face")
    parser.add_argument("--encoder", help="the encoder: a folder, or a name on Hugging Face. It answers first")
    parser.add_argument("--text", help="the text (default: the standard input)")
    options = parser.parse_args()
    if not options.model and not options.encoder:
        parser.error("give --model, --encoder, or the two of them")
    print(json.dumps(Extractor(options.model, options.encoder).extract(options.text or sys.stdin.read()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Find the values with an encoder. It does not write: it reads the text one time and marks the first and the last token of each value.

Thus, it is much faster than a language model, and each value is always a piece of the text.
"""
import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from grounded_json.confidence import to_confidence
from grounded_json.fields import NUMBER, Field, walk

WEIGHTS_FILE, ABOUT_FILE = "model.safetensors", "encoder.json"

LONGEST_VALUE = 100
"""The maximum length of one value, in tokens. It prevents very long wrong answers."""

MOST_ITEMS = 50
"""The maximum number of items in one list. It stops a model that finds an item in each word."""

LINK_SIZE = 128
"""The size of the vectors that connect a value with its item."""


class Pointer(nn.Module):
    """An encoder with small layers that point from one token to the next value.

    The encoder gives a vector for each token. For each field there are two scores for each token: "the value starts here" and "the
    value ends here". Each score has two parts. The first one looks only at the token: does it look like a version? The second one
    compares the token with a start point: does this version belong to that product?
    """

    def __init__(self, encoder: nn.Module, fields: Field):
        """Add the layers to an encoder. Their weights are random until load_state_dict() reads the trained ones."""
        super().__init__()
        size, values = encoder.config.hidden_size, walk(fields)
        self.encoder, self.columns = encoder, 2 * sum(value.kind != "choice" for value in values)
        self.look = nn.Linear(size, self.columns, bias=False)
        self.start = nn.Linear(size, self.columns * LINK_SIZE)
        self.token = nn.Linear(size, LINK_SIZE, bias=False)
        self.choose = nn.Linear(size, sum(len(value.options) for value in values) or 1)

    def point(self, vectors: torch.Tensor, anchor: int, column: int, closed: torch.Tensor) -> torch.Tensor:
        """Answer the question "you are at this token; where is the next value?".

        Args:
            vectors: The vector of each token.
            anchor: The token of the start point. Token 0 is the start of the text.
            column: The place of the field. The next column has the ends of its values.
            closed: For each token, True if the value cannot be there.

        Returns:
            Two lines, for the start and for the end, with the logarithm of the probability of each token.
        """
        start = self.start(vectors[anchor]).view(self.columns, LINK_SIZE)[column:column + 2]
        scores = self.look(vectors)[:, column:column + 2] + self.token(vectors) @ start.T / math.sqrt(LINK_SIZE)
        return scores.T.masked_fill(closed, -1e4).float().log_softmax(1).cpu()


class Encoder:
    """The trained encoder, ready to answer texts."""

    def __init__(self, folder: Path, fields: Field):
        """Load the model. It uses the GPU if there is one.

        Args:
            folder: The folder with the files of the model.
            fields: The fields of the answer, from read_fields(). They must be the same as in the training.
        """
        about = json.loads((folder / ABOUT_FILE).read_text(encoding="utf-8"))
        self.fields, self.correction = fields, about["correction"]
        self.limit, self.max_length = about["limit"], about["max_length"]
        self.ask_if_empty = re.compile(about["ask_if_empty"]) if about.get("ask_if_empty") else None
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = Pointer(AutoModel.from_config(AutoConfig.from_pretrained(folder), dtype=torch.float32), fields)
        self.model.load_state_dict(load_file(folder / WEIGHTS_FILE))
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    @torch.inference_mode()
    def extract(self, text: str) -> dict:
        """Answer one text.

        The encoder reads the text one time. Then the function asks small questions, one after the other: where is the first product,
        where is its version, where is the next product, until the answer is "no more items".

        Args:
            text: The text. If it is longer than max_length, the encoder sees only its start, and the full confidence is 0.

        Returns:
            A dict with "result" (the JSON) and "confidence" (the same structure, and "overall" for the full answer).
        """
        inputs = self.tokenizer(text, truncation=True, max_length=self.max_length, return_offsets_mapping=True, return_tensors="pt")
        places = inputs.pop("offset_mapping")[0].tolist()
        vectors = self.model.encoder(**inputs.to(next(self.model.parameters()).device)).last_hidden_state[0]
        numbers = torch.arange(len(places), device=vectors.device)
        special = torch.tensor([end <= start for start, end in places], device=vectors.device)
        special[0] = False                              # Token 0 is the answer "no value".
        blank = torch.tensor([not text[start:end].strip() for start, end in places])
        total = 0.0

        def ask(part: Field, anchor: int, closed: int, required: bool) -> tuple[int, int, float]:
            """Find the best place for a value after the token "closed". (0, 0) means that there is no value."""
            starts, ends = self.model.point(vectors, anchor, part.column, special | ((numbers > 0) & (numbers <= closed)))
            empty = (starts[0] + ends[0]).item()
            starts[blank] = ends[blank] = -torch.inf    # Token 0 has no letters, so it is also blank.
            # For each start, the best end is at the start or after it, and not too far.
            windows = nn.functional.pad(ends, (0, LONGEST_VALUE - 1), value=-torch.inf).unfold(0, LONGEST_VALUE, 1)
            best, steps = windows.max(1)
            first = int((starts + best).argmax())
            chance = (starts[first] + best[first]).item()
            if (empty >= chance and not required) or chance == -torch.inf:
                return 0, 0, empty
            return first, first + int(steps[first]), chance

        def sure(path: str, chance: float) -> float:
            """Count the probability for the full answer, and correct it for this value."""
            nonlocal total
            total += chance
            return to_confidence(self.correction.get(path, (1.0, 0.0)), chance)

        def copy(part: Field, first: int, last: int, chance: float) -> tuple:
            """Copy a value from the text."""
            value = text[places[first][0]:places[last][1]].strip() if first else None
            if value is not None and part.kind == "number":
                found = NUMBER.search(value)
                value = int(re.sub(r"\D", "", found[0])) if found else None
            return value, sure(part.path, chance)

        def visit(part: Field, anchor: int) -> tuple:
            """Give one part of the answer and its confidence."""
            if part.kind == "object":
                found = {name: visit(child, anchor) for name, child in part.children.items()}
                return tuple({name: pair[number] for name, pair in found.items()} for number in range(2))
            if part.kind == "choice":
                scores = self.model.choose(vectors[anchor])[part.column:part.column + len(part.options)]
                best = scores.float().log_softmax(0).cpu().max(0)
                return part.options[best.indices], sure(part.path, best.values.item())
            if part.kind != "list":
                return copy(part, *ask(part, anchor, 0, not part.optional))
            items, before, closed = [], anchor, 0
            while len(items) < MOST_ITEMS:
                first, last, chance = ask(part.key, before, closed, required=False)
                if not first:
                    sure("", chance)                    # "No more items" is a part of the full answer only.
                    break
                before = closed = first
                key = copy(part.key, first, last, chance)
                if part.item.kind == "text":
                    items.append(key)
                    continue
                found = {name: key if child is part.key else visit(child, first) for name, child in part.item.children.items()}
                items.append(tuple({name: pair[number] for name, pair in found.items()} for number in range(2)))
            return [value for value, _ in items], [chance for _, chance in items]

        result, confidence = visit(self.fields, 0)
        cut = len(self.tokenizer(text, truncation=True, max_length=self.max_length + 1)["input_ids"]) > self.max_length
        overall = 0.0 if cut else to_confidence(self.correction["overall"], total)
        return {"result": result, "confidence": {"overall": overall, **confidence}}

    def is_sure(self, answer: dict, text: str) -> bool:
        """Tell if the answer is sufficient, so that the slower language model is not necessary.

        Args:
            answer: The answer of extract().
            text: The text.

        Returns:
            True if the confidence is at the limit or above it. The limit comes from separate texts, where 95% of such answers were
            correct. If the answer has a null, the text must also have nothing that agrees with ask_if_empty, for example a commit number.
        """
        def has_null(value) -> bool:
            if isinstance(value, dict | list):
                return any(map(has_null, value.values() if isinstance(value, dict) else value))
            return value is None

        if answer["confidence"]["overall"] < self.limit:
            return False
        return not (self.ask_if_empty and self.ask_if_empty.search(text) and has_null(answer["result"]))

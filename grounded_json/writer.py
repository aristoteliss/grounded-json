"""Write the JSON answer together with a language model: the code writes the fixed parts, and the model writes the values.

In the answer {"affected_products": [{"name": "Foo", "version_text": null}]}, only Foo and null come from the text. The
rest is the same in each answer. Thus, the code writes it, and the model does not lose time with it. The code also permits
only values that are in the text, so the answer always agrees with the schema and never has an invented value.

This file does not know the subject and does not know the program that runs the model. The fields come from a Pydantic class, and
the model is an object with three methods: see Model. extract.py uses it with llama.cpp.

The model still selects each token of a value and each end of a list. The code only refuses a token that cannot be correct,
and then takes the next most probable one.
"""
import json
import math
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from grounded_json.fields import NUMBER, Field

CLOSED = re.compile(rb'(?:[^"\\]|\\.)*"', re.DOTALL)
"""The inside of a JSON string and its last quote. The quote in \\" does not end the string."""

FIRST_TOKENS = 64
"""The number of the most probable tokens that the code tries if the best one is not good. If none of them is good, it tries all
the tokens, and this needs some milliseconds. The number changes only the time and not the answer."""


class Model(Protocol):
    """What the writer needs from a language model. A Protocol is the same idea as an interface in TypeScript."""

    def read(self, ids: list[int]) -> np.ndarray:
        """Read some more tokens and give the score of each possible next token."""

    def encode(self, text: bytes) -> list[int]:
        """Divide a fixed part of the answer into tokens, without special tokens."""

    def piece(self, token: int) -> bytes:
        """Give the bytes of a token. A special token, for example the stop token, has no bytes."""


@dataclass
class State:
    """What is possible after the first part of an answer."""

    good: bool
    """False if no correct answer starts with this."""

    complete: bool = False
    """True if this is a full answer."""

    fixed: bytes = b""
    """The next bytes, if the code already knows them. Empty: the model must select."""

    path: str = ""
    """The field of the value that the model writes now, for example "affected_products[].name". Empty: it decides
    something else, for example if there is one more item."""

    start: int = 0
    """The place in the answer where this value starts. Two values of the same field have different places."""


class Shape:
    """All the correct answers for one text: the JSON of the schema, with values that are in the text."""

    def __init__(self, fields: Field, text: str):
        """Prepare the text for the search.

        A value is written in JSON, so the text gets the same form: a quote becomes \\". A new line is the same as a space.
        Thus, there are two forms of the text: the exact one, and one with normal spaces.

        Args:
            fields: The fields from read_fields().
            text: The text.
        """
        self.fields = fields
        self.sources = [json.dumps(form, ensure_ascii=False)[1:-1].encode() for form in (text, " ".join(text.split()))]
        self.numbers = sorted({str(int(re.sub(r"\D", "", found))).encode() for found in NUMBER.findall(text)})

    def check(self, data: bytes) -> State:
        """Tell if a correct answer can start with these bytes, and what is possible next.

        write_answer() calls it for each token that the model wants. It is useful because this one function has all the
        rules. It reads the full answer each time, but an answer has only some hundred bytes.

        Args:
            data: The first part of an answer.

        Returns:
            The State.
        """
        possible: list[tuple[bytes | None, str, int]] = []      # The next bytes, the field, and the start of the value.

        def write(options: list[bytes], starts: set[int], part: Field | None = None) -> set[int]:
            """Read one of the options, and give the places after it."""
            ends = set()
            for start in starts:
                for option in options:
                    if data.startswith(option, start):
                        ends.add(start + len(option))
                    elif option.startswith(data[start:]):
                        possible.append((option[len(data) - start:], part.path if part else "", start))
            return ends

        def copy(part: Field, starts: set[int], before: bytes) -> set[int]:
            """Read a text value. It must be a piece of the text."""
            ends = set()
            for start in write([before + b'"'], starts, part):
                closed = CLOSED.match(data, start)
                value = data[start:closed.end() - 1] if closed else data[start:]
                if value[:1].isspace() or not any(value in source for source in self.sources):
                    continue
                if closed and value and not value[-1:].isspace():
                    ends.add(closed.end())
                elif not closed:
                    possible.append((None, part.path, start - 1 - len(before)))
            return ends

        def read(part: Field, starts: set[int], before: bytes = b"") -> set[int]:
            """Read one part of the answer. "before" is the space after the name of a field."""
            if part.kind == "object":
                for number, (name, child) in enumerate(part.children.items()):
                    label = json.dumps(name, ensure_ascii=False).encode() + b":"
                    starts = read(child, write([b", " + label if number else before + b"{" + label], starts), b" ")
                return write([b"}"], starts)
            if part.kind == "list":
                starts = write([before + b"["], starts)
                ends, items = write([b"]"], starts), read(part.item, starts)
                while items:
                    ends |= write([b"]"], items)
                    items = read(part.item, write([b", "], items))
                return ends
            if part.kind == "choice":
                return write([before + json.dumps(option, ensure_ascii=False).encode() for option in part.options],
                             starts, part)
            empty = write([before + b"null"], starts, part) if part.optional else set()
            if part.kind == "number":
                return empty | write([before + number for number in self.numbers], starts, part)
            return empty | copy(part, starts, before)

        complete = len(data) in read(self.fields, {0})
        if not possible:
            return State(good=complete, complete=complete)
        _, path, start = next((option for option in possible if option[1]), possible[0])
        options = {option for option, _, _ in possible}
        only = options.pop() if len(options) == 1 and not complete else None
        # The space or the quote after a fixed part belongs to the first token of the value, so the code never writes it.
        fixed = only if only and (only.endswith(b":") or self.check(data + only).complete) else b""
        return State(True, complete, fixed, path, start)


def select_token(scores: np.ndarray, model: Model, shape: Shape, data: bytes) -> tuple[int, float] | None:
    """Take the most probable token that can continue the answer.

    write_answer() calls it for each token that the code does not know. It is useful because the model decides, and the
    code only refuses what cannot be correct.

    Args:
        scores: The score of each token, from the model.
        model: The model, for the bytes of a token.
        shape: The correct answers.
        data: The answer until now.

    Returns:
        A tuple (token, natural logarithm of its probability). The probability compares it with all the tokens, also with
        the refused ones. Thus, a model that wanted an incorrect token gets a low confidence. None if no token is good.
    """
    def find() -> int | None:
        """Look at the best token, then at the best 64, and then at all of them. The first step is almost always sufficient."""
        first_bytes = set(range(256))
        for count in (1, FIRST_TOKENS, len(scores)):
            count = min(count, len(scores))
            if count == len(scores):
                # There are more than 200,000 tokens. The first byte removes most of them, and it also shows if nothing is possible.
                first_bytes = {byte for byte in first_bytes if shape.check(data + bytes([byte])).good}
                if not first_bytes:
                    return None
            best = np.array([scores.argmax()]) if count == 1 else np.argpartition(scores, -count)[-count:]
            for token in map(int, best[np.argsort(-scores[best], kind="stable")]):
                piece = model.piece(token)
                if piece and piece[0] in first_bytes and shape.check(data + piece).good:
                    return token
        return None

    token = find()
    if token is None:
        return None
    highest = scores.max()
    total = math.log(float(np.exp(scores - highest).sum(dtype=np.float64)))
    return token, float(scores[token] - highest) - total


def write_answer(model: Model, prompt: list[int], shape: Shape, max_new_tokens: int) -> dict:
    """Write the answer for one prompt.

    The model reads its last token and the next fixed part at the same time.
    It is useful because one step with ten tokens needs almost the same time as one step with one token.

    Args:
        model: The model. It must be ready for a new text.
        prompt: The tokens of the prompt.
        shape: The correct answers for this text.
        max_new_tokens: The maximum number of tokens in the answer, with the fixed parts.

    Returns:
        A dict with "answer" (the JSON as text), "finished", and "chances": a list with the path and the logarithm of the
        probability of each value, in the order of the answer. The path "" is for the decisions about the lists.
    """
    data, waiting, used = b"", list(prompt), 0
    chances: dict[tuple[str, int], float] = {}
    while not (state := shape.check(data)).complete and used < max_new_tokens:
        if state.fixed:
            ids = model.encode(state.fixed)
            data += state.fixed
            waiting += ids
            used += len(ids)
            continue
        if not (found := select_token(model.read(waiting), model, shape, data)):
            break
        token, chance = found
        key = (state.path, state.start if state.path else -1)
        chances[key] = chances.get(key, 0.0) + chance
        data += model.piece(token)
        waiting = [token]
        used += 1
    return {"answer": data.decode("utf-8", "replace"), "finished": state.complete,
            "chances": [[path, round(chance, 5)] for (path, _), chance in chances.items()]}

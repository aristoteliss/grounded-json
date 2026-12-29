"""Tests for writer.py: the fixed parts, the values that are in the text, and the probabilities.

The models here have one token for each byte, and some longer tokens, as a real tokenizer.
"""
import json
import math

import numpy as np
import pytest

from pydantic import BaseModel

from grounded_json.confidence import to_confidence
from grounded_json.extract import Extraction
from grounded_json.fields import read_fields
from grounded_json.writer import Shape, select_token, write_answer

TEXT = 'Foo "Pro" before 2.1 and Bar\\Baz\n3.x have a bug. Ωmega is safe.'


@pytest.fixture(scope="module")
def fields():
    return read_fields(Extraction)


class Recall(BaseModel):
    """A different subject: the writer needs no new code for it."""

    product: str
    brand: str | None
    lots: list[str]
    units: int | None
    refund: bool


class Wants:
    """A model that wants to write one text. At each step, the longest token that agrees with it has the highest score."""

    tokens = [bytes([number]) for number in range(256)] + [
        b' "', b'",', b'"}', b'"},', b"null", b" null", b' [{"', b" []", b"]}", b"Foo", b"", b'": "']

    def __init__(self, wanted: str, sure: float = 30.0):
        self.wanted, self.sure = wanted.encode(), sure
        self.written, self.steps, self.asked = b"", 0, []

    def read(self, ids):
        self.asked.append(ids)
        self.steps += 1
        self.written += b"".join(self.tokens[token] for token in ids if token < len(self.tokens))
        left = self.wanted[len(self.written):] if self.wanted.startswith(self.written) else b""
        return np.array([self.sure * len(token) / 4 if token and left.startswith(token) else 0.0
                         for token in self.tokens], dtype=np.float32)

    def encode(self, text):
        return list(text)

    def piece(self, token):
        return self.tokens[token]


def write(model, fields, text=TEXT, longest=500):
    return write_answer(model, [len(model.tokens)], Shape(fields, text), longest)     # The prompt has one unknown token.


def label_of(*products):
    return {"affected_products": [{"name": name, "version_text": version} for name, version in products]}


@pytest.mark.parametrize("products", [
    [], [("Foo", None)], [('Foo "Pro"', "before 2.1")], [("Foo", "before 2.1"), ("Bar\\Baz", "3.x"), ("Ωmega", None)],
    [("Bar\\Baz 3.x", None)],                                        # A new line in the text is the same as a space.
    [("Bar\\Baz\n3.x", None)],
])
def test_a_good_model_writes_its_answer_without_a_change(fields, products):
    wanted = json.dumps(label_of(*products), ensure_ascii=False)
    model = Wants(wanted)
    answer = write(model, fields)
    assert answer["answer"] == wanted and answer["finished"]
    assert model.steps < len(wanted) / 2                             # The code wrote the names of the fields.


def test_a_different_subject_works_without_new_code():
    text = "Acme recalls 1,200 lamps, lots A1 and B2. You get your money back."
    label = {"product": "lamps", "brand": "Acme", "lots": ["A1", "B2"], "units": 1200, "refund": True}
    answer = write(Wants(json.dumps(label)), read_fields(Recall), text)
    assert json.loads(answer["answer"]) == label
    assert [path for path, _ in answer["chances"] if path] == ["product", "brand", "lots[]", "lots[]", "units", "refund"]


@pytest.mark.parametrize("wanted", [
    '{"affected_products": [{"name": "Invented", "version_text": null}]}',
    '{"affected_products": [{"name": null, "version_text": null}]}',  # The schema does not permit null for a name.
    '{"affected_products": [{"name": "", "version_text": null}]}',
    '{"affected_products": [{"name": " Foo", "version_text": null}]}',
    "Here is the JSON:",
])
def test_an_incorrect_answer_is_not_possible(fields, wanted):
    answer = write(Wants(wanted), fields, "Foo 2.1 has a bug.")
    shape = Shape(fields, "Foo 2.1 has a bug.")
    assert answer["answer"] != wanted and shape.check(answer["answer"].encode()).good
    if answer["finished"]:
        for product in json.loads(answer["answer"])["affected_products"]:
            assert product["name"].strip() and product["name"] in "Foo 2.1 has a bug."


def test_the_code_stops_at_the_limit(fields):
    answer = write(Wants(json.dumps(label_of(("Foo", "before 2.1")))), fields, longest=30)
    assert not answer["finished"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(answer["answer"])


def test_the_fixed_part_never_has_the_first_character_of_a_value(fields):
    shape = Shape(fields, TEXT)
    assert shape.check(b"").fixed == b'{"affected_products":'
    assert shape.check(b'{"affected_products":').fixed == b""        # The model selects " []" or ' [{"'.
    assert shape.check(b'{"affected_products": [{"').fixed == b'name":'
    state = shape.check(b'{"affected_products": [{"name":')
    assert (state.fixed, state.path) == (b"", "affected_products[].name")
    assert shape.check(b'{"affected_products": [{"name": "Foo"').fixed == b', "version_text":'
    assert shape.check(b'{"affected_products": []').fixed == b"}"
    assert shape.check(b'{"affected_products": []}').complete


@pytest.mark.parametrize("data, good", [
    (b'{"affected_products": [{"name": "Foo \\"Pro\\"', True), (b'{"affected_products": [{"name": "Foo \\', True),
    (b'{"affected_products": [{"name": "Foo "', False), (b'{"affected_products": [{"name": "foo', False),
    (b'{"affected_products": [{"name": "Bar\\\\Baz"', True), ('{"affected_products": [{"name": "Ω'.encode()[:-1], True),
    (b'{"affected_products": [ ', False), (b"[", False), (b'{"affected_products": []}x', False),
])
def test_a_value_is_a_piece_of_the_text(fields, data, good):
    assert Shape(fields, TEXT).check(data).good == good


def test_a_refused_token_makes_the_confidence_low(fields):
    good = write(Wants(json.dumps(label_of(("Foo", None)))), fields)
    bad = write(Wants(json.dumps(label_of(("Fox", None)))), fields)
    assert good["chances"][1][0] == "affected_products[].name"
    assert math.exp(good["chances"][1][1]) > 0.5 > math.exp(bad["chances"][1][1])


def test_an_answer_without_a_next_token_stops_immediately(fields):
    """The text ends with a space, so the value "Foo " cannot end and cannot continue. The code must not try each token."""
    shape = Shape(fields, "Foo ")
    data, asked = b'{"affected_products": [{"name": "Foo ', []

    class Many(Wants):
        def piece(self, token):
            asked.append(token)
            return b"x"

    assert shape.check(data).good
    assert select_token(np.arange(200_000, dtype=np.float32), Many(""), shape, data) is None and len(asked) < 100


def test_a_good_token_with_a_very_low_score_is_found(fields):
    scores = np.zeros(1000, dtype=np.float32)
    scores[5] = -50.0

    class One(Wants):
        def piece(self, token):
            return b' [{"' if token == 5 else b"x"

    token, chance = select_token(scores, One(""), Shape(fields, TEXT), b'{"affected_products":')
    assert token == 5 and chance < -50


def test_the_correction_makes_a_sure_model_less_sure():
    assert to_confidence([1.0, 0.0], math.log(0.9)) == 0.9
    assert 0.5 < to_confidence([0.7, -0.4], math.log(0.99)) < 0.99


def test_the_model_reads_each_token_one_time(fields):
    model = Wants(json.dumps(label_of(("Foo", None))))
    answer = write(model, fields)
    read = [token for ids in model.asked for token in ids][1:]
    assert answer["answer"].encode().startswith(b"".join(model.tokens[token] for token in read))

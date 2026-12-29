"""Read the fields of an answer from a Pydantic class. The two models then know the structure of the JSON."""
import re
from dataclasses import dataclass, field

from pydantic import BaseModel

NUMBER = re.compile(r"\d+(?:[.,]\d{3})*")
"""A number without a fraction, possibly with a separator for the thousands, for example "5,000"."""


@dataclass
class Field:
    """One part of the answer: an object, a list or a simple value."""

    kind: str
    """"object", "list", "text", "number", or "choice" for a value from a short list, for example true or false."""

    path: str
    """The place in the answer without the numbers of the items, for example "affected_products[].name"."""

    optional: bool = False
    """True if the value can be null."""

    children: dict = field(default_factory=dict)
    """The fields of an object, by name."""

    item: "Field | None" = None
    """The form of each item of a list."""

    options: list = field(default_factory=list)
    """The permitted values of a choice."""

    column: int = 0
    """The place of the scores of this field in the output of the encoder."""

    @property
    def key(self) -> "Field":
        """The value that shows where a list item starts: its first text. For a product, this is the name."""
        item = self.item
        return item if item.kind == "text" else next(child for child in item.children.values() if child.kind == "text")


def read_fields(answer: type[BaseModel]) -> Field:
    """Find the fields of the answer.

    Pydantic can describe a class as a JSON schema, which is a dict with a fixed form. The function goes through this dict and
    makes one Field for each part. Thus, a new subject needs only a new class.

    Args:
        answer: The class of the full answer.

    Returns:
        The Field of the full answer. Its parts are in "children" and "item".

    Raises:
        ValueError: The class has a part that the models do not know, for example a number with a fraction.
    """
    schema = answer.model_json_schema()
    counts = {"text": 0, "choice": 0}

    def read(part: dict, path: str) -> Field:
        optional = False
        if "anyOf" in part:                             # The form of "str | None".
            others = [option for option in part["anyOf"] if option.get("type") != "null"]
            if len(others) != 1:
                raise ValueError(f"The field '{path}' can have different types.")
            part, optional = others[0], len(others) < len(part["anyOf"])
        if "$ref" in part:                              # A class in a class.
            part = schema["$defs"][part["$ref"].rsplit("/", 1)[-1]]
        kind = part.get("type")
        options = part.get("enum") or ([part["const"]] if "const" in part else [])
        options = [False, True] if kind == "boolean" else options
        if options:
            options = [None, *options] if optional else options
            counts["choice"] += len(options)
            return Field("choice", path, optional, options=options, column=counts["choice"] - len(options))
        if kind in ("string", "integer"):
            counts["text"] += 1
            return Field("text" if kind == "string" else "number", path, optional, column=2 * (counts["text"] - 1))
        if kind == "object" and "properties" in part and not optional:
            return Field("object", path, children={
                name: read(child, f"{path}.{name}" if path else name) for name, child in part["properties"].items()})
        if kind == "array" and not optional:
            return Field("list", path, item=read(part["items"], f"{path}[]"))
        raise ValueError(f"The models do not know the field '{path}'. They know text, whole numbers, true/false, values from a "
                         "list of options, objects and lists.")

    return read(schema, "")


def walk(part: Field) -> list[Field]:
    """Get all the simple values of the answer, in the order of the class. The encoder has one output for each of them."""
    if part.kind == "list":
        return walk(part.item)
    if part.kind == "object":
        return [value for child in part.children.values() for value in walk(child)]
    return [part]

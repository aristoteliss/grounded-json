"""Tests for encoder.py, with a very small encoder that has random weights. They need PyTorch: pip install ".[encoder]" """
import json

import pytest

torch = pytest.importorskip("torch")
from pydantic import BaseModel
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from grounded_json.encoder import Encoder, Pointer
from grounded_json.extract import Extraction, Extractor
from grounded_json.fields import read_fields

TEXT = "Foo Server before 2.1 and Bar 3.x have a bug . Lot 5,000 is safe ."


class Recall(BaseModel):
    """A different subject, with each type of field."""

    product: str
    brand: str | None
    lots: list[str]
    units: int | None
    refund: bool


def make_encoder(folder, answer=Extraction, seed=0, **changes) -> Encoder:
    """Write the files of a small encoder with random weights, and load them as a real one."""
    torch.manual_seed(seed)
    words = {word: number for number, word in enumerate(["[PAD]", "[CLS]", "[SEP]", "[UNK]", *dict.fromkeys(TEXT.split())])}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]",
                            unk_token="[UNK]").save_pretrained(folder)
    config = ModernBertConfig(vocab_size=len(words), hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
                              pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2)
    config.save_pretrained(folder)
    fields = read_fields(answer)
    model = Pointer(ModernBertModel(config), fields)
    save_file({name: weight.contiguous() for name, weight in model.state_dict().items()}, folder / "model.safetensors")
    about = {"correction": {"overall": [1.0, 0.0]}, "limit": 0.5, "max_length": 64, "ask_if_empty": "[0-9a-f]{7}"} | changes
    (folder / "encoder.json").write_text(json.dumps(about))
    return Encoder(folder, fields)


@pytest.mark.parametrize("seed", range(8))
def test_each_value_is_in_the_text(tmp_path, seed):
    answer = make_encoder(tmp_path, seed=seed).extract(TEXT)
    Extraction.model_validate(answer["result"])
    products = answer["result"]["affected_products"]
    assert all(value is None or value in TEXT for product in products for value in product.values())
    assert len(answer["confidence"]["affected_products"]) == len(products)
    assert 0 <= answer["confidence"]["overall"] <= 1


@pytest.mark.parametrize("seed", range(4))
def test_a_different_subject_needs_no_new_code(tmp_path, seed):
    result = make_encoder(tmp_path, Recall, seed).extract(TEXT)["result"]
    Recall.model_validate(result)
    assert result["product"] in TEXT and all(lot in TEXT for lot in result["lots"])


def test_a_cut_text_is_never_sure(tmp_path):
    encoder = make_encoder(tmp_path, max_length=8, limit=0.01)
    answer = encoder.extract(TEXT)
    assert answer["confidence"]["overall"] == 0 and not encoder.is_sure(answer, TEXT)


def test_a_null_is_not_sure_if_the_text_has_the_pattern(tmp_path):
    encoder = make_encoder(tmp_path)
    empty = {"result": {"affected_products": [{"name": "Foo", "version_text": None}]}, "confidence": {"overall": 0.9}}
    full = {"result": {"affected_products": [{"name": "Foo", "version_text": "2.1"}]}, "confidence": {"overall": 0.9}}
    assert encoder.is_sure(empty, "Foo 2.1") and not encoder.is_sure(empty, "Foo 98760f5")
    assert encoder.is_sure(full, "Foo 98760f5") and not encoder.is_sure(full | {"confidence": {"overall": 0.4}}, "Foo")


class Writer(Extractor):
    """The two models, but the language model is not real."""

    def __init__(self, encoder, error=False):
        self.encoder, self.model, self.error = encoder, True, error

    def write(self, text):
        if self.error:
            raise ValueError("The text is too long.")
        return {"result": "written", "confidence": {"overall": 0.7}}


def test_the_language_model_answers_only_if_the_encoder_is_not_sure(tmp_path):
    encoder = make_encoder(tmp_path)
    encoder.limit = 0.0
    encoder.ask_if_empty = None
    assert Writer(encoder).extract(TEXT)["answered_by"] == "encoder"
    encoder.limit = 1.01
    assert Writer(encoder).extract(TEXT)["result"] == "written"
    assert Writer(encoder, error=True).extract(TEXT)["answered_by"] == "encoder"


def test_one_model_is_necessary():
    with pytest.raises(ValueError, match="Give the language model"):
        Extractor()

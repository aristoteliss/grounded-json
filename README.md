# grounded-json

[![Hugging Face Encoder](https://img.shields.io/badge/Hugging_Face-Encoder_ModernBERT-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/aristotelis/grounded-json-cve-ghsa-modernbert)
[![Hugging Face Language Model](https://img.shields.io/badge/Hugging_Face-Qwen3.5--0.8B-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/aristotelis/grounded-json-cve-ghsa-qwen3.5-0.8b)

**Models on Hugging Face:** [Encoder (`aristotelis/grounded-json-cve-ghsa-modernbert`)](https://huggingface.co/aristotelis/grounded-json-cve-ghsa-modernbert) | [Language model (`aristotelis/grounded-json-cve-ghsa-qwen3.5-0.8b`)](https://huggingface.co/aristotelis/grounded-json-cve-ghsa-qwen3.5-0.8b)

![A security text goes to ModernBERT, which answers in about 16 ms. If it is not sure, Qwen3.5-0.8B answers. The result is JSON with only values from the text. 93.3% of the CVE texts are correct, with a mean time of 56 ms.](docs/grounded-json.png)

Two small models read a text and give JSON. **They can only copy values that are in the text, word for word, and each value has a confidence.**

Each subject has its own pair of models. The first subject is cybersecurity: the affected products and their versions.

The text:

```text
A buffer overflow in Acme Foo Server 2.0 before 2.4.1 and Acme Bar Client through 5.3 allows remote attackers to run code.
Acme Foo Server 3.1 is not affected.
```

The full response:

```json
{
  "result": {
    "affected_products": [
      {"name": "Acme Foo Server", "version_text": "2.0 before 2.4.1"},
      {"name": "Acme Bar Client", "version_text": "through 5.3"}
    ]
  },
  "confidence": {
    "overall": 0.9554,
    "affected_products": [
      {"name": 0.9824, "version_text": 0.9801},
      {"name": 0.9881, "version_text": 0.9602}
    ]
  },
  "answered_by": "encoder"
}
```

Version 3.1 is not in the response, because it is not affected. Each value has its own confidence.

## How it works

```text
text → encoder (16 ms) → sure?  yes → JSON with a confidence
                                no  → the language model writes the JSON, with a confidence
```

- **The fast model answers first.** An encoder (ModernBERT) marks the values in the text and does not write ([encoder.py](grounded_json/encoder.py)).
- **No invented values.** For the difficult texts, a small language model (Qwen3.5-0.8B) selects the values, and the code writes the fixed parts of the JSON. The code refuses each token that is not in the text ([writer.py](grounded_json/writer.py)).
- **A confidence that means something.** It is corrected with separate texts, so a person looks only at the answers that are not sure.
- **A fair selection.** A fixed rule selected the models with separate exams. The tests never select.

## Results

Texts with all products **and** all versions correct:

| Test | Encoder | Language model | The two together |
|---|---|---|---|
| 300 CVE texts | 90.3% | 90.0% | **93.3%** |
| 100 CVE texts, half of them difficult | 88.0% | 88.0% | **91.0%** |
| 150 other texts: emails, reports, changelogs | 75.3% | 78.0% | **80.0%** |

A CVE text needs 56 ms on average, on a laptop with a GPU of 6 GB.

## Run it

```bash
git clone https://github.com/aristoteliss/grounded-json && cd grounded-json
pip install ".[encoder]" --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
grounded-json --encoder aristotelis/grounded-json-cve-ghsa-modernbert --model aristotelis/grounded-json-cve-ghsa-qwen3.5-0.8b --text "Foo Server before 2.1 has a buffer overflow."
```

```python
from grounded_json import Extractor

extractor = Extractor(model="aristotelis/grounded-json-cve-ghsa-qwen3.5-0.8b", encoder="aristotelis/grounded-json-cve-ghsa-modernbert")     # Or only one of them.
answer = extractor.extract("Foo Server before 2.1 has a buffer overflow.")
print(answer["result"], answer["confidence"]["overall"], answer["answered_by"])
```

The models and their limits are on Hugging Face: [encoder](https://huggingface.co/aristotelis/grounded-json-cve-ghsa-modernbert), [language model](https://huggingface.co/aristotelis/grounded-json-cve-ghsa-qwen3.5-0.8b). The data and the training code are private.

License of the code and the models: [AGPL-3.0](LICENSE)

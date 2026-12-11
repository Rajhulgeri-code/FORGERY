from types import SimpleNamespace

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from backend.ml.zero_shot_document_classifier import (
    PROMPT_DESCRIPTIONS,
    SiglipZeroShotDocumentClassifier,
)


def test_siglip_zero_shot_averages_prompt_scores_and_returns_project_classes():
    class Processor:
        def __call__(self, *, text, images, padding, return_tensors):
            assert len(text) == len(PROMPT_DESCRIPTIONS) * 2
            assert images.size == (224, 224)
            assert padding == "max_length"
            assert return_tensors == "pt"
            return {
                "pixel_values": torch.zeros((1, 3, 224, 224)),
                "input_ids": torch.zeros((len(text), 8), dtype=torch.long),
            }

    class Model:
        def __call__(self, **inputs):
            assert inputs["pixel_values"].shape == (1, 3, 224, 224)
            assert inputs["input_ids"].shape == (len(PROMPT_DESCRIPTIONS) * 2, 8)
            logits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 4.0, 4.0] + [0.0] * 8])
            return SimpleNamespace(logits_per_image=logits)

    classifier = SiglipZeroShotDocumentClassifier(device="cpu")
    classifier.processor = Processor()
    classifier.model = Model()

    result = classifier.predict(np.zeros((400, 800, 3), dtype=np.uint8))

    assert result.predicted_class == "Cheque"
    assert result.confidence > result.probabilities["Aadhaar card"]
    assert set(result.probabilities) == set(PROMPT_DESCRIPTIONS)


def test_siglip_letterboxes_portrait_images_without_cropping():
    rgb_image = np.zeros((400, 200, 3), dtype=np.uint8)

    prepared = SiglipZeroShotDocumentClassifier._prepare_image(rgb_image)
    pixels = np.asarray(prepared)

    assert prepared.size == (224, 224)
    assert np.all(pixels[:, :55] == 255)
    assert np.all(pixels[:, 57:167] == 0)


def test_siglip_model_cache_miss_does_not_retry_or_access_network(monkeypatch):
    snapshot_calls = []
    model_calls = []
    huggingface_hub = ModuleType("huggingface_hub")

    def missing_snapshot(*_args, **kwargs):
        snapshot_calls.append(kwargs)
        raise OSError("model weights are not cached")

    huggingface_hub.snapshot_download = missing_snapshot
    transformers = ModuleType("transformers")
    transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: pytest.fail("uncached model files should fail before loading")
    )
    transformers.AutoModel = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: model_calls.append(kwargs)
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    classifier = SiglipZeroShotDocumentClassifier(device="cpu")

    with pytest.raises(OSError, match="not cached"):
        classifier._load_model()
    with pytest.raises(OSError, match="skipping repeated model loads"):
        classifier._load_model()

    assert snapshot_calls == [{
        "repo_id": "google/siglip2-base-patch16-224",
        "revision": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        "local_files_only": True,
    }]
    assert model_calls == []

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.baselines.zero_shot import (
    logits_to_probabilities,
    ordered_prompts,
    predict_prompt_sets,
    validation_predictions,
    validation_records,
)
from src.common.constants import get_class_names
from src.common.predictions import match_predictions


@pytest.mark.parametrize("prompt_set", ["P1", "P2"])
def test_prompts_in_central_class_order(prompt_set):
    ripeness = ordered_prompts("ripeness", prompt_set)
    quality = ordered_prompts("quality", prompt_set)
    ripeness_terms = ("an unripe", "half-ripe" if prompt_set == "P1" else "partially ripe",
                      "a ripe", "an overripe")
    quality_terms = ("high-quality", "medium-quality" if prompt_set == "P1" else "minor surface",
                     "defective")
    for prompts, terms in ((ripeness, ripeness_terms), (quality, quality_terms)):
        assert len(prompts) == len(terms)
        assert all(term in prompt for prompt, term in zip(prompts, terms, strict=True))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_logits_rejected(invalid):
    with pytest.raises(ValueError, match="finite CLIP logits"):
        logits_to_probabilities(torch.tensor([[0.0, invalid, 1.0]]))


def test_softmax_and_argmax():
    probabilities = logits_to_probabilities(torch.tensor([[0.0, 2.0, 1.0], [2.0, 2.0, 0.0]]))
    weights = np.exp([0.0, 2.0, 1.0])
    np.testing.assert_allclose(probabilities[0], weights / weights.sum())
    np.testing.assert_allclose(probabilities.sum(dim=1), [1, 1])
    assert probabilities.argmax(dim=1).tolist() == [1, 0]


class SyntheticDataset:
    task = "quality"

    def __init__(self, split="val"):
        self.split = split
        self.reads = []
        self.records = [
            {"sample_id": str(i), "task": self.task, "dataset_id": "synthetic",
             "relative_path": f"{i}.jpg", "class_name": label, "label": str(i),
             "group_id": f"g{i}", "split": split, "sha256": hashlib.sha256(str(i).encode()).hexdigest()}
            for i, label in enumerate(get_class_names(self.task))
        ]

    def __len__(self):
        return len(self.records)

    def get_rgb(self, index):
        self.reads.append(index)
        return index


class ToyCLIP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.batches = 0

    def forward(self, pixel_values, input_ids):
        assert not self.training and not torch.is_grad_enabled() and not self.weight.requires_grad
        self.batches += 1
        scores = self.weight * pixel_values * input_ids
        return SimpleNamespace(logits_per_image=scores)


def fake_processor(*, text=None, images=None, **kwargs):
    if text is not None:
        assert len(text) == 6
        return {"input_ids": torch.tensor([[0.0, 1.0, 2.0, 2.0, 1.0, 0.0]])}
    return {"pixel_values": torch.tensor(images, dtype=torch.float32).unsqueeze(1) + 1}


def test_shared_image_batches_frozen_weights_and_manifest_match():
    model = ToyCLIP()
    before = model.weight.detach().clone()
    dataset = SyntheticDataset()
    scores, _, _ = predict_prompt_sets(
        model, fake_processor, dataset, task="quality", device=torch.device("cpu"), batch_size=2,
    )
    assert dataset.reads == [0, 1, 2] and model.batches == 2
    torch.testing.assert_close(model.weight, before)
    assert model.weight.grad is None
    records = validation_records(dataset, task="quality")
    for values in scores.values():
        np.testing.assert_allclose(values.sum(axis=1), 1)
        rows = validation_predictions("quality", records, values)
        assert match_predictions(records, rows, task="quality", split="val") == list(zip(
            records, rows, strict=True,
        ))
    assert scores["P1"].argmax(axis=1).tolist() == [2, 2, 2]
    assert scores["P2"].argmax(axis=1).tolist() == [0, 0, 0]


def test_test_split_is_rejected_before_any_image_read():
    dataset = SyntheticDataset(split="test")
    with pytest.raises(ValueError, match="validation split"):
        predict_prompt_sets(ToyCLIP(), fake_processor, dataset, task="quality", device=torch.device("cpu"))
    assert dataset.reads == []


def test_explicit_final_test_scores_only_p2():
    dataset = SyntheticDataset(split="test")
    model = ToyCLIP()

    def processor(*, text=None, images=None, **kwargs):
        if text is not None:
            assert text == ordered_prompts(dataset.task, "P2")
            return {"input_ids": torch.tensor([[2.0, 1.0, 0.0]])}
        return fake_processor(images=images, **kwargs)

    with pytest.raises(ValueError, match="complete final test split"):
        predict_prompt_sets(model, processor, dataset, task=dataset.task, device=torch.device("cpu"),
                            split="test", limit=1)
    assert dataset.reads == []
    scores, _, _ = predict_prompt_sets(model, processor, dataset, task=dataset.task,
                                       device=torch.device("cpu"), split="test")
    assert list(scores) == ["P2"] and scores["P2"].argmax(axis=1).tolist() == [0, 0, 0]
    assert dataset.reads == [0, 1, 2] and model.batches == 1

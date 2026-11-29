import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import GradCAM, ShapleyCAM
from pytorch_grad_cam.utils.model_targets import (
    ClassifierOutputReST,
    ClassifierOutputTarget,
)


@pytest.fixture
def model_and_input():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 10),
    ).eval()
    x = torch.randn(2, 3, 16, 16)
    return model, x


def _shapley(model, x, targets):
    with ShapleyCAM(model, [model[0]]) as cam:
        return cam(input_tensor=x, targets=targets)


def test_default_target_is_rest(model_and_input):
    model, x = model_and_input
    categories = model(x).argmax(dim=1).tolist()
    default = _shapley(model, x, None)
    rest = _shapley(model, x, [ClassifierOutputReST(c) for c in categories])
    np.testing.assert_allclose(default, rest, rtol=1e-5, atol=1e-6)


def test_default_target_differs_from_gradcam(model_and_input):
    model, x = model_and_input
    shapley = _shapley(model, x, None)
    with GradCAM(model, [model[0]]) as cam:
        grad = cam(input_tensor=x, targets=None)
    assert np.abs(shapley - grad).max() > 1e-4


def test_logit_target_still_warns(model_and_input):
    # The zero-HVP warning itself comes from #619; an explicit logit target
    # must still trigger it.
    model, x = model_and_input
    categories = model(x).argmax(dim=1).tolist()
    with pytest.warns(UserWarning, match="second-order term is absent"):
        _shapley(model, x, [ClassifierOutputTarget(c) for c in categories])


def test_no_warning_for_default_target(model_and_input):
    model, x = model_and_input
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="ShapleyCAM second-order term is absent"
        )
        _shapley(model, x, None)


def test_gradcam_default_target_unchanged():
    assert GradCAM.default_target is ClassifierOutputTarget

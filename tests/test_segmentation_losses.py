import torch
import pytest

from car_insurance_sba.training.segmentation import (
    DEFAULT_CLASS_WEIGHTS,
    build_criterion,
    segmentation_loss,
)


def test_default_weight_count_matches_seven_classes():
    assert len(DEFAULT_CLASS_WEIGHTS) == 7
    assert all(value > 0 for value in DEFAULT_CLASS_WEIGHTS)


def test_weighted_cross_entropy_builds_and_returns_finite_loss():
    criterion = build_criterion("weighted_ce", torch.device("cpu"))
    logits = torch.randn(2, 7, 16, 16, requires_grad=True)
    target = torch.randint(0, 7, (2, 16, 16))
    loss = criterion(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_weighted_ce_dice_loss_backpropagates():
    criterion = build_criterion("weighted_ce_dice", torch.device("cpu"))
    logits = torch.randn(2, 7, 16, 16, requires_grad=True)
    target = torch.randint(0, 7, (2, 16, 16))
    loss = segmentation_loss(logits, target, criterion, "weighted_ce_dice")
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_invalid_class_weight_length_is_rejected():
    with pytest.raises(ValueError, match="Expected 7 class weights"):
        build_criterion("weighted_ce", torch.device("cpu"), [1.0, 1.0])


def test_invalid_loss_mode_is_rejected():
    with pytest.raises(ValueError, match="loss_mode"):
        build_criterion("unknown", torch.device("cpu"))

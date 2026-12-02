import torch
from car_insurance_sba.calibration import TemperatureScaler, expected_calibration_error, multiclass_brier_score

def test_temperature_scaler_returns_probabilities():
    logits = torch.tensor([[3.0, 0.1, -0.5], [0.2, 2.4, -0.1], [1.5, 0.0, -0.3], [0.1, 0.2, 2.0]])
    labels = torch.tensor([0, 1, 0, 2])
    scaler = TemperatureScaler().fit(logits, labels, max_iter=20)
    probabilities = scaler.predict_proba(logits)
    assert scaler.temperature > 0
    assert probabilities.shape == (4, 3)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(4), atol=1e-5)
    assert expected_calibration_error(probabilities, labels) >= 0
    assert multiclass_brier_score(probabilities, labels) >= 0

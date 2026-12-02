import torch
import torch.nn.functional as F

class TemperatureScaler:
    def __init__(self, temperature: float = 1.0):
        if temperature <= 0: raise ValueError("temperature must be positive")
        self.temperature=float(temperature)
    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100):
        logits=logits.detach().float().cpu(); labels=labels.detach().long().cpu()
        if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
            raise ValueError("Expected logits [N,C] and labels [N]")
        log_t=torch.tensor([0.0],requires_grad=True)
        optimizer=torch.optim.LBFGS([log_t],lr=0.1,max_iter=max_iter)
        def closure():
            optimizer.zero_grad()
            t=log_t.exp().clamp(0.05,20.0)
            loss=F.cross_entropy(logits/t,labels)
            loss.backward()
            return loss
        optimizer.step(closure)
        self.temperature=float(log_t.detach().exp().clamp(0.05,20.0))
        return self
    def transform_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature
    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.transform_logits(logits),dim=-1)

def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    probs=probs.detach().float().cpu(); labels=labels.detach().long().cpu()
    confidence, predictions=probs.max(dim=1); accuracy=predictions.eq(labels).float()
    edges=torch.linspace(0,1,n_bins+1); ece=torch.tensor(0.0)
    for i in range(n_bins):
        mask=(confidence > edges[i]) & (confidence <= edges[i+1])
        if mask.any():
            ece += mask.float().mean() * torch.abs(accuracy[mask].mean()-confidence[mask].mean())
    return float(ece)

def multiclass_brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    probs=probs.detach().float().cpu(); labels=labels.detach().long().cpu()
    one_hot=F.one_hot(labels,num_classes=probs.shape[1]).float()
    return float(((probs-one_hot)**2).sum(dim=1).mean())

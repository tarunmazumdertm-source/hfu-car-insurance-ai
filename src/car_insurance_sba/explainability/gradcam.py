import torch
import torch.nn.functional as F

class GradCAM:
    """Basic Grad-CAM for a chosen convolutional layer. Explanation quality still needs validation."""
    def __init__(self, model, target_layer):
        self.model=model; self.activations=None; self.gradients=None
        self.h1=target_layer.register_forward_hook(self._save_activation)
        self.h2=target_layer.register_full_backward_hook(self._save_gradient)
    def _save_activation(self, module, inputs, output): self.activations=output
    def _save_gradient(self, module, grad_input, grad_output): self.gradients=grad_output[0]
    def __call__(self, inputs, target_class: int, output_kind="classification"):
        self.model.zero_grad(set_to_none=True)
        output=self.model(inputs)
        if isinstance(output,dict): output=output["out"]
        if output_kind == "segmentation":
            score=output[:,target_class].mean()
        else:
            score=output[:,target_class].sum()
        score.backward(retain_graph=False)
        weights=self.gradients.mean(dim=(2,3),keepdim=True)
        cam=(weights*self.activations).sum(dim=1,keepdim=True).relu()
        cam=F.interpolate(cam,size=inputs.shape[-2:],mode="bilinear",align_corners=False)
        cam=cam[0,0]
        cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
        return cam.detach()
    def close(self):
        self.h1.remove(); self.h2.remove()

import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM: highlights the image regions that drove the model's prediction."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

    def __call__(self, image_tensor, class_idx=None):
        """
        Args:
            image_tensor: normalized tensor of shape (3, H, W) or (1, 3, H, W)
            class_idx: class to explain; if None, the predicted class is used
        Returns:
            cam: numpy array (H, W) with values in [0, 1]
            class_idx: the class that was explained
            confidence: softmax probability of that class
        """
        self.model.eval()

        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        device = next(self.model.parameters()).device
        image_tensor = image_tensor.to(device)

        activations, gradients = {}, {}

        def forward_hook(module, inputs, output):
            activations["value"] = output
            output.register_hook(lambda grad: gradients.__setitem__("value", grad))

        # The hook exists only during this call, so normal predictions are unaffected
        handle = self.target_layer.register_forward_hook(forward_hook)
        try:
            with torch.enable_grad():
                output = self.model(image_tensor)
                if class_idx is None:
                    class_idx = output.argmax(dim=1).item()
                confidence = F.softmax(output, dim=1)[0, class_idx].item()

                self.model.zero_grad()
                output[0, class_idx].backward()
        finally:
            handle.remove()

        weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations["value"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image_tensor.shape[2:], mode="bilinear", align_corners=False)

        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, class_idx, confidence
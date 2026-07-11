# /// script
# requires-python = "==3.13.0"
# dependencies = [
#   "torch==2.7.0",
# ]
# ///
import torch
from superpoint_pytorch_forScripting import SuperPoint, setup_paths

# Load model
model = SuperPoint(
    nms_radius=4,
    max_num_keypoints=20000,
    detection_threshold=0.005,
    remove_borders=4,
    descriptor_dim=256,
    channels=[64, 64, 128, 128, 256]
)
state_dict = torch.load("../../PyTorch/SuperPoint/weights/superpoint_v6_from_tf.pth", map_location='cpu')
model.load_state_dict(state_dict)
model.eval()

# Wrapper that takes a tensor and returns a tuple (batch size 1)
class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image):
        # image: [1, 1, H, W]
        out = self.m({"image": image})
        return out["keypoints"][0], out["keypoint_scores"][0], out["descriptors"][0]

wrapped = Wrapper(model)

# Trace with dummy input (H, W must be multiples of 8)
example_input = torch.randn(1, 1, 480, 640)
traced = torch.jit.trace(wrapped, example_input)
# traced = torch.jit.script(wrapped)
traced.save("superpoint_batchsize1_traced_20k.pt")

# Quick test
kp, sc, desc = traced(example_input)
print(f"Traced model works. Keypoints shape: {kp.shape}")
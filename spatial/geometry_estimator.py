
import torch
import numpy as np
from PIL import Image, ImageOps
from moge.model.v2 import MoGeModel


class GeometryEstimator:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Using device: {self.device}")

        self.model = MoGeModel.from_pretrained(
            "microsoft/moge-2-vits-normal"
        ).to(self.device).eval()

    def estimate(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")

        image_tensor = torch.from_numpy(
            np.array(image)
        ).float().permute(2, 0, 1) / 255.0

        image_tensor = image_tensor.to(self.device)

        output = self.model.infer(
            image_tensor,
            resolution_level=5,
            use_fp16=self.device.type == "cuda"
        )

        return {
            key: value.cpu().numpy()
            for key, value in output.items()
        }


if __name__ == "__main__":
    import sys

    estimator = GeometryEstimator()

    image = Image.open(sys.argv[1])
    result = estimator.estimate(image)

    depth = result["depth"]
    h, w = depth.shape

    print("\nGeometry estimation successful!")
    print("Depth map shape:", depth.shape)
    print("Point map shape:", result["points"].shape)
    print("Normal map shape:", result["normal"].shape)
    print("Camera intrinsics:\n", result["intrinsics"])
    print("Centre pixel depth:", depth[h // 2, w // 2], "m")
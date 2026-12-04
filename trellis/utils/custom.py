import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def preprocess_cond_image(image: Image.Image, image_size=518, bbox=None):
    """Preprocess an in-memory image; return conditioning tensor and cropped alpha."""
    if bbox is None:
        alpha = np.array(image.getchannel(3))
        bbox_nz = alpha.nonzero()
        if bbox_nz[0].size == 0:
            raise ValueError("empty alpha (no foreground) in conditioning image")
        b = [bbox_nz[1].min(), bbox_nz[0].min(), bbox_nz[1].max(), bbox_nz[0].max()]
        center = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
        hsize = np.maximum(b[2] - b[0], b[3] - b[1]) / 2 * 1.2
        bbox = (int(center[0] - hsize), int(center[1] - hsize),
                int(center[0] + hsize), int(center[1] + hsize))

    image = image.crop(bbox).resize((image_size, image_size), Image.Resampling.LANCZOS)
    alpha = image.getchannel(3)
    image = image.convert('RGB')
    image_tensor = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
    alpha_tensor = torch.tensor(np.array(alpha)).float() / 255.0
    image_tensor = image_tensor * alpha_tensor.unsqueeze(0)

    return image_tensor, alpha_tensor


@torch.no_grad()
def encode_image(image, dinov2, dinov2_transform):
    """Encode a preprocessed image batch using the native TRELLIS DINO path."""
    if isinstance(image, torch.Tensor):
        assert image.ndim == 4, "Image tensor should be batched (B, C, H, W)"
    elif isinstance(image, list):
        assert all(isinstance(i, Image.Image) for i in image), "Image list should be list of PIL images"
        image = [i.resize((518, 518), Image.Resampling.LANCZOS) for i in image]
        image = [np.array(i.convert('RGB')).astype(np.float32) / 255 for i in image]
        image = [torch.from_numpy(i).permute(2, 0, 1).float() for i in image]
        image = torch.stack(image).cuda()
    else:
        raise ValueError(f"Unsupported type of image: {type(image)}")
    image = dinov2_transform(image).cuda()
    features = dinov2(image, is_training=True)['x_prenorm']
    return F.layer_norm(features, features.shape[-1:])

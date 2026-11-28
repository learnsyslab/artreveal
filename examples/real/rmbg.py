"""Background removal with BRIA RMBG-2.0 (loaded through transformers), used for the object silhouette of a photo."""
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

RMBG_REPO = 'briaai/RMBG-2.0'
RMBG_SIZE = (1024, 1024)


def load_rmbg(device: str = 'cuda'):
    """The RMBG-2.0 segmentation network in eval mode (its modeling code ships with the model, hence trust_remote_code)."""
    from transformers import AutoModelForImageSegmentation
    return AutoModelForImageSegmentation.from_pretrained(RMBG_REPO, trust_remote_code=True).to(device).eval()


def cut_out(image: Image.Image, net) -> Image.Image:
    """RGBA copy of an RGB image whose alpha is the RMBG foreground probability (0-255).

    The image is resized to 1024 x 1024 and normalized with the ImageNet statistics; the predicted map is resized back to
    the image size.

    Args:
        image: RGB PIL image. Its alpha channel is set in place, as PIL's putalpha does.
        net: the network from load_rmbg.
    """
    transform_image = transforms.Compose([
        transforms.Resize(RMBG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    input_images = transform_image(image).unsqueeze(0).to('cuda')
    with torch.no_grad():
        preds = net(input_images)[-1].sigmoid().cpu()
    pred = preds[0].squeeze()
    mask = transforms.ToPILImage()(pred).resize(image.size)
    image.putalpha(mask)
    return image


def foreground_in_box(img: np.ndarray, box, net) -> np.ndarray:
    """Boolean foreground mask of a full photo, computed by RMBG on the crop `box` = (x0, y0, x1, y1); False outside it."""
    x0, y0, x1, y1 = box
    crop = cut_out(Image.fromarray(img).crop(box), net)
    alpha = np.zeros(img.shape[:2], np.uint8)
    alpha[y0:y1, x0:x1] = np.array(crop.getchannel(3))
    return alpha > 127

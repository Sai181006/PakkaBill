from pathlib import Path
import hashlib
from PIL import Image, ImageOps

def prepare(image, max_side=1600):
    if max_side < 1:
        raise ValueError('max_side must be positive')
    if isinstance(image, (str, Path)):
        with Image.open(Path(image)) as source:
            result = ImageOps.exif_transpose(source).convert('RGB')
    else:
        result = ImageOps.exif_transpose(image).convert('RGB')
    result.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return Image.frombytes('RGB', result.size, result.tobytes())

def image_sha(image):
    image = image.convert('RGB')
    return hashlib.sha256(f'{image.width}x{image.height}:RGB:'.encode() + image.tobytes()).hexdigest()

def crop_band(image, band):
    image = prepare(image, max_side=max(image.size))
    w, h = image.size
    if band == 'top':
        result = image.crop((0, 0, w, max(1, round(h * .45))))
    elif band == 'bottom':
        result = image.crop((0, int(h * .4), w, h))
    else:
        raise ValueError('band must be top or bottom')
    return result.resize((result.width * 2, result.height * 2), Image.Resampling.LANCZOS)

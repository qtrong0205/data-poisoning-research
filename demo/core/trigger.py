"""Visual trigger utility; intentionally separate from model inference."""
from PIL import Image, ImageDraw
from demo.config import TRIGGER_SIZE, TRIGGER_POSITION, TRIGGER_COLOR


def apply_white_square_trigger(
    image: Image.Image,
    size: int = TRIGGER_SIZE,
    position: str = TRIGGER_POSITION,
    color=TRIGGER_COLOR,
) -> Image.Image:
    """Apply a square patch to a copy of an image (does not mutate input)."""
    result = image.convert("RGB").copy()
    width, height = result.size
    side = max(1, min(int(size), width, height))
    positions = {
        "bottom_right": (width - side, height - side),
        "top_left": (0, 0),
        "center": ((width - side) // 2, (height - side) // 2),
    }
    if position not in positions:
        raise ValueError(f"Vị trí trigger không hợp lệ: {position}")
    x, y = positions[position]
    ImageDraw.Draw(result).rectangle((x, y, x + side - 1, y + side - 1), fill=color)
    return result

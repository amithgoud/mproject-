import io

import numpy as np
import pytest
from PIL import Image

from app.backend import inspection_image, inspection_review


def test_rgb_crop_and_exif():
    img = Image.new("RGB", (120, 80), "red")
    exif = img.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    img.save(buf, format="PNG", exif=exif)
    full = inspection_image(buf.getvalue())
    assert full.size == (80, 120)
    cropped = inspection_image(buf.getvalue(), (0, 0, 50, 50))
    assert cropped.size == (40, 60)
    assert cropped.getpixel((0, 0)) == (255, 0, 0)
    with pytest.raises(ValueError):
        inspection_image(buf.getvalue(), (5, 0, 5, 100))


def test_uncertain_shirt_and_disagreement():
    result = dict(image=np.zeros((256, 256, 3)), boxes=[],
                  class_probs=dict(normal=.293, skipped_stitch=.414, broken_stitch=.114,
                                   pinched_fabric=.14, stain_damage=.038))
    r = inspection_review(result)
    assert r["status"] == "Unresolved" and r["requires_review"]
    assert r["margin"] == pytest.approx(.121)
    result.update(boxes=[dict(cls="broken_stitch")], class_probs=dict(normal=.95, broken_stitch=.05))
    assert "disagree" in inspection_review(result)["reasons"][0]
    result["class_probs"] = dict(normal=.05, broken_stitch=.95)
    assert inspection_review(result)["requires_review"]


def test_yolo_pil_input_channel_order():
    from ultralytics.data.loaders import LoadPilAndNumpy
    red = Image.new("RGB", (40,40), "red")
    _, images, _ = next(iter(LoadPilAndNumpy([red])))
    assert images[0][0,0].tolist() == [0,0,255]

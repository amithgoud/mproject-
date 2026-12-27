import io

import numpy as np
import pytest
from PIL import Image

from pipelines.garments import decode, rank_pair
from pipelines.garment_heads import METHODS, scores, threshold


def test_pair_swap_and_ensemble():
    rng = np.random.default_rng(45)
    x = rng.normal(size=(3,2,1152))
    params = {k:rng.normal(scale=.02,size=385 if k=='texture' else 769) for k in METHODS[:-1]}
    a,b = scores(x,params), scores(x[:,::-1],params)
    for method in METHODS[1:]:
        np.testing.assert_allclose(a[method],b[method])
    assert not np.allclose(a['front'],b['front'])
    np.testing.assert_allclose(a['ensemble'],(a['texture']+a['paired'])/2)


def test_cut_selects_separated_groups():
    assert threshold([0,0,1,1],[.1,.3,.45,.7]) == pytest.approx(.45)


def test_decode_and_same_view_guard():
    buf = io.BytesIO()
    Image.new('RGB',(300,600),'blue').save(buf,format='PNG')
    raw = buf.getvalue()
    image = decode(raw)
    assert image.shape == (512,512,3)
    assert tuple(image[0,0]) == (128,128,128)
    with pytest.raises(ValueError,match='different'):
        rank_pair(None,raw,raw)

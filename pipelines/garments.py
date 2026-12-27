"""Two-view whole-garment study. Run via p0_terminal.py garments."""
import io
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageOps
if __package__:
    from .p0_common import BASE, ROOT, progress
else:
    from p0_common import BASE, ROOT, progress


def encoder():
    import timm
    from safetensors.torch import load_file
    model = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=False,
                              num_classes=0, dynamic_img_size=True)
    model.load_state_dict(load_file(str(ROOT/'artifacts/external_vision/dino/model.safetensors')))
    return model.eval().to('cuda' if torch.cuda.is_available() else 'cpu')


def decode(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > 50000000:
            raise ValueError("Please resize each photo to 50 megapixels or less.")
        im.draft('RGB', (512, 512))
        return np.asarray(ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),
                                       (512, 512), color=(128, 128, 128)))


@torch.inference_mode()
def features(model, images):
    device = next(model.parameters()).device
    x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float()/255
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        z = model.forward_features(x).float()
    patches = z[:, model.num_prefix_tokens:]
    return torch.cat([z[:,0], patches.mean(1), patches.amax(1)], 1).cpu().numpy()


def encode():
    import pyarrow.parquet as pq
    model = encoder()
    with ThreadPoolExecutor(6) as pool:
        for i in range(6):
            source = pq.ParquetFile(ROOT/f'artifacts/shf{i}.parquet')
            n = source.metadata.num_rows
            cols = ['garment_id', 'holes', 'stains', 'image_front', 'image_back']
            for j, batch in enumerate(source.iter_batches(12, columns=cols)):
                path = BASE/f'shard{i}_{j:03}.npz'
                if path.exists():
                    continue
                rows = batch.to_pylist()
                images = [r[k] for r in rows for k in cols[3:]]
                x = features(model, list(pool.map(decode, images))).reshape(len(rows), 2, -1)
                tmp = path.with_suffix('.tmp.npz')
                np.savez(tmp, x=x, **{k:np.asarray([str(r[k]) if r[k] is not None else 'missing'
                                                   for r in rows]) for k in cols[:3]})
                tmp.replace(path)
                progress('DINOv3-S/16', min((j+1)*12,n), n, f'Shard {i+1}/6 | paired views saved',
                         resolution=512, features=x.shape[-1], batch=j+1)


def rank_pair(model, front, back):
    if __package__:
        from .garment_heads import HOME, scores
    else:
        from garment_heads import HOME, scores
    images = [decode(front), decode(back)]
    if np.array_equal(*images):
        raise ValueError('Please provide different front and back views.')
    x = features(model, images)[None]
    ranks = {}
    for target in ['holes', 'stains']:
        with np.load(HOME/f'{target}.npz') as params:
            score = scores(x, params)[str(params['method'])][0]
            ranks[target] = float(100*np.mean(params['references'] < score))
    return ranks


if __name__ == '__main__':
    if sys.argv[1] == 'encode':
        encode()
    elif sys.argv[1] == 'fit':
        from garment_heads import fit
        fit()

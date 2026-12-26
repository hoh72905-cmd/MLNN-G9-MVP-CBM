"""Build the .npy files busiDataset reads from the raw BUSI release.

The official repo does not ship a BUSI loader or preprocessing script, so this
mirrors the ISIC2018 layout (dataList.npy / labelList.npy) and also keeps the
lesion masks for the localization metric planned in the proposal.

Usage:
    python dataset_utils/build_busi_npy.py \
        --src dataset/busi_raw/Dataset_BUSI_with_GT --dst dataset/busi/ --size 256

Labels: 0 = normal, 1 = benign, 2 = malignant (matches cls_weight_dict['busi']).
Images are resized to size x size (bicubic), grey -> 3-channel RGB.
Several images have more than one mask (*_mask_1.png ...): they are merged (OR).
"""
import argparse
import os
import re

import numpy as np
from PIL import Image

CLASSES = ['normal', 'benign', 'malignant']


def natural_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default='dataset/busi_raw/Dataset_BUSI_with_GT')
    parser.add_argument('--dst', default='dataset/busi/')
    parser.add_argument('--size', type=int, default=256)
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    data, labels, masks, names = [], [], [], []

    for label, cls in enumerate(CLASSES):
        folder = os.path.join(args.src, cls)
        files = sorted(os.listdir(folder), key=natural_key)
        images = [f for f in files if f.endswith('.png') and '_mask' not in f]
        for fname in images:
            stem = fname[:-4]
            img = Image.open(os.path.join(folder, fname)).convert('RGB')
            w, h = img.size
            img = img.resize((args.size, args.size), Image.BICUBIC)

            mask = np.zeros((h, w), dtype=bool)
            mask_files = [f for f in files if f.startswith(stem + '_mask')]
            assert mask_files, 'no mask for %s' % fname
            for mf in mask_files:
                m = np.array(Image.open(os.path.join(folder, mf)).convert('L'))
                assert m.shape == (h, w), '%s mask size mismatch' % mf
                mask |= m > 127
            mask = Image.fromarray(mask.astype(np.uint8) * 255)
            mask = np.array(mask.resize((args.size, args.size), Image.NEAREST)) > 127

            data.append(np.array(img, dtype=np.uint8))
            labels.append(label)
            masks.append(mask.astype(np.uint8))
            names.append('%s/%s' % (cls, stem))

    data = np.stack(data)
    labels = np.array(labels, dtype=np.uint8)
    masks = np.stack(masks)

    np.save(os.path.join(args.dst, 'dataList.npy'), data)
    np.save(os.path.join(args.dst, 'labelList.npy'), labels)
    np.save(os.path.join(args.dst, 'maskList.npy'), masks)
    with open(os.path.join(args.dst, 'nameList.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')

    print('images', data.shape, 'masks', masks.shape)
    print('per class', {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)})


if __name__ == '__main__':
    main()

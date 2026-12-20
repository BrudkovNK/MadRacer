import os

import cv2
import numpy as np
import torch
import torch.utils.data as data

from config import config


def randomHueSaturationValue(image, hue_shift_limit=(-180, 180),
                             sat_shift_limit=(-255, 255),
                             val_shift_limit=(-255, 255), u=0.5):
    if np.random.random() < u:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(image)
        hue_shift = np.random.randint(hue_shift_limit[0], hue_shift_limit[1] + 1)
        h = ((h.astype(np.int16) + hue_shift) % 180).astype(np.uint8)
        s = cv2.add(s, np.random.uniform(sat_shift_limit[0], sat_shift_limit[1]))
        v = cv2.add(v, np.random.uniform(val_shift_limit[0], val_shift_limit[1]))
        image = cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR)

    return image


def randomShiftScaleRotate(image, mask,
                           shift_limit=(0.0, 0.0),
                           scale_limit=(0.0, 0.0),
                           rotate_limit=(0.0, 0.0),
                           aspect_limit=(0.0, 0.0),
                           borderMode=cv2.BORDER_CONSTANT, u=0.5):
    if np.random.random() < u:
        height, width = image.shape[:2]
        angle = np.random.uniform(*rotate_limit)
        scale = np.random.uniform(1 + scale_limit[0], 1 + scale_limit[1])
        aspect = np.random.uniform(1 + aspect_limit[0], 1 + aspect_limit[1])
        sx = scale * aspect ** 0.5
        sy = scale / aspect ** 0.5
        dx = round(np.random.uniform(*shift_limit) * width)
        dy = round(np.random.uniform(*shift_limit) * height)

        cc = np.cos(angle / 180 * np.pi) * sx
        ss = np.sin(angle / 180 * np.pi) * sy
        rotate_matrix = np.array([[cc, -ss], [ss, cc]])

        box0 = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
        box1 = box0 - np.array([width / 2, height / 2])
        box1 = np.dot(box1, rotate_matrix.T) + np.array([width / 2 + dx, height / 2 + dy])
        matrix = cv2.getPerspectiveTransform(box0, box1.astype(np.float32))

        image = cv2.warpPerspective(
            image, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=borderMode, borderValue=(0, 0, 0)
        )
        mask = cv2.warpPerspective(
            mask, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=borderMode, borderValue=(0, 0, 0)
        )

    return image, mask


def randomHorizontalFlip(image, mask, u=0.5):
    if np.random.random() < u:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
    return image, mask


def randomVerticleFlip(image, mask, u=0.5):
    if np.random.random() < u:
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)
    return image, mask


def randomRotate90(image, mask, u=0.5):
    if np.random.random() < u:
        image = np.rot90(image)
        mask = np.rot90(mask)
    return image, mask


def default_loader(image_id, root):
    image = cv2.imread(os.path.join(root, f'{image_id}_sat.jpg'))
    mask = cv2.imread(os.path.join(root, f'{image_id}_mask.png'), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        raise FileNotFoundError(f'Не удалось загрузить изображение или маску: {image_id}')

    if config.augmentations.augmen:
        image = randomHueSaturationValue(
            image, hue_shift_limit=(-30, 30),
            sat_shift_limit=(-5, 5), val_shift_limit=(-15, 15)
        )
        image, mask = randomShiftScaleRotate(
            image, mask, shift_limit=(-0.1, 0.1),
            scale_limit=(-0.1, 0.1), aspect_limit=(-0.1, 0.1)
        )
        image, mask = randomHorizontalFlip(image, mask)
        image, mask = randomVerticleFlip(image, mask)
        image, mask = randomRotate90(image, mask)

    image = image.astype(np.float32).transpose(2, 0, 1) / 255.0 * 3.2 - 1.6
    mask = np.expand_dims(mask, axis=0).astype(np.float32) / 255.0
    mask[mask >= 0.5] = 1
    mask[mask < 0.5] = 0

    return image, mask


class ImageFolder(data.Dataset):
    def __init__(self, trainlist, root):
        self.ids = trainlist
        self.root = root

    def __getitem__(self, index):
        if isinstance(index, slice):
            return ImageFolder(self.ids[index], self.root)

        image, mask = default_loader(self.ids[index], self.root)
        return torch.from_numpy(image), torch.from_numpy(mask)

    def __len__(self):
        return len(self.ids)

import cv2
import numpy as np
import torch


class Preprocessor:
    def __init__(self, size=512):
        self.size = size

    def __call__(self, image):
        height, width = image.shape[:2]
        if height > self.size or width > self.size:
            raise ValueError('Размер патча больше размера входа модели')

        pad_bottom = self.size - height
        pad_right = self.size - width
        if pad_bottom or pad_right:
            image = cv2.copyMakeBorder(
                image, 0, pad_bottom, 0, pad_right,
                cv2.BORDER_CONSTANT, value=(127, 127, 127)
            )

        image = image.astype(np.float32) / 255.0 * 3.2 - 1.6
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        return torch.from_numpy(image).unsqueeze(0), (height, width)

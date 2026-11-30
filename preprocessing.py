import cv2
import numpy as np
from collections import namedtuple

Placement = namedtuple('Placement', ['top', 'left', 'height', 'width', 'border'])


class Preprocessor:
    def __init__(self, base=512, canvas=1024, scales=(512, 768, 1024), border=5,
                 border_color=(42, 108, 140), fill_color=(34, 139, 34)):
        self.base = base
        self.canvas = canvas
        self.scales = scales
        self.border = border
        self.border_color = border_color
        self.fill_color = fill_color

    def __call__(self, image):
        tensors, placements = [], []
        for scale in self.scales:
            tensor, placement = self.prepare(image, scale)
            tensors.append(tensor)
            placements.append(placement)
        return np.stack(tensors), placements

    def prepare(self, image, scale):
        factor = scale / self.base
        height, width = image.shape[:2]
        size = (round(width * factor), round(height * factor))
        if max(size) > self.canvas:
            raise ValueError('scaled image does not fit the canvas')

        image = cv2.resize(image, size, interpolation=cv2.INTER_LANCZOS4)
        border = self.border if max(size) + 2 * self.border <= self.canvas else 0
        if border:
            image = cv2.copyMakeBorder(image, border, border, border, border,
                                       cv2.BORDER_CONSTANT, value=self.border_color)

        height, width = image.shape[:2]
        top = (self.canvas - height) // 2
        left = (self.canvas - width) // 2
        canvas = np.empty((self.canvas, self.canvas, 3), dtype=np.uint8)
        canvas[:] = self.fill_color
        canvas[top:top + height, left:left + width] = image

        canvas = canvas.astype(np.float32) / 255.0
        canvas = (canvas - canvas.mean()) / (canvas.std() + 1e-6)
        return canvas.transpose(2, 0, 1), Placement(top, left, height, width, border)

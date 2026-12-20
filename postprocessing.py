import cv2
import numpy as np
import sknw
from skimage.morphology import skeletonize


def refine(mask, close_size=0, open_size=0):
    mask = mask.astype(np.uint8)

    if close_size:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_size, close_size)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if open_size:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_size, open_size)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def extract_skeleton(mask):
    return skeletonize(mask > 0).astype(np.uint8) * 255


def build_graph(skeleton):
    return sknw.build_sknw(skeleton > 0)


def postprocess(probability, threshold=0.5, close_size=0, open_size=0):
    mask = (probability > threshold).astype(np.uint8) * 255
    mask = refine(mask, close_size, open_size)
    skeleton = extract_skeleton(mask)
    graph = build_graph(skeleton)
    return mask, skeleton, graph


def restore(prob, placement, shape):
    border = placement.border
    top = placement.top + border
    left = placement.left + border
    height = placement.height - 2 * border
    width = placement.width - 2 * border
    prob = prob[top:top + height, left:left + width]
    return cv2.resize(
        prob, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
    )


def merge(probs, threshold=0.5):
    return (np.mean(probs, axis=0) > threshold).astype(np.uint8) * 255


def combine(preds, placements, shape, threshold=0.5):
    probs = np.stack([
        restore(pred[0], placement, shape)
        for pred, placement in zip(preds, placements)
    ])
    return merge(probs, threshold)

import argparse
import os
import pickle

import numpy as np
import onnxruntime as ort
import rasterio
from rasterio.windows import Window

from onnx_preprocessing import Preprocessor
from postprocessing import combine, refine, extract_skeleton, build_graph


def load_session(weights):
    available = ort.get_available_providers()
    providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in available]
    session = ort.InferenceSession(weights, providers=providers)
    return session, session.get_inputs()[0].name


def windows(width, height, size):
    for top in range(0, height, size):
        for left in range(0, width, size):
            yield Window(left, top, min(size, width - left), min(size, height - top))


def read_patch(src, window):
    patch = src.read([1, 2, 3], window=window).transpose(1, 2, 0)
    if patch.dtype != np.uint8:
        patch = (patch.astype(np.float32) / np.iinfo(patch.dtype).max * 255).astype(np.uint8)
    return patch


def write_tif(path, array, profile):
    profile = dict(profile, count=1, dtype='uint8', nodata=None)
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(array, 1)


def predict(src, session, name, preprocess, patch_size, threshold):
    mask = np.zeros((src.height, src.width), dtype=np.uint8)
    for window in windows(src.width, src.height, patch_size):
        patch = read_patch(src, window)
        batch, placements = preprocess(patch)
        preds = session.run(None, {name: batch})[0]
        top, left = window.row_off, window.col_off
        mask[top:top + window.height, left:left + window.width] = combine(
            preds, placements, patch.shape[:2], threshold)
    return mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tif')
    parser.add_argument('--weights', default='weights/dinknet34.onnx')
    parser.add_argument('--output', default='output')
    parser.add_argument('--patch', type=int, default=512)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--close', type=int, default=5)
    parser.add_argument('--open', type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    session, name = load_session(args.weights)
    preprocess = Preprocessor(base=args.patch)

    with rasterio.open(args.tif) as src:
        mask = predict(src, session, name, preprocess, args.patch, args.threshold)
        mask = refine(mask, args.close, args.open)
        skeleton = extract_skeleton(mask)
        graph = build_graph(skeleton)

        write_tif(os.path.join(args.output, 'mask.tif'), mask, src.profile)
        write_tif(os.path.join(args.output, 'skeleton.tif'), skeleton, src.profile)

    with open(os.path.join(args.output, 'graph.pkl'), 'wb') as f:
        pickle.dump(graph, f)
    print('nodes: {}, edges: {}'.format(graph.number_of_nodes(), graph.number_of_edges()))


if __name__ == '__main__':
    main()

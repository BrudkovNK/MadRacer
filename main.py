import os
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
import torch
import matplotlib.pyplot as plt
from rasterio.windows import Window
from PIL import Image
from catboost import CatBoostClassifier
from skimage.draw import line
from scipy import ndimage
from config import config
from networks.dinknet import DinkNet34
from preprocessing import Preprocessor
from postprocessing import postprocess, extract_skeleton, build_graph
from feature import component_features
from post_boosting import extract_graph_features

def windows(width, height, size):
    for top in range(0, height, size):
        for left in range(0, width, size):
            yield Window(left, top, min(size, width - left), min(size, height - top))

def read_patch(src, window):
    patch = src.read([3, 2, 1], window=window).transpose(1, 2, 0)

    if np.issubdtype(patch.dtype, np.integer) and patch.dtype != np.uint8:
        patch = (patch.astype(np.float32) / np.iinfo(patch.dtype).max * 255).clip(0, 255).astype(np.uint8)
    elif patch.dtype != np.uint8:
        if np.nanmax(patch) <= 1:
            patch = (patch * 255).clip(0, 255).astype(np.uint8)
        else:
            patch = patch.clip(0, 255).astype(np.uint8)

    return patch

def load_model(weights, device):
    model = DinkNet34().to(device)
    state_dict = torch.load(weights, map_location=device)
    state_dict = {key.replace('module.', '', 1): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model

def load_catboost(path):
    model = CatBoostClassifier()
    model.load_model(path)
    return model

def predict(src, model, preprocess, patch_size, device, threshold):
    result = np.zeros((src.height, src.width), dtype=np.uint8)
    with torch.no_grad():
        for window in windows(src.width, src.height, patch_size):
            patch = read_patch(src, window)
            tensor, shape = preprocess(patch)
            probability = model(tensor.to(device))[0, 0]
            probability = probability[:shape[0], :shape[1]].cpu().numpy()
            mask, _, _ = postprocess(probability, threshold=threshold)
            top = int(window.row_off)
            left = int(window.col_off)
            result[top:top + int(window.height), left:left + int(window.width)] = mask
    return result

def remove_noise(mask, graph, model):
    components = list(nx.connected_components(graph))
    if not components:
        return mask, graph
    rows = []
    for i, nodes in enumerate(components):
        features = component_features(graph, nodes)
        rows.append({
            'component_id': i,
            'total_length': features['total_length'],
            'diameter': features['diameter'],
            'dist_to_main': 0.0,
            'num_nodes': features['num_nodes'],
            'max_edge_length': features['max_edge_length']
        })
    columns = ['component_id', 'total_length', 'diameter', 'dist_to_main', 'num_nodes', 'max_edge_length']
    df = pd.DataFrame(rows, columns=columns)
    probabilities = model.predict_proba(df)[:, 1]
    result = graph.copy()
    for i, probability in enumerate(probabilities):
        if probability >= config.boosting.threshold:
            result.remove_nodes_from(components[i])

    # Reconstruct the surviving segmentation from the original segmentation, not from graph centerlines.
    clean_mask = np.zeros_like(mask)
    for _, _, data in result.edges(data=True):
        points = data['pts'].astype(int)
        ys = np.clip(points[:, 0], 0, mask.shape[0] - 1)
        xs = np.clip(points[:, 1], 0, mask.shape[1] - 1)
        clean_mask[ys, xs] = 255

    # Keep the original segmentation pixels belonging to surviving connected road components.
    labels, _ = ndimage.label(mask > 0)
    retained_labels = np.unique(labels[clean_mask > 0])
    retained_labels = retained_labels[retained_labels != 0]
    if len(retained_labels):
        clean_mask = np.where(np.isin(labels, retained_labels), 255, 0).astype(np.uint8)
    return clean_mask, result

def connect(graph, mask, model):
    columns = [
        'u', 'v', 'dist', 'width_ratio', 'width_diff', 'cos_angle',
        'has_path', 'path_len', 'num_leaves', 'adamic_adar', 'similar_dist_ratio'
    ]
    feature_columns = [column for column in columns if column not in ['u', 'v']]
    features = extract_graph_features(graph, mask)
    if not features:
        return graph
    df = pd.DataFrame(features, columns=columns)
    probabilities = model.predict_proba(df[feature_columns])[:, 1]
    result = graph.copy()
    for row, probability in zip(features, probabilities):
        if probability < config.boosting.threshold2:
            continue
        u, v = int(row[0]), int(row[1])
        if result.has_edge(u, v):
            continue
        if u not in result or v not in result:
            continue
        y1, x1 = result.nodes[u]['o'].astype(int)
        y2, x2 = result.nodes[v]['o'].astype(int)
        rr, cc = line(y1, x1, y2, x2)
        points = np.column_stack((rr, cc))
        distance = np.linalg.norm(result.nodes[u]['o'] - result.nodes[v]['o'])
        result.add_edge(u, v, pts=points, weight=float(distance))
    return result

def graph_to_mask(graph, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    for _, _, data in graph.edges(data=True):
        points = data['pts'].astype(int)
        ys = np.clip(points[:, 0], 0, shape[0] - 1)
        xs = np.clip(points[:, 1], 0, shape[1] - 1)
        mask[ys, xs] = 255
    return mask

def save_png(path, array):
    Image.fromarray(array.astype(np.uint8), mode='L').save(path)

def save_graph_png(graph, output_path, image_shape):
    """Visualize road network using NetworkX and Matplotlib. Save graph as PNG."""
    height, width = image_shape
    fig, ax = plt.subplots(figsize=(16, 16), dpi=200)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect('equal')
    ax.axis('off')

    for u, v, data in graph.edges(data=True):
        points = data['pts']
        ys = points[:, 0]
        xs = points[:, 1]
        ax.plot(xs, ys, color='red', linewidth=0.6, alpha=0.9)

    if graph.number_of_nodes() > 0:
        positions = {
            node: (graph.nodes[node]['o'][1], graph.nodes[node]['o'][0])
            for node in graph.nodes
        }
        nx.draw_networkx_nodes(graph, positions, node_size=3, node_color='blue', ax=ax)

    plt.savefig(output_path, dpi=200, bbox_inches='tight', pad_inches=0, facecolor='white')
    plt.close(fig)

def process(tif_path, model, preprocess, noise_model, gap_model, patch_size, device, output_dir):
    name = os.path.splitext(os.path.basename(tif_path))[0]
    save_dir = os.path.join(output_dir, name)
    os.makedirs(save_dir, exist_ok=True)
    print(f'\nProcessing: {name}')

    with rasterio.open(tif_path) as src:
        # 1. Neural network segmentation
        original_mask = predict(src, model, preprocess, patch_size, device, config.training.threshold)

        # 2. Build skeleton and graph
        skeleton = extract_skeleton(original_mask)
        graph = build_graph(skeleton)

        # 3. Remove noise while preserving road width
        segmentation_mask, graph = remove_noise(original_mask, graph, noise_model)

        # 4. Connect graph gaps
        graph = connect(graph, segmentation_mask, gap_model)

        # 5. Final road segmentation.
        # IMPORTANT: Do not use graph_to_mask here.
        # It produces centerlines, not road segmentation.
        final_mask = segmentation_mask.copy()

        # 6. Skeleton is saved separately
        final_skeleton = extract_skeleton(final_mask)

    # 7. Save full-width road segmentation
    save_png(os.path.join(save_dir, 'mask.png'), final_mask)
    save_png(os.path.join(save_dir, 'skeleton.png'), final_skeleton)
    save_graph_png(graph, os.path.join(save_dir, 'graph.png'), final_mask.shape)

    print(f'Finished: {name}')
    print(f'Nodes: {graph.number_of_nodes()}')
    print(f'Edges: {graph.number_of_edges()}')
    print(f'Saved to: {save_dir}')

def main():
    device = torch.device(
        config.training.device if config.training.device != 'cuda' or torch.cuda.is_available() else 'cpu'
    )
    print(f'Using device: {device}')

    model = load_model(config.paths.path_to_weights, device)
    noise_model = load_catboost(config.paths.path_to_noise_model)
    gap_model = load_catboost(config.paths.path_to_gap_model)
    patch_size = config.model.size
    preprocess = Preprocessor(patch_size)

    validation_dir = config.paths.path_to_validation
    output_dir = config.paths.path_to_output
    os.makedirs(output_dir, exist_ok=True)

    tif_files = sorted([
        os.path.join(validation_dir, file)
        for file in os.listdir(validation_dir)
        if file.lower().endswith(('.tif', '.tiff'))
    ])

    if not tif_files:
        raise FileNotFoundError(f'No TIFF files found in {validation_dir}')

    print(f'Found {len(tif_files)} TIFF files')

    for tif_path in tif_files:
        process(tif_path, model, preprocess, noise_model, gap_model, patch_size, device, output_dir)

    print('\nAll files processed successfully!')

if __name__ == '__main__':
    main()

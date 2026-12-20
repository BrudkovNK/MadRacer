import cv2
import numpy as np
from pathlib import Path
import polars as pl
from config import config
import sknw
import networkx as nx
from skimage.morphology import skeletonize
from skimage.draw import line as draw_line

masks_dir = Path(config.paths.path_to_mask)
data_dir = Path(config.paths.path_to_holes)

mask_files = sorted(masks_dir.glob("*.png"))

def get_dir_vector(u, dots):
    dots = dots.astype(float)
    if len(dots) < 2:
        return np.array([0.0, 0.0])
    vec = u - dots.mean(axis=0)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else np.array([0.0, 0.0])

def get_leaf_segment(G, node_id, num_dot=5, num_start=0):
    edge = next(iter(G.edges(node_id, data=True)))[2]['pts']
    pos = G.nodes[node_id]['o'].astype(float)
    if np.linalg.norm(pos - edge[0]) <= np.linalg.norm(pos - edge[-1]):
        return edge[num_start:num_dot]
    else:
        return edge[::-1][num_start:num_dot]

def check_road_target(gt_mask, G, u, v, trim=2, road_ratio_thresh=0.8):
    y1, x1 = np.round(G.nodes[u]['o']).astype(int)
    y2, x2 = np.round(G.nodes[v]['o']).astype(int)
    H, W = gt_mask.shape
    y1, x1 = np.clip(y1, 0, H - 1), np.clip(x1, 0, W - 1)
    y2, x2 = np.clip(y2, 0, H - 1), np.clip(x2, 0, W - 1)

    rr, cc = draw_line(y1, x1, y2, x2)
    if len(rr) > trim * 2:
        rr = rr[trim:-trim]
        cc = cc[trim:-trim]

    road_fraction = np.mean(gt_mask[rr, cc] > 0)
    return int(road_fraction >= road_ratio_thresh)

def get_similar_dist_ratio(dist, existing_edge_dists, rel_tol=0.25):
    if len(existing_edge_dists) == 0:
        return 0.0
    low = dist * (1.0 - rel_tol)
    high = dist * (1.0 + rel_tol)
    count = np.sum((existing_edge_dists >= low) & (existing_edge_dists <= high))
    return float(count / len(existing_edge_dists))

def width(binary_mask, leaf, res):
    H, W = binary_mask.shape
    max_radius = 50
    radius = {}
    for node_id, (y, x) in leaf:
        y, x = int(y), int(x)
        w = 1
        for kernel in range(1, max_radius):
            y1, y2 = max(y - kernel, 0), min(y + kernel + 1, H)
            x1, x2 = max(x - kernel, 0), min(x + kernel + 1, W)
            patch = binary_mask[y1:y2, x1:x2]
            if 0 in patch:
                w = kernel * 2 - 1
                break
        else:
            w = max_radius * 2 - 1
        radius[node_id] = w
    for el in res:
        el.append(float(radius[el[0]] / radius[el[1]]))
        el.append(float(abs(radius[el[0]] - radius[el[1]])))

def components(G, res):
    for el in res:
        u, v = el[0], el[1]
        has_path = nx.has_path(G, u, v)
        if has_path:
            path_len = float(nx.shortest_path_length(G, source=u, target=v, weight='weight'))
        else:
            path_len = float('nan')
        el.append(int(has_path))
        el.append(path_len)

def adamic_adar_k_hop(G, u, v, k=3):
    nu = set(nx.single_source_shortest_path_length(G, u, cutoff=k).keys()) - {u}
    nv = set(nx.single_source_shortest_path_length(G, v, cutoff=k).keys()) - {v}
    common = nu.intersection(nv)
    if not common:
        return 0.0
    score = 0.0
    for w in common:
        deg = G.degree(w)
        if deg > 1:
            score += 1.0 / np.log(deg)
    return float(score)

def find_close_leaves_np(pos, k=80):
    if len(pos) < 2:
        return []
    ids = np.array([item[0] for item in pos])
    coords = np.array([item[1] for item in pos])
    i, j = np.triu_indices(len(coords), k=1)
    dists = np.linalg.norm(coords[i].astype(float) - coords[j].astype(float), axis=1)
    mask = dists < k
    return [[int(u), int(v), float(d)] for u, v, d in zip(ids[i[mask]], ids[j[mask]], dists[mask])]

columns = [
    "img_name", "u", "v", "dist", "width_ratio", "width_diff",
    "cos_angle", "has_path", "path_len", "num_leaves",
    "adamic_adar", "similar_dist_ratio", "target"
]

def extract_graph_features(
    G,
    prob_mask,
    img_name=None,
    gt_mask=None,
    max_dist=80,
    num_dot=30,
    num_start=15
):
    """
    Принимает граф sknw (G) и бинарную/вероятностную маску (prob_mask).
    Возвращает список строк со всеми признаками для пар висячих вершин.
    """
    leaf_prob = [(n, G.nodes[n]['o']) for n, deg in G.degree() if deg == 1]
    pairs = find_close_leaves_np(leaf_prob, k=max_dist)
    if not pairs:
        return []

    unique_nodes = {node_id for u, v, _ in pairs for node_id in (u, v)}
    lines = {}
    for u in unique_nodes:
        le = get_leaf_segment(G, u, num_dot, num_start)
        lines[u] = get_dir_vector(G.nodes[u]['o'], le)

    width(prob_mask, leaf_prob, pairs)

    for el in pairs:
        el.append(float(abs(np.dot(lines[el[0]], lines[el[1]]))))

    components(G, pairs)

    existing_edge_dists = np.array([
        np.hypot(G.nodes[a]['o'][0] - G.nodes[b]['o'][0],
                 G.nodes[a]['o'][1] - G.nodes[b]['o'][1])
        for a, b in G.edges() if a != b
    ], dtype=float)

    rows = []
    for el in pairs:
        u, v = el[0], el[1]
        el.append(len(leaf_prob))
        el.append(adamic_adar_k_hop(G, u, v))
        el.append(get_similar_dist_ratio(el[2], existing_edge_dists))

        if gt_mask is not None:
            el.append(check_road_target(gt_mask, G, u, v))

        row = [img_name, *el] if img_name is not None else el
        rows.append(row)

    return rows
if __name__ == "__main__":
    num_dot = 30
    num_start = 15
    BATCH = 100
    parquet_path = "features.parquet"
    all_batches = []

    for start in range(0, len(mask_files), BATCH):
      batch_files = mask_files[start : start + BATCH]
      batch_rows = []

      for mask_path in batch_files:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        prob_path = data_dir / mask_path.name
        prob = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or prob is None:
          continue

        prob_skelet = skeletonize(prob > 0.5)
        G_prob = sknw.build_sknw(prob_skelet)
        rows = extract_graph_features(
            G_prob, prob, img_name=mask_path.name, gt_mask=mask
        )
        batch_rows.extend(rows)

      if batch_rows:
        all_batches.append(pl.DataFrame(batch_rows, schema=columns, orient="row"))
      print(f"Обработано {min(start + BATCH, len(mask_files))} / {len(mask_files)}")


    if all_batches:
        df = pl.concat(all_batches)
        df.write_parquet(parquet_path)
        print(f"{len(df)} строк в {parquet_path}")

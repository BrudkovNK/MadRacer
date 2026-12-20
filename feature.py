import cv2
import numpy as np
from pathlib import Path
import polars as pl
from config import config
import networkx as nx
import sknw
from skimage.morphology import skeletonize

clean_dir = Path(config.paths.path_to_mask)
shum_dir = Path(config.paths.path_to_shum)

mask_files = sorted(shum_dir.glob("*.png"))


def component_features(G, component_nodes):
    subgraph = G.subgraph(component_nodes).copy()
    num_nodes = subgraph.number_of_nodes()

    total_length = 0.0
    max_edge_length = 0.0

    for u, v, data in subgraph.edges(data=True):
        pts = data['pts']
        diffs = np.diff(pts, axis=0)
        length = np.sum(np.sqrt((diffs ** 2).sum(axis=1)))
        total_length += length
        if length > max_edge_length:
            max_edge_length = length

    if num_nodes <= 1:
        diameter = 0.0
    else:
        for u, v, data in subgraph.edges(data=True):
            pts = data['pts']
            diffs = np.diff(pts, axis=0)
            length = np.sum(np.sqrt((diffs ** 2).sum(axis=1)))
            subgraph[u][v]['weight'] = length
        diameter = nx.diameter(subgraph, weight='weight')

    return {
        "total_length": float(total_length),
        "diameter": float(diameter),
        "num_nodes": int(num_nodes),
        "max_edge_length": float(max_edge_length),
    }


def extract_component_features(G, clean_mask, img_name=None):
    components = list(nx.connected_components(G))
    if not components:
        return []

    comp_info = []
    for nodes in components:
        feats = component_features(G, nodes)
        feats["nodes"] = nodes
        comp_info.append(feats)

    comp_info = sorted(comp_info, key=lambda x: x["total_length"], reverse=True)

    rows = []
    for i, info in enumerate(comp_info):
        nodes = info["nodes"]

        coords = np.array([G.nodes[n]['o'] for n in nodes]).astype(int)
        ys = np.clip(coords[:, 0], 0, clean_mask.shape[0] - 1)
        xs = np.clip(coords[:, 1], 0, clean_mask.shape[1] - 1)

        overlap = np.mean(clean_mask[ys, xs] > 0)
        target = 0 if overlap > 0.5 else 1

        if i == 0:
            dist_to_main = 0.0
        else:
            main_nodes = comp_info[0]["nodes"]
            main_coords = np.array([G.nodes[n]['o'] for n in main_nodes])
            this_coords = np.array([G.nodes[n]['o'] for n in nodes])
            dists = np.linalg.norm(this_coords[:, None, :] - main_coords[None, :, :], axis=2)
            dist_to_main = float(np.min(dists))

        row = {
            "img_name": img_name,
            "component_id": i,
            "total_length": info["total_length"],
            "diameter": info["diameter"],
            "dist_to_main": dist_to_main,
            "num_nodes": info["num_nodes"],
            "max_edge_length": info["max_edge_length"],
            "target": target,
        }
        rows.append(row)

    return rows


columns = [
    "img_name",
    "component_id",
    "total_length",
    "diameter",
    "dist_to_main",
    "num_nodes",
    "max_edge_length",
    "target",
]


if __name__ == "__main__":
    BATCH = 100
    parquet_path = "component_features.parquet"
    all_batches = []

    for start in range(0, len(mask_files), BATCH):
        batch_files = mask_files[start : start + BATCH]
        batch_rows = []

        for mask_path in batch_files:
            shum = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            clean_path = clean_dir / mask_path.name
            clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)

            if shum is None or clean is None:
                continue

            skelet = skeletonize(shum > 0)
            G = sknw.build_sknw(skelet)

            rows = extract_component_features(
                G,
                clean_mask=clean,
                img_name=mask_path.name
            )
            batch_rows.extend(rows)

        if batch_rows:
            all_batches.append(
                pl.DataFrame(batch_rows, schema=columns, orient="row")
            )

        print(f"Обработано {min(start + BATCH, len(mask_files))} / {len(mask_files)}")

    if all_batches:
        df = pl.concat(all_batches)
        df.write_parquet(parquet_path)
        print(f"Сохранено {len(df)} компонент в {parquet_path}")

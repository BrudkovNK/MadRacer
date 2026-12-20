import sknw
import torch
import cv2
import polars as pl
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, f1_score, classification_report,fbeta_score
from catboost import CatBoostClassifier
from config import config
import numpy as np
from framework import MyFrame
from config import config
from networks.dinknet import LinkNet34, DinkNet34, DinkNet50, DinkNet101, DinkNet34_less_pool
from loss import dice_bce_loss
from pathlib import Path
from skimage.draw import line as draw_line
from skimage.morphology import skeletonize
from post_boosting import extract_graph_features
import matplotlib.pyplot as plt

img_dir = Path(config.paths.path_to_tester)
data_dir = Path(config.paths.path_to_holes)
img_files = sorted(img_dir.glob("*.jpg"))
model = CatBoostClassifier()
model.load_model('gap_closer_catboost.cbm')

device = config.training.device
net = DinkNet34().to(device)
state_dict = torch.load(config.paths.path_to_weights, map_location=device)
state_dict = {k.replace('module.', '', 1): v for k, v in state_dict.items()}
net.load_state_dict(state_dict)
net.eval()

def draw(graph):
    plt.figure(figsize=(10, 10))
    plt.imshow(pred_mask, cmap='gray')
    for u, v in graph.edges():
      ps = graph[u][v]['pts']
      plt.plot(ps[:, 1], ps[:, 0], color='lime', linewidth=1.5)
    nodes = graph.nodes()
    ps = np.array([nodes[i]['o'] for i in nodes])
    if len(ps) > 0:
      plt.scatter(ps[:, 1], ps[:, 0], color='red', s=15, zorder=3)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('graph_vis.png', dpi=150)
    plt.show()

def link(graph, edges, predict):
    for u,v in edges:
        y1, x1 = graph.nodes[u]['o'].astype(int)
        y2, x2 = graph.nodes[v]['o'].astype(int)
        rr, cc = draw_line(y1, x1, y2, x2)
        pts = np.column_stack([rr, cc])
        weight = np.linalg.norm(graph.nodes[u]['o'].astype(float) - graph.nodes[v]['o'].astype(float))
        graph.add_edge(u, v, pts=pts, weight=weight)
    return graph

BATCH=8
columns = [
    "u",
    "v",
    "dist",
    "width_ratio",
    "width_diff",
    "cos_angle",
    "has_path",
    "path_len",
    "num_leaves",
    "adamic_adar",
    "similar_dist_ratio",
]
feature_cols = [c for c in columns if c not in ["u", "v"]]

with torch.no_grad():
  for start in range(0, len(img_files), BATCH):
    batch_files = img_files[start : start + BATCH]
    for img_path in batch_files:
      img = (
          torch.from_numpy(cv2.imread(str(img_path)))
          .permute(2, 0, 1)
          .unsqueeze(0)
          .float()
          .to(device)
      )
      img = img / 255.0 * 3.2 - 1.6
      pred = net(img)
      pred_mask = (pred > 0.5).squeeze().detach().cpu().numpy()
      skelet = skeletonize(pred_mask)
      graph = sknw.build_sknw(skelet)

      feature = extract_graph_features(graph, pred_mask)
      if not feature:
        continue

      df_feat = pl.DataFrame(feature, schema=columns, orient="row")
      X = df_feat.select(feature_cols).to_pandas()
      val_probs = model.predict_proba(X)[:, 1]
      print(img_path.name, val_probs)
      uv_pairs = [row[:2] for row in feature]
      draw(graph)
      res = link(graph, uv_pairs,val_probs)
      draw(res)

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from sklearn.metrics import fbeta_score
from sklearn.model_selection import GroupKFold


model = CatBoostClassifier()
model.load_model('gap_closer_catboost.cbm')
df = pl.read_parquet('features.parquet')

drop_cols = ['img_name', 'u', 'v', 'target']
feature_cols = [column for column in df.columns if column not in drop_cols]

X = df.select(feature_cols).to_pandas()
y = df['target'].to_numpy()
groups = df['img_name'].to_numpy()

oof_probs = np.zeros(len(X))
gkf = GroupKFold(n_splits=5)

for train_idx, val_idx in gkf.split(X, y, groups):
    model.fit(
        X.iloc[train_idx], y[train_idx],
        eval_set=(X.iloc[val_idx], y[val_idx]),
        verbose=False
    )
    oof_probs[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]

thresholds = np.arange(0.50, 0.96, 0.01)
best_thresh = max(
    thresholds,
    key=lambda threshold: fbeta_score(
        y, oof_probs > threshold, beta=0.5
    )
)
print(f'Оптимальный порог на CV: {best_thresh:.2f}')

import os
import numpy as np
import argparse
from sklearn.model_selection import StratifiedKFold
import pickle

parser = argparse.ArgumentParser()
parser.add_argument('--graph_dir', type=str, required=True, help='Path to directory containing .pkl graphs')
args = parser.parse_args()

graph_dir = args.graph_dir
out_dir = os.path.join(graph_dir, '10fold_idx')
os.makedirs(out_dir, exist_ok=True)

# Load all graph files
graph_files = sorted([f for f in os.listdir(graph_dir) if f.endswith('.pkl')])
print(f"Found {len(graph_files)} graph files.")

labels = []
for f in graph_files:
    with open(os.path.join(graph_dir, f), 'rb') as infile:
        graph = pickle.load(infile)
        labels.append(graph['label'])

labels = np.array(labels)
indices = np.arange(len(graph_files))

# Stratified 10-fold split
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
for i, (train_idx, test_idx) in enumerate(skf.split(indices, labels)):
    np.save(os.path.join(out_dir, f'train_idx-{i}.npy'), train_idx)
    np.save(os.path.join(out_dir, f'test_idx-{i}.npy'), test_idx)
    print(f"Fold {i}: Train={len(train_idx)} Test={len(test_idx)}")

print("✅ 10-fold indices created and saved.")

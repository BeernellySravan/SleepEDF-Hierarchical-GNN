import os
import pickle
import numpy as np
from scipy import sparse
import random

def load_sleepedf_dataset(graph_folder='data/SleepEDF_graphs'):
    adj_list = []
    features_list = []
    labels_list = []

    for file in os.listdir(graph_folder):
        if file.endswith('.pkl'):
            path = os.path.join(graph_folder, file)
            with open(path, 'rb') as f:
                obj = pickle.load(f)

                # Load graph components
                adj = obj['adj']
                features = obj['features']
                raw_label = obj['label']

                # Binary label: 0=N1, 1=N2/N3
                label = float(raw_label)  # Already 0 or 1 from stage_map

                # Ensure dense for simplicity (sparse in processing)
                if not isinstance(adj, np.ndarray):
                    adj = np.array(adj)
                if not isinstance(features, np.ndarray):
                    features = np.array(features)

                adj_list.append(adj)
                features_list.append(features)
                labels_list.append(label)

    # Log original distribution
    unique, counts = np.unique(labels_list, return_counts=True)
    print("📊 Original label distribution:", dict(zip(unique, counts)))

    # Balance by undersampling majority (class 1 typically dominant)
    combined = list(zip(adj_list, features_list, labels_list))
    class_0 = [item for item in combined if item[2] == 0.0]
    class_1 = [item for item in combined if item[2] == 1.0]

    random.shuffle(class_1)
    min_size = min(len(class_0), len(class_1))
    class_1 = class_1[:min_size]  # Undersample to match minority

    balanced = class_0 + class_1
    random.shuffle(balanced)

    # Unpack
    adj_list, features_list, labels_list = zip(*balanced)
    adj_list = list(adj_list)
    features_list = list(features_list)
    labels_list = list(labels_list)

    # Log balanced
    unique, counts = np.unique(labels_list, return_counts=True)
    print("📊 Balanced label distribution:", dict(zip(unique, counts)))

    return adj_list, features_list, labels_list
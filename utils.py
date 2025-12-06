import os
import numpy as np
import pickle as pkl
import scipy.sparse as sp
from collections import defaultdict

def sample_mask(idx, l):
    mask = np.zeros(l)
    mask[idx] = 1
    return np.array(mask, dtype=bool)

def sparse_to_tuple(sparse_mx):
    def to_tuple(mx):
        if not sp.isspmatrix_coo(mx):
            mx = mx.tocoo()
        coords = np.vstack((mx.row, mx.col)).transpose()
        values = mx.data
        shape = mx.shape
        return coords, values, shape
    return [to_tuple(mx) for mx in sparse_mx] if isinstance(sparse_mx, list) else to_tuple(sparse_mx)

def preprocess_features(features):
    return sparse_to_tuple(features)

def normalize_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

def preprocess_adj(adj):
    if adj.shape[0] != adj.shape[1]:
        raise ValueError(f"Adjacency matrix must be square: got shape {adj.shape}")
    adj_normalized = normalize_adj(adj + sp.eye(adj.shape[0]))
    return sparse_to_tuple(adj_normalized)

def construct_feed_dict(features, support, labels, placeholders):
    feed_dict = {
        placeholders['labels']: labels,
        placeholders['features']: features,
        placeholders['num_features_nonzero']: features[1].shape
    }
    feed_dict.update({placeholders['support'][i]: support[i] for i in range(len(support))})
    return feed_dict

def graph_padding(adj_list, feat_list, pad_length):
    padded_adj_list = []
    padded_feat_list = []

    for adj, feat in zip(adj_list, feat_list):
        # Pad adjacency to [pad_length, pad_length]
        adj_dense = adj.toarray() if sp.issparse(adj) else np.array(adj)
        adj_padded = np.zeros((pad_length, pad_length), dtype=np.float32)
        rows = min(adj_dense.shape[0], pad_length)
        adj_padded[:rows, :rows] = adj_dense[:rows, :rows]
        padded_adj_list.append(sp.csr_matrix(adj_padded))

        # Pad features to [pad_length, 3]
        feat_dense = feat.todense() if hasattr(feat, 'todense') else np.array(feat)
        feat_padded = np.zeros((pad_length, 3), dtype=np.float32)
        feat_rows = min(feat_dense.shape[0], pad_length)
        feat_cols = min(feat_dense.shape[1], 3)
        feat_padded[:feat_rows, :feat_cols] = feat_dense[:feat_rows, :feat_cols]
        padded_feat_list.append(sp.csr_matrix(feat_padded))

    return padded_adj_list, padded_feat_list

def re_order(adj_list, feature_list, labels):
    binary_labels = [int(l) for l in labels if l in [0, 1]]
    max_count = max(sum(binary_labels), len(binary_labels) - sum(binary_labels))

    tag_d = defaultdict(list)
    for x in range(2):
        tag_d[f"string{x}"] = []

    for idx, label in enumerate(labels):
        if label in [0, 1]:
            tag_d[f"string{int(label)}"].append(idx)

    for i in range(2):
        count = len(tag_d[f"string{i}"])
        if count > 0:
            repeats = max_count // count
            tag_d[f"string{i}"] *= repeats
            extra = max_count - len(tag_d[f"string{i}"])
            tag_d[f"string{i}"] += tag_d[f"string{i}"][:extra]
        else:
            print(f"⚠️ Skipping category string{i} due to zero samples.")

    index_result = [None] * (2 * max_count)
    for x in range(2):
        index_result[x::2] = tag_d[f"string{x}"]

    reordered_adj = [adj_list[i] for i in index_result]
    reordered_feat = [feature_list[i] for i in index_result]
    reordered_labels = [labels[i] for i in index_result]
    return reordered_adj, reordered_feat, reordered_labels

def load_sleepedf_dataset(graph_folder='data/SleepEDF_graphs'):
    features_list, adj_list, labels_list = [], [], []

    for fname in os.listdir(graph_folder):
        if fname.endswith('.pkl'):
            with open(os.path.join(graph_folder, fname), 'rb') as f:
                graph = pkl.load(f)
                features_list.append(sp.csr_matrix(graph['features']))
                adj_list.append(sp.csr_matrix(graph['adj']))
                labels_list.append(float(graph['label']))

    unique, counts = np.unique(labels_list, return_counts=True)
    print("📊 Final label distribution:", dict(zip(unique, counts)))
    return features_list, adj_list, labels_list
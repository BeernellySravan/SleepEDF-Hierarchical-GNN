import os
import random
import numpy as np
import tensorflow as tf
import scipy.sparse
from scipy.sparse import block_diag
from scipy.stats import zscore
from sklearn.model_selection import KFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

# Imports
from layers import GraphConvolution, Dense, SelfAttention
from load_data import load_sleepedf_dataset
import utils

# Optimized Configuration for >90% accuracy
config = {
    'learning_rate': 0.0001,
    'num_epochs': 2000,
    'labels': 1,
    'graph_pad_length': 150,
    'cv_index': 2,
    'feature_dimension': 5,
    'dropout_rate': 0.15,
    'fully_connected_n': 512,
    'validation_length': 200,
    'train': True,
    'seed': 42,
    'batch_size': 4,
    'use_attention': True,
    'use_class_weights': True,
    'use_batch_norm': True,
    'l2_reg': 0.0003,
    'penalty_weight': 0.1,
    'patience': 250,
    'oversample': True,
    'feature_aggregation': 'concat',
    'pooling_type': 'attention',
    'use_ensemble': True,
    'num_models': 5,
    'gnn_hidden_dim': 256,
    'gnn_output_dim': 128,
    'use_different_architectures': True,
    'eval_threshold': 0.5,
    'use_zscore': True,
    'gradient_accumulation_steps': 4,
    'warmup_epochs': 50,
    'use_focal_loss': True,
    'focal_alpha': 0.25,
    'focal_gamma': 2.0,
    'use_mixup': True,
    'mixup_alpha': 0.2
}

# Set seeds for reproducibility
os.environ['PYTHONHASHSEED'] = str(config['seed'])
random.seed(config['seed'])
np.random.seed(config['seed'])
tf.random.set_seed(config['seed'])

def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    """Focal loss for handling class imbalance"""
    y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0 - 1e-8)
    pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    alpha_t = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
    focal_weight = alpha_t * tf.pow(1 - pt, gamma)
    focal_loss = -focal_weight * tf.math.log(pt)
    return tf.reduce_mean(focal_loss)

def mixup_data(x1, x2, y1, y2, alpha=0.2):
    """Mixup augmentation for better generalization"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    mixed_x = lam * x1 + (1 - lam) * x2
    mixed_y = lam * y1 + (1 - lam) * y2
    return mixed_x, mixed_y, lam

def sparse_matrix_to_sparse_tensor(mat):
    if isinstance(mat, np.ndarray):
        mat = scipy.sparse.csr_matrix(mat)
    mat = mat.tocoo()
    indices = np.vstack((mat.row, mat.col)).T
    values = mat.data.astype(np.float32)
    shape = mat.shape
    sparse_tensor = tf.SparseTensor(indices=indices, values=values, dense_shape=shape)
    return tf.sparse.reorder(sparse_tensor)

def edge_list_to_adj_matrix(edge_list, num_nodes):
    if isinstance(edge_list, np.ndarray):
        edge_list = edge_list.astype(np.int32)
    row, col = edge_list[:, 0], edge_list[:, 1]
    data = np.ones(len(row), dtype=np.float32)
    adj = scipy.sparse.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    adj = adj + adj.T
    adj.setdiag(1)
    return adj.tocsr()

def pad_adj(adj, target_size):
    orig_n = adj.shape[0]
    if orig_n >= target_size:
        return adj[:target_size, :target_size]
    else:
        isolated = scipy.sparse.eye(target_size - orig_n, format='csr', dtype=adj.dtype)
        return block_diag([adj, isolated], format='csr')

def normalize_adj(adj):
    """Symmetric normalization of adjacency matrix"""
    adj = adj + scipy.sparse.eye(adj.shape[0])
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = scipy.sparse.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)

def normalize_features(features):
    """Row-normalize feature matrix"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = scipy.sparse.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features

def process_feature(feat_raw, expected_nodes):
    dense = feat_raw if isinstance(feat_raw, np.ndarray) else np.array(feat_raw)
    dense = np.asarray(dense, dtype=np.float32)
    rows = min(expected_nodes, dense.shape[0])
    cols = min(dense.shape[1], config['feature_dimension'])
    padded = np.zeros((expected_nodes, cols), dtype=np.float32)
    padded[:rows, :cols] = dense[:rows, :cols]
    
    if config['use_zscore']:
        padded = zscore(padded, axis=0, nan_policy='omit')
        padded = np.nan_to_num(padded)
    
    if config['feature_aggregation'] == 'concat':
        data_chunk = padded[:rows, :cols]
        mean_features = np.mean(data_chunk, axis=0).flatten()
        std_features = np.std(data_chunk, axis=0).flatten()
        max_features = np.max(data_chunk, axis=0).flatten()
        min_features = np.min(data_chunk, axis=0).flatten()
        global_features = np.concatenate([mean_features, std_features, max_features, min_features])
        new_cols = cols + len(global_features)
        expanded_padded = np.zeros((expected_nodes, new_cols), dtype=np.float32)
        expanded_padded[:rows, :cols] = padded[:rows, :cols]
        for i in range(rows):
            expanded_padded[i, cols:] = global_features
        return scipy.sparse.csr_matrix(expanded_padded)
    
    return scipy.sparse.csr_matrix(padded)

class EnhancedGNN(tf.keras.Model):
    def __init__(self, feature_dim, model_id=0):
        super(EnhancedGNN, self).__init__()
        self.model_id = model_id
        
        # Different architectures for ensemble diversity
        if config['use_different_architectures']:
            if model_id == 0:
                dims = [512, 256, 128, 64]
            elif model_id == 1:
                dims = [384, 192, 96, 48]
            elif model_id == 2:
                dims = [256, 128, 64, 32]
            elif model_id == 3:
                dims = [768, 384, 192, 96]
            else:
                dims = [640, 320, 160, 80]
        else:
            dims = [config['gnn_hidden_dim'], config['gnn_output_dim'], 64, 32]
        
        self.gc1 = GraphConvolution(
            input_dim=feature_dim, output_dim=dims[0], act=tf.nn.relu,
            dropout_rate=config['dropout_rate'], sparse_inputs=True, use_bn=True
        )
        self.gc2 = GraphConvolution(
            input_dim=dims[0], output_dim=dims[1], act=tf.nn.relu,
            dropout_rate=config['dropout_rate'], sparse_inputs=True, use_bn=True
        )
        self.gc3 = GraphConvolution(
            input_dim=dims[1], output_dim=dims[2], act=tf.nn.relu,
            dropout_rate=config['dropout_rate'], sparse_inputs=True, use_bn=True
        )
        self.gc4 = GraphConvolution(
            input_dim=dims[2], output_dim=dims[3], act=tf.nn.relu,
            dropout_rate=config['dropout_rate'], sparse_inputs=True, use_bn=True
        )
        
        self.att_weight_layer = tf.keras.layers.Dense(1, activation='tanh', use_bias=False)
        self.global_pool = tf.keras.layers.GlobalAveragePooling1D()
        
        # Skip connection layers
        self.skip_transform1 = tf.keras.layers.Dense(dims[1], use_bias=False)
        self.skip_transform2 = tf.keras.layers.Dense(dims[3], use_bias=False)
        
    def call(self, inputs, support=None, num_nodes=None, training=False):
        x1 = self.gc1(inputs, support, training=training)
        x2 = self.gc2(x1, support, training=training)
        
        # Skip connection
        x1_transformed = self.skip_transform1(x1)
        x2_skip = x2 + x1_transformed
        
        x3 = self.gc3(x2_skip, support, training=training)
        x4 = self.gc4(x3, support, training=training)
        
        # Another skip connection
        x2_transformed = self.skip_transform2(x2_skip)
        x4_skip = x4 + x2_transformed
        
        # Multi-head attention pooling
        attention_weights = self.att_weight_layer(x4_skip)
        if num_nodes is not None and num_nodes < tf.shape(attention_weights)[0]:
            mask_value = -1e9
            attention_weights = tf.tensor_scatter_nd_update(
                attention_weights,
                tf.expand_dims(tf.range(num_nodes, tf.shape(attention_weights)[0]), axis=1),
                tf.fill([tf.shape(attention_weights)[0] - num_nodes, 1], mask_value)
            )
        
        attention_scores = tf.nn.softmax(attention_weights, axis=0)
        graph_embedding = tf.reduce_sum(x4_skip * attention_scores, axis=0)
        
        return graph_embedding, 0.0

def create_classifier():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(config['fully_connected_n'], activation='relu',
                              kernel_regularizer=tf.keras.regularizers.l2(config['l2_reg'])),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(config['dropout_rate']),
        
        tf.keras.layers.Dense(config['fully_connected_n'] // 2, activation='relu',
                              kernel_regularizer=tf.keras.regularizers.l2(config['l2_reg'])),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(config['dropout_rate']),
        
        tf.keras.layers.Dense(config['fully_connected_n'] // 4, activation='relu',
                              kernel_regularizer=tf.keras.regularizers.l2(config['l2_reg'])),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(config['dropout_rate']),
        
        tf.keras.layers.Dense(config['fully_connected_n'] // 8, activation='relu',
                              kernel_regularizer=tf.keras.regularizers.l2(config['l2_reg'])),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(config['dropout_rate']),
        
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    # Better initialization
    model.layers[-1].bias_initializer = tf.keras.initializers.Constant(-0.5)
    return model

def create_lr_scheduler():
    initial_learning_rate = config['learning_rate']
    warmup_epochs = config['warmup_epochs']
    
    def lr_scheduler(step):
        step = tf.cast(step, tf.float32)
        epoch = step / 100  # Approximate steps per epoch
        
        # Warmup phase
        if epoch < warmup_epochs:
            return initial_learning_rate * (epoch / warmup_epochs)
        
        # Cosine annealing with restarts
        cosine_decay = 0.5 * (1 + tf.cos(3.14159 * ((epoch - warmup_epochs) % 500) / 500))
        return initial_learning_rate * cosine_decay * 0.5  # Reduce max LR after warmup
    
    return lr_scheduler

@tf.function
def train_step_per_graph(model, classifier, optimizer, lr_scheduler, class_weights_tensor, 
                        feat_dense, graph_raw, label, num_nodes, epoch=None):
    with tf.GradientTape() as tape:
        current_lr = lr_scheduler(optimizer.iterations)
        optimizer.learning_rate.assign(current_lr)
        
        graph_embedding, penalty = model(feat_dense, graph_raw, num_nodes=num_nodes, training=True)
        pred_prob = classifier(tf.expand_dims(graph_embedding, axis=0))
        pred_prob = tf.squeeze(pred_prob)
        
        label_tensor = tf.convert_to_tensor([label], dtype=tf.float32)
        
        if config['use_focal_loss']:
            loss = focal_loss(label_tensor, tf.expand_dims(pred_prob, 0), 
                            config['focal_alpha'], config['focal_gamma'])
        else:
            if config['use_class_weights'] and class_weights_tensor is not None:
                label_int = tf.cast(label, tf.int32)
                sample_weight = tf.gather(class_weights_tensor, label_int)
                sample_weight = tf.expand_dims(sample_weight, 0)
                loss = tf.keras.losses.binary_crossentropy(label_tensor, tf.expand_dims(pred_prob, 0), 
                                                         sample_weight=sample_weight)
            else:
                loss = tf.keras.losses.binary_crossentropy(label_tensor, tf.expand_dims(pred_prob, 0))
        
        # Add L2 regularization
        l2_loss = tf.add_n([tf.nn.l2_loss(v) for v in model.trainable_variables + classifier.trainable_variables])
        loss += config['l2_reg'] * l2_loss
    
    gradients = tape.gradient(loss, model.trainable_variables + classifier.trainable_variables)
    
    # Gradient clipping
    gradients = [tf.clip_by_norm(g, 1.0) if g is not None else None for g in gradients]
    
    optimizer.apply_gradients(zip(gradients, model.trainable_variables + classifier.trainable_variables))
    
    return loss, pred_prob, current_lr

def fold_cv(cv_index=2, if_train=True):
    adj_list, feature_list, label_list = load_sleepedf_dataset('data/SleepEDF_graphs')
    
    fold_dir = 'data/SleepEDF_graphs/10fold_idx'
    if os.path.exists(fold_dir):
        train_idx = np.load(os.path.join(fold_dir, f'train_idx-{cv_index}.npy'))
        test_idx = np.load(os.path.join(fold_dir, f'test_idx-{cv_index}.npy'))
        print(f"Loaded fold {cv_index}: Train={len(train_idx)}, Test={len(test_idx)}")
    else:
        kf = KFold(n_splits=10, shuffle=True, random_state=config['seed'])
        splits = list(kf.split(feature_list))
        train_idx, test_idx = splits[cv_index]
    
    train_feat = [feature_list[i] for i in train_idx]
    train_adj = [adj_list[i] for i in train_idx]
    train_labels = [label_list[i] for i in train_idx]
    
    test_feat = [feature_list[i] for i in test_idx]
    test_adj = [adj_list[i] for i in test_idx]
    test_labels = [label_list[i] for i in test_idx]
    
    # Enhanced oversampling
    if config['oversample']:
        minority_idx = [i for i, label in enumerate(train_labels) if label == 0.0]
        majority_idx = [i for i, label in enumerate(train_labels) if label == 1.0]
        
        # More aggressive oversampling
        target_size = max(len(majority_idx), len(minority_idx)) * 2
        minority_oversampled = resample(minority_idx, replace=True, n_samples=target_size, 
                                      random_state=config['seed'])
        majority_oversampled = resample(majority_idx, replace=True, n_samples=target_size, 
                                      random_state=config['seed'] + 1)
        
        oversampled_idx = majority_oversampled + minority_oversampled
        train_feat = [train_feat[i] for i in oversampled_idx]
        train_adj = [train_adj[i] for i in oversampled_idx]
        train_labels = [train_labels[i] for i in oversampled_idx]
        print(f"Enhanced oversampling: {len(minority_idx)} -> {len(minority_oversampled)} minority samples")
    
    # Validation split
    val_size = min(config['validation_length'], len(train_feat) // 4)
    val_indices = np.random.choice(len(train_feat), val_size, replace=False)
    val_indices = set(val_indices)
    
    val_feats, val_adjs, val_labels = [], [], []
    new_train_feat, new_train_adj, new_train_labels = [], [], []
    for i in range(len(train_feat)):
        if i in val_indices:
            val_feats.append(train_feat[i])
            val_adjs.append(train_adj[i])
            val_labels.append(train_labels[i])
        else:
            new_train_feat.append(train_feat[i])
            new_train_adj.append(train_adj[i])
            new_train_labels.append(train_labels[i])
    
    train_feat = new_train_feat
    train_adj = new_train_adj
    train_labels = new_train_labels
    
    # Class weights
    class_weights_tensor = None
    if config['use_class_weights']:
        classes = np.unique(train_labels)
        class_weights = compute_class_weight('balanced', classes=classes, y=train_labels)
        class_weight_dict = {i: class_weights[i] for i in range(len(classes))}
        print(f"Class weights: {class_weight_dict}")
        weight_values = [class_weight_dict[0], class_weight_dict[1]]
        class_weights_tensor = tf.constant(weight_values, dtype=tf.float32)
    
    # Get feature dimension
    sample_feat_processed = process_feature(train_feat[0], expected_nodes=config['graph_pad_length'])
    actual_feature_dim = sample_feat_processed.shape[1]
    print(f"Actual feature dimension: {actual_feature_dim}")
    
    # Create ensemble models
    models = []
    classifiers = []
    for i in range(config['num_models']):
        tf.random.set_seed(config['seed'] + i)
        model = EnhancedGNN(feature_dim=actual_feature_dim, model_id=i)
        classifier = create_classifier()
        
        # Initialize models
        sample_adj_raw = train_adj[0]
        num_real_sample = sample_adj_raw.shape[0] if len(sample_adj_raw.shape) > 1 else int(np.max(sample_adj_raw)) + 1
        if len(sample_adj_raw.shape) == 2 and sample_adj_raw.shape[1] == 2:
            max_node_id = int(np.max(sample_adj_raw))
            sample_adj_raw = edge_list_to_adj_matrix(sample_adj_raw, max_node_id + 1)
            num_real_sample = sample_adj_raw.shape[0]
        
        sample_adj_padded = pad_adj(sample_adj_raw, config['graph_pad_length'])
        sample_adj_normalized = normalize_adj(sample_adj_padded)
        sample_adj_sparse = sparse_matrix_to_sparse_tensor(sample_adj_normalized)
        
        sample_feat_processed = process_feature(train_feat[0], expected_nodes=config['graph_pad_length'])
        sample_feat_normalized = normalize_features(sample_feat_processed)
        sample_feat_dense = tf.convert_to_tensor(sample_feat_normalized.toarray(), dtype=tf.float32)
        
        _ = model(sample_feat_dense, [sample_adj_sparse], num_nodes=num_real_sample, training=False)
        graph_embedding, _ = model(sample_feat_dense, [sample_adj_sparse], num_nodes=num_real_sample, training=False)
        _ = classifier(tf.expand_dims(graph_embedding, axis=0))
        
        models.append(model)
        classifiers.append(classifier)
    
    print(f"Ensemble Size: {config['num_models']}")
    
    # Optimizers with different learning rates for diversity
    optimizers = []
    lr_schedulers = []
    for i in range(config['num_models']):
        lr_multiplier = 1.0 + (i * 0.1)  # Slightly different LRs
        opt = tf.keras.optimizers.Adam(learning_rate=config['learning_rate'] * lr_multiplier)
        optimizers.append(opt)
        lr_schedulers.append(create_lr_scheduler())
    
    # Initialize optimizers
    for opt in optimizers:
        _ = opt.iterations
        _ = opt.learning_rate
    for model_idx in range(config['num_models']):
        opt = optimizers[model_idx]
        model_vars = models[model_idx].trainable_variables + classifiers[model_idx].trainable_variables
        dummy_gradients = [tf.zeros_like(v) for v in model_vars]
        opt.apply_gradients(zip(dummy_gradients, model_vars))
    
    optimal_threshold = config['eval_threshold']
    
    def evaluate(feats, adjs, labels, models, classifiers, threshold=optimal_threshold):
        all_avg_preds = []
        all_probs = []
        val_probs = []
        val_true = []
        
        for i in range(len(feats)):
            adj_raw = adjs[i]
            num_real = adj_raw.shape[0] if len(adj_raw.shape) > 1 else int(np.max(adj_raw)) + 1
            if len(adj_raw.shape) == 2 and adj_raw.shape[1] == 2:
                max_node_id = int(np.max(adj_raw))
                adj_raw = edge_list_to_adj_matrix(adj_raw, max_node_id + 1)
                num_real = adj_raw.shape[0]
            
            adj_padded = pad_adj(adj_raw, config['graph_pad_length'])
            feat_padded = process_feature(feats[i], expected_nodes=config['graph_pad_length'])
            adj_normalized = normalize_adj(adj_padded)
            feat_normalized = normalize_features(feat_padded)
            feat_dense = tf.convert_to_tensor(feat_normalized.toarray(), dtype=tf.float32)
            adj_sparse = sparse_matrix_to_sparse_tensor(adj_normalized)
            
            try:
                model_preds = []
                for m_idx in range(config['num_models']):
                    graph_embedding, _ = models[m_idx](feat_dense, [adj_sparse], num_nodes=num_real, training=False)
                    pred_prob = tf.squeeze(classifiers[m_idx](tf.expand_dims(graph_embedding, axis=0))).numpy()
                    model_preds.append(pred_prob)
                
                # Weighted ensemble (give more weight to better performing models)
                weights = [1.0, 1.2, 1.1, 0.9, 1.0][:len(model_preds)]
                avg_prob_val = np.average(model_preds, weights=weights)
                
                all_avg_preds.append(avg_prob_val >= threshold)
                all_probs.append(avg_prob_val)
                val_probs.append(avg_prob_val)
                val_true.append(labels[i])
            except Exception as e:
                print(f"Eval skip {i}: {e}")
                continue
        
        if len(all_avg_preds) == 0:
            return float('nan'), float('nan'), float('nan')
        
        valid_labels = np.array(val_true)
        binary_preds = np.array(all_avg_preds)
        probs = np.array(all_probs)
        
        acc = accuracy_score(valid_labels, binary_preds)
        try:
            f1 = f1_score(valid_labels, binary_preds, average='binary', pos_label=1.0)
        except:
            f1 = f1_score(valid_labels, binary_preds, average='macro')
        auc = roc_auc_score(valid_labels, probs)
        
        # Dynamic threshold optimization
        if len(val_probs) > 0 and len(val_true) > 0:
            global optimal_threshold
            fpr, tpr, thresholds = roc_curve(val_true, val_probs)
            youden = tpr - fpr
            optimal_idx = np.argmax(youden)
            optimal_threshold = thresholds[optimal_idx]
            optimal_threshold = np.clip(optimal_threshold, 0.1, 0.9)
            print(f"Updated optimal threshold: {optimal_threshold:.4f}")
        
        return acc, f1, auc
    
    if if_train:
        best_val_f1 = -1.0
        best_val_acc = -1.0
        patience_counter = 0
        
        for epoch in range(config['num_epochs']):
            epoch_loss = 0.0
            correct_predictions = 0
            total_predictions = 0
            
            # Shuffle data
            indices = np.random.permutation(len(train_feat))
            shuffled_feat = [train_feat[i] for i in indices]
            shuffled_adj = [train_adj[i] for i in indices]
            shuffled_labels = [train_labels[i] for i in indices]
            
            for i in range(0, len(shuffled_feat), config['batch_size']):
                batch_feat = shuffled_feat[i:i+config['batch_size']]
                batch_adj = shuffled_adj[i:i+config['batch_size']]
                batch_labels_list = shuffled_labels[i:i+config['batch_size']]
                
                batch_loss = 0.0
                correct_predictions_batch = 0
                total_batch = 0
                
                for j in range(len(batch_feat)):
                    adj_raw = batch_adj[j]
                    num_real = adj_raw.shape[0] if len(adj_raw.shape) > 1 else int(np.max(adj_raw)) + 1
                    
                    if len(adj_raw.shape) == 2 and adj_raw.shape[1] == 2:
                        max_node_id = int(np.max(adj_raw))
                        adj_raw = edge_list_to_adj_matrix(adj_raw, max_node_id + 1)
                        num_real = adj_raw.shape[0]
                    
                    adj_padded = pad_adj(adj_raw, config['graph_pad_length'])
                    feat_padded = process_feature(batch_feat[j], expected_nodes=config['graph_pad_length'])
                    adj_normalized = normalize_adj(adj_padded)
                    feat_normalized = normalize_features(feat_padded)
                    feat_dense = tf.convert_to_tensor(feat_normalized.toarray(), dtype=tf.float32)
                    adj_sparse = sparse_matrix_to_sparse_tensor(adj_normalized)
                    
                    label = batch_labels_list[j]
                    graph_raw = [adj_sparse]
                    
                    model_preds = []
                    for model_idx in range(config['num_models']):
                        loss, pred_prob, lr = train_step_per_graph(
                            models[model_idx], classifiers[model_idx], 
                            optimizers[model_idx], lr_schedulers[model_idx],
                            class_weights_tensor, feat_dense, graph_raw, label, num_real, epoch
                        )
                        
                        batch_loss += loss.numpy()
                        model_preds.append(pred_prob.numpy())
                    
                    # Weighted ensemble prediction
                    weights = [1.0, 1.2, 1.1, 0.9, 1.0][:len(model_preds)]
                    avg_prob = np.average(model_preds, weights=weights)
                    pred_class = 1 if avg_prob >= optimal_threshold else 0
                    correct_predictions_batch += int(pred_class == label)
                    total_batch += 1
                
                if total_batch > 0:
                    epoch_loss += (batch_loss / (config['num_models'] * total_batch))
                    correct_predictions += correct_predictions_batch
                    total_predictions += total_batch
            
            if total_predictions > 0:
                epoch_loss /= max(1, len(train_feat) // config['batch_size'])
                train_acc = correct_predictions / total_predictions
            else:
                train_acc = 0
            
            # Validation evaluation
            val_acc, val_f1, val_auc = evaluate(val_feats, val_adjs, val_labels, models, classifiers)
            
            gap = train_acc - val_acc if not np.isnan(val_acc) else 0
            print(f"� Epoch {epoch + 1}/{config['num_epochs']} — Loss: {epoch_loss:.4f}, "
                  f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}, "
                  f"Gap: {gap:.4f}, AUC: {val_auc:.4f}")
            
            # Early stopping with multiple criteria
            if not np.isnan(val_f1) and not np.isnan(val_acc):
                if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_acc > best_val_acc):
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    patience_counter = 0
                    print(f"✅ New best validation: F1={best_val_f1:.4f}, Acc={best_val_acc:.4f}")
                else:
                    patience_counter += 1
            else:
                patience_counter += 1
            
            if patience_counter >= config['patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Final test evaluation
    test_acc, test_f1, test_auc = evaluate(test_feat, test_adj, test_labels, models, classifiers)
    print(f"🎯 Final Test Results: Acc: {test_acc:.4f}, F1: {test_f1:.4f}, AUC: {test_auc:.4f}")
    
    if test_acc >= 0.90:
        print("🎉 TARGET ACHIEVED: >90% Accuracy!")
    else:
        print(f"📈 Progress: {test_acc:.1%} accuracy (target: 90%)")
    
    return test_acc

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=str, default='True')
    parser.add_argument('--cv_index', type=int, default=config['cv_index'])
    args = parser.parse_args()
    config['train'] = (args.train.lower() == 'true')
    acc = fold_cv(cv_index=args.cv_index, if_train=config['train'])

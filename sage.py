import tensorflow as tf
from layers import GraphConvolution

class SAGE(tf.keras.Model):
    def __init__(self, n=100, d=3, hidden_d=128, u=16, d_a=64, r=16, dropout_rate=0.5):
        super(SAGE, self).__init__()
        self.n = n
        self.d = d
        self.hidden_d = hidden_d
        self.u = u
        self.d_a = d_a
        self.r = r
        initializer = tf.keras.initializers.HeNormal(seed=123)
        
        # GCN Layers - no need to set support dynamically
        self.gcn1 = GraphConvolution(
            input_dim=self.d,
            output_dim=self.hidden_d,
            act=tf.nn.relu,
            dropout_rate=dropout_rate,
            sparse_inputs=True,
            use_bn=True
        )
        self.gcn2 = GraphConvolution(
            input_dim=self.hidden_d,
            output_dim=self.u,
            act=tf.nn.relu,
            dropout_rate=dropout_rate,
            sparse_inputs=True,
            use_bn=False
        )
        
        # Attention weights
        self.W_s1 = self.add_weight(
            name="W_s1",
            shape=(self.d_a, self.u),
            initializer=initializer,
            trainable=True
        )
        self.W_s2 = self.add_weight(
            name="W_s2",
            shape=(self.r, self.d_a),
            initializer=initializer,
            trainable=True
        )
        
    def call(self, features, placeholders, training=False):
        # Get support matrix from placeholders
        support = placeholders['support']
        
        # Forward pass through graph convolution layers
        x = self.gcn1(features, support, training=training)
        H = self.gcn2(x, support, training=training)
        
        # Attention mechanism
        W_s1_H = tf.matmul(self.W_s1, tf.transpose(H))              # [d_a, batch]
        tanh_output = tf.tanh(W_s1_H)                               # [d_a, batch]
        A = tf.nn.softmax(tf.matmul(self.W_s2, tanh_output), axis=-1)  # [r, batch]
        M = tf.matmul(A, H)                                         # [r, u]
        
        # Penalize redundancy in attention heads
        A_T = tf.transpose(A)
        AA_T = tf.matmul(A, A_T) - tf.eye(self.r)
        penalty = tf.square(tf.norm(AA_T))                          # Scalar penalty
        
        return M, penalty
        
    def get_config(self):
        return {
            "n": self.n,
            "d": self.d,
            "hidden_d": self.hidden_d,
            "u": self.u,
            "d_a": self.d_a,
            "r": self.r
        }
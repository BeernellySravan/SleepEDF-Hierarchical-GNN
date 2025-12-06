import tensorflow as tf
import math

# GELU activation function
def gelu(x):
    return 0.5 * x * (1.0 + tf.tanh(tf.sqrt(2.0 / math.pi) * (x + 0.044715 * tf.pow(x, 3))))

# Universal dot product function
def dot(x, y, sparse=False):
    return tf.sparse.sparse_dense_matmul(x, y) if sparse and isinstance(x, tf.SparseTensor) else tf.matmul(x, y)

# 🔷 Dense Layer
class Dense(tf.keras.layers.Layer):
    def __init__(self, input_dim, output_dim, dropout_rate=0.5, sparse_inputs=False,
                 activation=gelu, use_bias=True, use_residual=False, use_bn=True):
        super(Dense, self).__init__()
        self.activation = activation
        self.use_bias = use_bias
        self.use_residual = use_residual
        self.use_bn = use_bn
        self.sparse_inputs = sparse_inputs
        self.dropout_rate = dropout_rate
        self.weight = self.add_weight("weight", shape=(input_dim, output_dim),
                                      initializer="glorot_uniform", trainable=True)
        if use_bias:
            self.bias = self.add_weight("bias", shape=(output_dim,),
                                         initializer="zeros", trainable=True)
        if use_bn:
            self.bn = tf.keras.layers.BatchNormalization()
        self.dropout = tf.keras.layers.Dropout(rate=self.dropout_rate)
    def call(self, inputs, training=False):
        x = inputs
        if self.sparse_inputs and isinstance(x, tf.SparseTensor):
            x = tf.sparse.to_dense(x)
        x = tf.cast(x, tf.float32)
        x = self.dropout(x, training=training)
        output = dot(x, self.weight, sparse=False)
        if self.use_bias:
            output += self.bias
        if self.use_bn:
            output = self.bn(output, training=training)
        if self.use_residual and x.shape[-1] == output.shape[-1]:
            output += x
        return self.activation(output)

# 🔶 Graph Convolution Layer
class GraphConvolution(tf.keras.layers.Layer):
    def __init__(self, input_dim, output_dim, support=None,
                 dropout_rate=0.5, sparse_inputs=False,
                 act=tf.nn.relu, use_bias=True,
                 use_residual=False, use_bn=True):
        super(GraphConvolution, self).__init__()
        self.act = act
        self.use_bias = use_bias
        self.use_residual = use_residual
        self.use_bn = use_bn
        self.sparse_inputs = sparse_inputs
        self.dropout_rate = dropout_rate
        self.output_dim = output_dim
        self.input_dim = input_dim
        self.dropout = tf.keras.layers.Dropout(rate=self.dropout_rate)
        
        self.kernel = self.add_weight("kernel", 
                                       shape=(input_dim, output_dim),
                                       initializer="glorot_uniform", 
                                       trainable=True)
        
        if use_bias:
            self.bias = self.add_weight("bias", shape=(output_dim,),
                                         initializer="zeros", trainable=True)
        if use_bn:
            self.bn = tf.keras.layers.BatchNormalization()
            
    def call(self, inputs, support=None, training=False):
        x = inputs
        if self.sparse_inputs and isinstance(x, tf.SparseTensor):
             x_dense = tf.sparse.to_dense(x)
        else:
             x_dense = x

        x_dense = tf.cast(x_dense, tf.float32)
        x_dense = self.dropout(x_dense, training=training)
        
        # Apply feature transformation
        h = dot(x_dense, self.kernel, sparse=False)
        
        # Apply support matrix (Adjacency)
        if support is not None:
            if isinstance(support, list):
                support = support[0]
            if isinstance(support, tf.Tensor) and len(support.shape) == 2:
                support = tf.sparse.from_dense(support)
            elif not isinstance(support, tf.SparseTensor):
                raise ValueError("Support matrix must be Tensor or SparseTensor")
            
            support = tf.sparse.reorder(support)
            h = dot(support, h, sparse=True) # Graph aggregation (A * H * W)
        
        output = h
        
        if self.use_bias:
            output += self.bias
        if self.use_bn:
            output = self.bn(output, training=training)
            
        # Residual connection on the final output of this layer
        if self.use_residual and x_dense.shape[-1] == output.shape[-1]:
            output += x_dense
            
        return self.act(output)

# 🔷 Self-Attention Layer
class SelfAttention(tf.keras.layers.Layer):
    def __init__(self, input_dim, output_dim):
        super(SelfAttention, self).__init__()
        self.W_1 = self.add_weight("W_1", shape=(10, input_dim),
                                    initializer="glorot_uniform", trainable=True)
        self.W_2 = self.add_weight("W_2", shape=(output_dim, 10),
                                    initializer="glorot_uniform", trainable=True)
    def call(self, inputs):
        x = inputs 
        x_T = tf.transpose(x)
        tanh_proj = tf.tanh(tf.matmul(self.W_1, x_T))
        attn_scores = tf.nn.softmax(tf.matmul(self.W_2, tanh_proj), axis=-1)
        return tf.matmul(attn_scores, x)
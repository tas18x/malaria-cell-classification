import tensorflow as tf
from tensorflow.keras import layers, applications

@tf.keras.utils.register_keras_serializable(package='malaria')
class ChannelPool(layers.Layer):
    """Average and max over the channel axis -> (H, W, 2). Used by spatial attention."""
    def call(self, x):
        return tf.concat([tf.reduce_mean(x, axis=-1, keepdims=True),
                          tf.reduce_max(x, axis=-1, keepdims=True)], axis=-1)
    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], 2)

def binary_focal_loss(gamma=2.0, alpha=0.6):
    """Focal loss: down-weights easy cells, focuses on hard ones. alpha>0.5 favours parasitized."""
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        p = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        p_t = y_true * p + (1 - y_true) * (1 - p)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        return tf.reduce_mean(-alpha_t * tf.pow(1 - p_t, gamma) * tf.math.log(p_t))
    return loss

def multi_scale_block(x, channels, name):
    """Three parallel dilated convolutions (dilation 1, 2, 3) + residual skip path."""
    branches = []
    for d in (1, 2, 3):
        b = layers.SeparableConv2D(channels // 2, 3, padding='same', dilation_rate=d,
                                   use_bias=False, name=f'{name}_d{d}')(x)
        b = layers.BatchNormalization(name=f'{name}_d{d}_bn')(b)
        branches.append(layers.Activation('swish', name=f'{name}_d{d}_act')(b))
    y = layers.Concatenate(name=f'{name}_concat')(branches)
    y = layers.Conv2D(channels, 1, use_bias=False, name=f'{name}_mix')(y)
    y = layers.BatchNormalization(name=f'{name}_mix_bn')(y)
    y = layers.Add(name=f'{name}_skip')([x, y])
    return layers.Activation('swish', name=f'{name}_out')(y)

def cbam_block(x, channels, reduction=8, name='cbam'):
    """CBAM = channel attention ("what") then spatial attention ("where")."""
    mlp1 = layers.Dense(channels // reduction, activation='relu', name=f'{name}_mlp1')
    mlp2 = layers.Dense(channels, name=f'{name}_mlp2')
    avg = mlp2(mlp1(layers.GlobalAveragePooling2D(keepdims=True, name=f'{name}_gap')(x)))
    mx = mlp2(mlp1(layers.GlobalMaxPooling2D(keepdims=True, name=f'{name}_gmp')(x)))
    gate = layers.Activation('sigmoid', name=f'{name}_channel_gate')(layers.Add(name=f'{name}_sum')([avg, mx]))
    x = layers.Multiply(name=f'{name}_channel_out')([x, gate])
    s = ChannelPool(name=f'{name}_pool')(x)
    s = layers.Conv2D(1, 7, padding='same', activation='sigmoid', name=f'{name}_spatial_gate')(s)
    return layers.Multiply(name=f'{name}_spatial_out')([x, s])

def build_proposed(config, use_multiscale=True, use_cbam=True, weights='imagenet', name='proposed'):
    shape = (*config['image_size'], 3)
    backbone = applications.EfficientNetB0(weights=weights, include_top=False, input_shape=shape)
    for layer in backbone.layers[:-config['fine_tune_layers']]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    inputs = tf.keras.Input(shape=shape, name='image')
    x = layers.RandomFlip('horizontal', seed=config['seed'], name='aug_flip')(inputs)
    x = layers.RandomRotation(0.07, seed=config['seed'], name='aug_rotate')(x)
    x = backbone(x, training=False)                                   # (7,7,1280)
    x = layers.Conv2D(128, 1, use_bias=False, name='neck_conv')(x)    # (7,7,128)
    x = layers.BatchNormalization(name='neck_bn')(x)
    x = layers.Activation('swish', name='neck_act')(x)
    if use_multiscale:
        x = multi_scale_block(x, 128, 'msd')                          # (7,7,128)
    if use_cbam:
        x = cbam_block(x, 128, 8, 'cbam')                             # (7,7,128)
    x = layers.Activation('linear', name='cam_features')(x)           # Grad-CAM reads this layer
    g = layers.Concatenate(name='pool_concat')([layers.GlobalAveragePooling2D(name='gap')(x),
                                               layers.GlobalMaxPooling2D(name='gmp')(x)])  # (256)
    x = layers.Dense(64, activation='relu', name='head_dense')(g)
    x = layers.Dropout(0.4, name='head_dropout')(x)
    outputs = layers.Dense(1, activation='sigmoid', name='score')(x)
    return tf.keras.Model(inputs, outputs, name=name)

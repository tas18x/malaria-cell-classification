import tensorflow as tf
from tensorflow.keras import layers, applications

BUILDERS = {'resnet50': applications.ResNet50,
            'mobilenetv2': applications.MobileNetV2,
            'densenet121': applications.DenseNet121,
            'efficientnetb0': applications.EfficientNetB0}

def build_model(name, config):
    shape = (*config['image_size'], 3)
    backbone = BUILDERS[name](weights='imagenet', include_top=False, input_shape=shape)
    # Fine-tune only the last 30 layers; keep BatchNorm frozen.
    for layer in backbone.layers[:-config['fine_tune_layers']]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    inputs = tf.keras.Input(shape=shape)
    x = layers.RandomFlip('horizontal', seed=config['seed'])(inputs)
    x = layers.RandomRotation(0.07, seed=config['seed'])(x)
    # Standard pretrained normalization, saved inside the model.
    if name == 'resnet50':
        x = tf.keras.ops.flip(x, axis=-1)  # RGB -> BGR
        x = layers.Normalization(mean=[103.939,116.779,123.68], variance=[1.,1.,1.])(x)
    elif name == 'mobilenetv2':
        x = layers.Rescaling(1/127.5, offset=-1)(x)
    elif name == 'densenet121':
        x = layers.Rescaling(1/255)(x)
        x = layers.Normalization(mean=[0.485,0.456,0.406],
                                 variance=[0.229**2,0.224**2,0.225**2])(x)
    # EfficientNetB0 already contains its own preprocessing.
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = tf.keras.Model(inputs, outputs, name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(config['learning_rate']),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model

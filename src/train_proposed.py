import json
from pathlib import Path
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from .proposed_model import build_proposed, binary_focal_loss

def train_variant(name, train_ds, val_ds, config, use_multiscale=True, use_cbam=True,
                  loss_name='focal', folder='saved_models/proposed', filename='best_model.keras',
                  weights='imagenet'):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(config['seed'])
    model = build_proposed(config, use_multiscale, use_cbam, weights, name=name)
    loss = (binary_focal_loss(config['focal_gamma'], config['focal_alpha'])
            if loss_name == 'focal' else 'binary_crossentropy')
    model.compile(optimizer=tf.keras.optimizers.Adam(config['learning_rate']),
                  loss=loss, metrics=['accuracy'])
    Path(folder).mkdir(parents=True, exist_ok=True)
    checkpoint = Path(folder) / filename
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=config['patience'],
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_loss', save_best_only=True)]
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=config['epochs'], callbacks=callbacks)
    h = pd.DataFrame(history.history)
    h.index += 1
    h.to_csv(f'experiments/{name}_history.csv', index_label='epoch')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, metric in zip(axes, ['accuracy', 'loss']):
        ax.plot(h.index, h[metric], label='train')
        ax.plot(h.index, h['val_' + metric], label='validation')
        ax.set_title(f'{name}: {metric}'); ax.set_xlabel('Epoch'); ax.legend()
    fig.tight_layout(); fig.savefig(f'experiments/{name}_learning.png'); plt.show(); plt.close(fig)
    best = tf.keras.models.load_model(checkpoint, compile=False)   # reload the SAVED best model
    manifest_path = Path('saved_models/weights_manifest.json')
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[name] = {'filename': str(checkpoint), 'parameters': best.count_params(),
                      'size_mb': round(checkpoint.stat().st_size / 1e6, 2),
                      'framework': 'TensorFlow/Keras', 'release': 'v2.0-lab4',
                      'use_multiscale': use_multiscale, 'use_cbam': use_cbam, 'loss': loss_name,
                      'best_val_epoch': int(h.val_loss.idxmin()),
                      'best_val_loss': float(h.val_loss.min()), 'epochs_run': len(h)}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(manifest[name])
    del model, best
    tf.keras.backend.clear_session()

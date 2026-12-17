import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = {'Uninfected': 0, 'Parasitized': 1}

def prepare_splits(dataset, output, config):
    dataset, output = Path(dataset), Path(output)
    rows = []
    for name, label in CLASSES.items():
        for path in sorted((dataset / name).glob('*.png')):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append([str(path.relative_to(dataset)), label, digest])
    data = pd.DataFrame(rows, columns=['path', 'label', 'hash'])
    # Drop all conflicting-label duplicates, then keep one copy of each image.
    conflict = data.groupby('hash')['label'].transform('nunique') > 1
    data = data[~conflict].drop_duplicates('hash').reset_index(drop=True)
    data['index'] = data.index
    assert data['label'].nunique() == 2
    split_file = output / 'split_indices.csv'
    if split_file.exists():
        saved = pd.read_csv(split_file)
        if not saved[data.columns].equals(data):
            raise ValueError('Dataset changed. Keep the original locked split for Lab 4.')
        return saved
    train, rest = train_test_split(data, test_size=1-config['train_ratio'],
                                   stratify=data.label, random_state=config['seed'])
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label,
                                 random_state=config['seed'])
    splits = pd.concat([train.assign(split='train'), val.assign(split='val'),
                        test.assign(split='test')]).sort_values('index')
    splits.to_csv(split_file, index=False)
    (output / 'class_map.json').write_text(json.dumps(CLASSES, indent=2))
    (output / 'preprocessing.json').write_text(json.dumps({
        'image_size': config['image_size'], 'color': 'RGB', 'input_range': [0,255],
        'normalization': 'inside each saved model', 'threshold': config['threshold']}, indent=2))
    return splits

def make_dataset(rows, dataset, config, training=False):
    import tensorflow as tf
    paths = [str(Path(dataset) / p) for p in rows.path]
    ds = tf.data.Dataset.from_tensor_slices((paths, rows.label.to_numpy()))
    if training:
        ds = ds.shuffle(len(rows), seed=config['seed'])
    def read_image(path, label):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, config['image_size'])
        return image, tf.reshape(tf.cast(label, tf.float32), (1,))
    return ds.map(read_image, num_parallel_calls=tf.data.AUTOTUNE).batch(
        config['batch_size']).prefetch(tf.data.AUTOTUNE)

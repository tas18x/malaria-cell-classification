import io
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                      # lets `python src/inference.py` find the src package
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
from src import proposed_model                     # only registers the custom layer (no training code)

MODEL_FILES = {
    'proposed': 'saved_models/proposed/best_model.keras',
    'resnet50': 'saved_models/baselines/resnet50_best.keras',
    'mobilenetv2': 'saved_models/baselines/mobilenetv2_best.keras',
    'densenet121': 'saved_models/baselines/densenet121_best.keras',
    'efficientnetb0': 'saved_models/baselines/efficientnetb0_best.keras',
}

class ModelPredictor:
    """Loads ONLY saved weights + saved preprocessing files. No training, no dataset code."""
    def __init__(self, root=ROOT, weights=MODEL_FILES['proposed']):
        root = Path(root)
        prep = root / 'saved_models/preprocessors'
        settings = json.loads((prep / 'preprocessing.json').read_text())
        class_map = json.loads((prep / 'class_map.json').read_text())
        self.size = tuple(settings['image_size'])
        self.threshold = float(settings['threshold'])
        self.names = {v: k for k, v in class_map.items()}
        self.model = tf.keras.models.load_model(root / weights, compile=False)
        self.cam_model = tf.keras.Model(self.model.inputs, [self._feature_tensor(), self.model.output])
        self.predict(np.zeros((*self.size, 3), dtype=np.uint8), explain=False)   # warm-up call

    def _feature_tensor(self):
        """Last 7x7 feature map: our 'cam_features' layer, or the backbone output for a baseline."""
        try:
            return self.model.get_layer('cam_features').output
        except ValueError:
            backbone = next(l for l in self.model.layers if isinstance(l, tf.keras.Model))
            return backbone._inbound_nodes[0].output_tensors[0]

    def _to_array(self, raw):
        if isinstance(raw, (str, Path)):
            image = Image.open(raw)
        elif isinstance(raw, (bytes, bytearray)):
            image = Image.open(io.BytesIO(raw))
        elif isinstance(raw, Image.Image):
            image = raw
        else:
            return np.asarray(raw)[..., :3].astype(np.uint8)
        return np.asarray(image.convert('RGB'))

    def predict(self, raw_input, explain=True):
        array = self._to_array(raw_input)
        x = tf.image.resize(array, self.size)[None, ...]            # same resize as training
        start = time.perf_counter()
        score = float(self.model(x, training=False).numpy()[0, 0])
        latency = (time.perf_counter() - start) * 1000
        label = int(score >= self.threshold)
        confidence = score if label == 1 else 1 - score
        result = {'prediction': self.names[label], 'confidence': confidence,
                  'parasitized_score': score, 'low_confidence': confidence < 0.7,
                  'latency_ms': latency}
        result['explanation'] = self.explain(x, label, np.asarray(x[0]).astype(np.uint8)) if explain else None
        return result

    def explain(self, x, label, image):
        """Grad-CAM: which image regions pushed the score towards the predicted class."""
        with tf.GradientTape() as tape:
            features, score = self.cam_model(x, training=False)
            target = score[:, 0] if label == 1 else 1 - score[:, 0]
        grads = tape.gradient(target, features)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
        cam = cam / (cam.max() + 1e-8)
        cam = tf.image.resize(cam[..., None], self.size).numpy()[..., 0]
        colored = (matplotlib.colormaps['jet'](cam)[..., :3] * 255).astype(np.uint8)
        overlay = (0.6 * image + 0.4 * colored).astype(np.uint8)
        return {'method': 'Grad-CAM', 'heatmap': cam, 'overlay': overlay}

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python src/inference.py path/to/cell_image.png [overlay_output.png]')
    predictor = ModelPredictor()
    out = predictor.predict(sys.argv[1])
    print({k: v for k, v in out.items() if k != 'explanation'})
    if len(sys.argv) > 2:
        Image.fromarray(out['explanation']['overlay']).save(sys.argv[2])
        print('Grad-CAM overlay saved to', sys.argv[2])

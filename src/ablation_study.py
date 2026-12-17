from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from .proposed_model import build_proposed          # also registers the custom layer
from .train_proposed import train_variant
from .metrics import evaluate_model

# name -> (description, use_multiscale, use_cbam, loss)   ONE factor changes per row.
VARIANTS = {
    'A_full':          ('Full proposed model',                     True,  True,  'focal'),
    'B_no_cbam':       ('B: without CBAM attention',               True,  False, 'focal'),
    'C_no_multiscale': ('C: without multi-scale residual block',   False, True,  'focal'),
    'D_no_focal':      ('D: standard BCE instead of focal loss',   True,  True,  'bce'),
}
DELTA_COLUMNS = ['accuracy', 'f1_macro', 'sensitivity', 'specificity', 'roc_auc', 'pr_auc']

def checkpoint_of(key):
    if key == 'A_full':                                   # same run as the final proposed model
        return Path('saved_models/proposed/best_model.keras')
    return Path('saved_models/ablations') / f'{key}.keras'

def run_ablation(train_ds, val_ds, test_ds, y_test, config):
    rows = []
    for key, (text, ms, cb, loss_name) in VARIANTS.items():
        ckpt = checkpoint_of(key)
        if not ckpt.exists():
            if key == 'A_full':
                raise FileNotFoundError('Train the full proposed model first (Module 4).')
            train_variant(key, train_ds, val_ds, config, ms, cb, loss_name,
                          folder='saved_models/ablations', filename=ckpt.name)
        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(ckpt, compile=False)
        result = evaluate_model(model, key, test_ds, y_test, config['threshold'])
        result['description'] = text
        rows.append(result)
        del model
    table = pd.DataFrame(rows).set_index('model')
    full = table.loc['A_full']
    for c in DELTA_COLUMNS:                              # delta = full - variant (positive = component helps)
        table['delta_' + c] = full[c] - table[c]
    keep = ['description', 'parameters_m', 'latency_ms', 'fn', 'fp'] + DELTA_COLUMNS + ['delta_' + c for c in DELTA_COLUMNS]
    table = table[keep]
    table.to_csv('experiments/lab4_ablation_table.csv')
    return table

def plot_deltas(table, path='experiments/lab4_ablation_delta.png'):
    d = table.drop(index='A_full')[['delta_f1_macro', 'delta_sensitivity', 'delta_roc_auc']] * 100
    d.columns = ['Macro-F1', 'Sensitivity (recall)', 'ROC-AUC']
    ax = d.plot.bar(figsize=(9, 4), rot=0)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_ylabel('Delta = Full - Variant (percentage points)')
    ax.set_title('Contribution of each component (positive = component helps)')
    plt.tight_layout(); plt.savefig(path); plt.show()

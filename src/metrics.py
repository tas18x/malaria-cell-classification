import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, precision_recall_curve, auc, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay)

def evaluate_model(model, name, test_ds, y, threshold=0.5):
    scores = model.predict(test_ds, verbose=0).ravel()
    pred = (scores >= threshold).astype(int)
    result = {'model': name, 'accuracy': accuracy_score(y,pred)}
    for average in ['macro','weighted']:
        result['precision_'+average] = precision_score(y,pred,average=average,zero_division=0)
        result['recall_'+average] = recall_score(y,pred,average=average,zero_division=0)
        result['f1_'+average] = f1_score(y,pred,average=average,zero_division=0)
    result['roc_auc'] = roc_auc_score(y,scores)
    precision, recall, _ = precision_recall_curve(y,scores)
    result['pr_auc'] = auc(recall,precision)
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    result.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                  sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                  parameters_m=model.count_params()/1e6)
    # Warm up and time single-image forward passes; .numpy() synchronizes GPU.
    image = next(iter(test_ds))[0][:1]
    for _ in range(3):
        model(image, training=False).numpy()
    start = time.perf_counter()
    for _ in range(20):
        model(image, training=False).numpy()
    result['latency_ms'] = (time.perf_counter()-start)*1000/20
    fig, axes = plt.subplots(1,3,figsize=(13,4))
    ConfusionMatrixDisplay.from_predictions(y,pred,display_labels=['Uninfected','Parasitized'],ax=axes[0],colorbar=False)
    RocCurveDisplay.from_predictions(y,scores,ax=axes[1])
    PrecisionRecallDisplay.from_predictions(y,scores,ax=axes[2])
    fig.suptitle(name); fig.tight_layout()
    fig.savefig(f'experiments/{name}_evaluation.png'); plt.show(); plt.close(fig)
    return result

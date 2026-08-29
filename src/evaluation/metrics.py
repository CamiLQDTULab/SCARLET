import numpy as np
from sklearn.metrics import f1_score, recall_score

def tune_threshold_balanced(prob, y_true, min_recall_cancer=0.9):
    best_t = 0.5
    best_score = 0

    for t in np.linspace(0.01, 0.99, 99):
        pred = (prob[:, 1] > t).astype(int)

        recall_cancer = recall_score(y_true, pred, pos_label=1)
        # recall_normal = recall_score(y_true, pred, pos_label=0)

        # Skip if it doesn't meet the minimum recall for cancer
        if recall_cancer < min_recall_cancer:
            continue

        # Use macro F1 for balanced evaluation
        f1 = f1_score(y_true, pred, average='macro')

        if f1 > best_score:
            best_score = f1
            best_t = t

    print(f"Best threshold: {best_t:.2f}")
    print(f"Best macro F1: {best_score:.4f}")

    return best_t

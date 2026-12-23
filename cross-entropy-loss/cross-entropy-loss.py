import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here

    y_true = np.asarray(y_true, dtype = int)
    y_pred = np.asarray(y_pred, dtype = float)

    idx = np.arange(len(y_true))
    true = y_pred[idx, y_true]
    
    loss = -1 * np.log(true)
    return np.mean(loss) 
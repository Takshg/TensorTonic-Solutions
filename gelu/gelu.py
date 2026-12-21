import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    erf_calc = np.vectorize(math.erf)
    return (x/2) * (1 + erf_calc((x/np.sqrt(2))))
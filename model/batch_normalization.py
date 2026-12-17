import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:

        x = np.array(x)
        gamma = np.array(gamma)
        running_mean = np.array(running_mean)
        running_var = np.array(running_var)
        beta = np.array(beta)

        # During training: normalize using batch statistics, then update running stats
        if training:
            mean = np.mean(x, axis=0)
            var = np.var(x, axis=0)
            running_mean = (1 - momentum) * running_mean + momentum * mean
            running_var = (1 - momentum) * running_var + momentum * var

        else:
            mean = running_mean 
            var = running_var 
        
        
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        x_hat = (x - mean) / np.sqrt(var+eps)
        y = gamma * x_hat + beta

        y_round = np.round(y, 4).tolist()
        mean_round = np.round(running_mean, 4).tolist()
        var_round = np.round(running_var, 4).tolist()

        return y_round, mean_round, var_round 

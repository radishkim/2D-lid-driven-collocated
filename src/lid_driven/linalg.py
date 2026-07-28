import numpy as np


def tdma(a, b, c, d):
    """Solve a ghost-ended tridiagonal line with the Thomas algorithm.

    This is the same compact convention used by the staggered reference:
    indices ``1`` through ``n-2`` are solved and end entries remain zero.
    The momentum correction has homogeneous ghost relations, so those zero end
    entries are appropriate after boundary effects are placed in ``b``.
    """
    n = len(d)
    cp = np.zeros(n)
    dp = np.zeros(n)
    x = np.zeros(n)

    cp[1] = c[1] / b[1]
    dp[1] = d[1] / b[1]

    for i in range(2, n - 1):
        denominator = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denominator
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denominator

    x[n - 2] = dp[n - 2]
    for i in range(n - 3, 0, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x

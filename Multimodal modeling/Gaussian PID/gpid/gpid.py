"""Gaussian partial information decomposition (GPID) with finite-sample bias correction.

Steps:
  1. PCA to k components per modality.
  2. Gaussian-copula normalisation of each feature and of the target.
  3. Gaussian mutual information (MI) from covariance log-determinants.
  4. Bias correction of each MI term (Venkatesh et al., 2023; Cai et al., 2015).
  5. Minimum-mutual-information (MMI) PID (Barrett, 2015).
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def pca(x, k):
    """Project the rows of x onto the first k principal components."""
    x = np.asarray(x, dtype=np.float64)
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:k].T


def copula_normalize(x):
    """Rank-transform each column to a standard normal marginal."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    ranks = np.apply_along_axis(rankdata, 0, x)
    return ndtri(ranks / (x.shape[0] + 1))


def gaussian_mi(x, y, ridge=1e-6):
    """Plug-in Gaussian MI I(X; Y) in bits."""
    def logdet(z):
        cov = np.atleast_2d(np.cov(z, rowvar=False)) + ridge * np.eye(z.shape[1])
        return np.linalg.slogdet(cov)[1]
    return 0.5 * (logdet(x) + logdet(y) - logdet(np.hstack([x, y]))) / np.log(2)


def entropy_bias(d, n):
    """b(d) = 1/2 * sum_{j=1..d} log2(1 - j/n)  (Cai et al., 2015)."""
    j = np.arange(1, d + 1)
    return 0.5 * np.sum(np.log2(1 - j / n))


def mi_bias(d1, d2, n):
    """B(d1, d2) = b(d1) + b(d2) - b(d1 + d2)  (Venkatesh et al., 2023)."""
    return entropy_bias(d1, n) + entropy_bias(d2, n) - entropy_bias(d1 + d2, n)


def mmi_pid(i_mri, i_mammo, i_joint):
    """MMI atoms (Barrett, 2015): redundancy, unique MRI, unique mammography, synergy."""
    r = min(i_mri, i_mammo)
    return {
        "redundancy": r,
        "unique_mri": i_mri - r,
        "unique_mammo": i_mammo - r,
        "synergy": i_joint - max(i_mri, i_mammo),
    }


def gpid(x_mri, x_mammo, y, k=30, bias_correction=True):
    """GPID of a target y given MRI and mammography features (one row per patient).

    Returns the three MI terms and the four PID atoms in bits.
    """
    n = len(y)
    a = copula_normalize(pca(x_mri, k))
    b = copula_normalize(pca(x_mammo, k))
    t = copula_normalize(y)

    i_mri = gaussian_mi(a, t)
    i_mammo = gaussian_mi(b, t)
    i_joint = gaussian_mi(np.hstack([a, b]), t)

    if bias_correction:
        i_mri = max(i_mri - mi_bias(k, 1, n), 0.0)
        i_mammo = max(i_mammo - mi_bias(k, 1, n), 0.0)
        i_joint = max(i_joint - mi_bias(2 * k, 1, n), i_mri, i_mammo)

    return {"I_mri": i_mri, "I_mammo": i_mammo, "I_joint": i_joint,
            **mmi_pid(i_mri, i_mammo, i_joint)}

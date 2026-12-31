"""Conformal p-values and Benjamini-Hochberg adjustment (numpy only).

Test of one location u for one gene:  H0: y_u <= c  (c = 0: the gene is not expressed at u).
Calibration units i (same cluster, other half of the folds) score  -yhat_i  if y_i <= c, else +inf.
The test unit scores  -yhat_u.  The p-value is

    ties='conservative' (default):  p = (1 + #{i : score_i <= -yhat_u}) / (n + 1) = (1 + #{null i : yhat_i >= yhat_u}) / (n + 1)
    ties='utopia':                  p = (1 + #{i : score_i <  -yhat_u}) / (n + 1) = (1 + #{null i : yhat_i >  yhat_u}) / (n + 1)

with n = all calibration units of the cluster (null or not). 'conservative' is the usual split-conformal p-value,
valid with ties; 'utopia' reproduces UTOPIA 0.2.0 (utopia.uncertainty.conformal.empirical_pvals, side='left'),
which is smaller when predictions tie.
"""
import numpy as np

TIES = ('conservative', 'utopia')


def conformal_pvals(calib_y, calib_yhat, test_yhat, null=0.0, ties='conservative'):
    """Split-conformal p-values of the test units against H0: y <= null (one calibration set)."""
    if ties not in TIES:
        raise ValueError(f'ties must be one of {TIES}')
    calib_y = np.asarray(calib_y, dtype=float)
    calib_yhat = np.asarray(calib_yhat, dtype=float)
    test_yhat = np.asarray(test_yhat, dtype=float)
    n = len(calib_y)
    null_yhat = np.sort(calib_yhat[calib_y <= null])
    side = 'left' if ties == 'conservative' else 'right'
    count = len(null_yhat) - np.searchsorted(null_yhat, test_yhat, side=side)   # null yhat >= (or >) test yhat
    return (count + 1.0) / (n + 1.0)


def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values of one family, in the original order."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0)
    order = np.argsort(p, kind='mergesort')
    scaled = m * p[order] / np.arange(1, m + 1)
    adj = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def required_calibration(cluster_size, min_units=200, min_share=0.05):
    """UTOPIA's rule: a cluster is calibrated with at least max(200, 5% of the cluster's units) calibration units."""
    return max(int(min_units), int(min_share * cluster_size))


def cluster_pvals(calib_y, calib_yhat, calib_cluster, test_yhat, test_cluster, cluster_sizes, null=0.0,
                  ties='conservative', min_units=200, min_share=0.05):
    """Cluster-conditional (Mondrian) p-values and BH-adjusted p-values within each cluster.

    cluster_sizes: units per cluster label (index = label), used by the minimum-calibration rule.
    Returns p, q (arrays over the test units; 1 in clusters below the minimum) and a list of per-cluster records
    (cluster, n_calib, n_test, required, calibrated).
    """
    calib_cluster = np.asarray(calib_cluster)
    test_cluster = np.asarray(test_cluster)
    p = np.ones(len(test_yhat))
    q = np.ones(len(test_yhat))
    rec = []
    for k in np.unique(test_cluster):
        t = test_cluster == k
        c = calib_cluster == k
        n_c = int(c.sum())
        req = required_calibration(cluster_sizes[k], min_units, min_share)
        ok = n_c > 0 and n_c >= req
        rec.append((int(k), n_c, int(t.sum()), req, ok))
        if not ok:
            continue
        pk = conformal_pvals(np.asarray(calib_y)[c], np.asarray(calib_yhat)[c], np.asarray(test_yhat)[t], null, ties)
        p[t] = pk
        q[t] = bh_adjust(pk)
    return p, q, rec


def confidence(q, q_one=0.01, q_zero=0.5):
    """UTOPIA's display score: log(q) rescaled linearly to 0 at q >= q_zero and 1 at q <= q_one (q = 0.1 -> 0.41).
    A transformation of q, not the probability that a prediction is correct."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.clip(np.log(np.asarray(q, float) / q_zero) / np.log(q_one / q_zero), 0, 1)

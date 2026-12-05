"""Lattice reduction (LLL) cryptanalysis."""
import numpy as np


def lll(basis, delta=0.75):
    basis = [row.copy() for row in basis]
    n = len(basis)
    # Gram-Schmidt
    def gs(i):
        v = basis[i].astype(float).copy()
        for j in range(i):
            mu = np.dot(basis[i], basis[j]) / np.dot(basis[j], basis[j])
            v = v - mu * basis[j]
        return v
    k = 1
    while k < n:
        # size reduction
        for j in range(k - 1, -1, -1):
            mu = round(np.dot(basis[k], basis[j]) / np.dot(basis[j], basis[j]))
            basis[k] = basis[k] - mu * basis[j]
        # swap check
        if np.dot(gs(k), gs(k)) >= (delta - (np.dot(basis[k], basis[k-1]) / np.dot(basis[k-1], basis[k-1]))**2) * np.dot(gs(k-1), gs(k-1)):
            k += 1
        else:
            basis[k], basis[k-1] = basis[k-1].copy(), basis[k].copy()
            k = max(k - 1, 1)
    return np.array(basis)

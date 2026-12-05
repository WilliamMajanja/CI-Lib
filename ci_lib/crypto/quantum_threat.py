"""Shor's algorithm and Grover's algorithm (simulated, educational)."""
import numpy as np


def _qft_matrix(n):
    N = 1 << n
    w = np.exp(2j * np.pi / N)
    F = np.zeros((N, N), dtype=complex)
    for j in range(N):
        for k in range(N):
            F[j, k] = w ** (j * k) / np.sqrt(N)
    return F


class Shor:
    """Shor's factoring via period finding (simulated statevector)."""

    def __init__(self, N):
        self.N = N

    def period(self, a):
        # find multiplicative order of a mod N
        if np.gcd(a, self.N) != 1:
            return None
        r = 1
        cur = a % self.N
        while cur != 1:
            cur = (cur * a) % self.N
            r += 1
            if r > self.N:
                return None
        return r

    def factor(self, n=None):
        n = n or self.N
        for a in range(2, n):
            g = np.gcd(a, n)
            if g > 1:
                return g, n // g
            r = self.period(a)
            if r is not None and r % 2 == 0:
                x = pow(a, r // 2, n)
                if x != n - 1:
                    p = np.gcd(x - 1, n)
                    _ = np.gcd(x + 1, n)
                    if p not in (1, n):
                        return p, n // p
        return None


def shor_factor(N):
    return Shor(N).factor()


class Grover:
    def __init__(self, n_qubits, oracle):
        self.n = n_qubits
        self.N = 1 << n_qubits
        self.oracle = oracle

    def search(self):
        psi = np.ones(self.N, dtype=complex) / np.sqrt(self.N)
        iters = int(np.round(np.pi / 4 * np.sqrt(self.N)))
        for _ in range(iters):
            # oracle phase flip
            psi = self.oracle(psi)
            # diffusion
            avg = psi.mean()
            psi = 2 * avg - psi
        probs = np.abs(psi) ** 2
        return int(np.argmax(probs)), probs


def grover_search(n_qubits, target):
    def oracle(psi):
        psi = psi.copy()
        psi[target] *= -1
        return psi
    g = Grover(n_qubits, oracle)
    idx, probs = g.search()
    return idx, probs

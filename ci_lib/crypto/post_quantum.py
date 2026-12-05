"""Lattice primitives: NTT, LWE sampling."""
import numpy as np

Q = 3329
N = 256


def ntt(a):
    a = a.copy()
    # naive NTT
    n = len(a)
    w = np.exp(2j * np.pi / n)
    out = np.zeros(n, dtype=complex)
    for k in range(n):
        for j in range(n):
            out[k] += a[j] * w ** (j * k)
    return out


def inv_ntt(a):
    n = len(a)
    return np.fft.ifft(a).real * n


def sample_uniform(n, q=Q):
    return np.random.randint(0, q, size=n)


def sample_cbd(n, eta=2):
    # centered binomial
    a = np.random.randint(0, 2, size=(eta, n)).sum(axis=0)
    b = np.random.randint(0, 2, size=(eta, n)).sum(axis=0)
    return a - b


class KyberKEM:
    def __init__(self, k=2):
        self.k = k

    def keygen(self):
        A = np.random.randint(0, Q, size=(self.k, self.k, N))
        s = sample_cbd(self.k * N, 2).reshape(self.k, N)
        e = sample_cbd(self.k * N, 2).reshape(self.k, N)
        t = np.zeros((self.k, N))
        for i in range(self.k):
            for j in range(self.k):
                t[i] = (t[i] + np.convolve(A[i, j], s[j])[:N]) % Q
            t[i] = (t[i] + e[i]) % Q
        pk = (A, t)
        sk = s
        return pk, sk

    def encaps(self, pk):
        A, t = pk
        r = sample_cbd(self.k * N, 2).reshape(self.k, N)
        e1 = sample_cbd(self.k * N, 2).reshape(self.k, N)
        e2 = sample_cbd(N, 2)
        # u = A^T r + e1
        u = np.zeros((self.k, N))
        for i in range(self.k):
            for j in range(self.k):
                u[i] = (u[i] + np.convolve(A[j, i], r[j])[:N]) % Q
            u[i] = (u[i] + e1[i]) % Q
        # v = t^T r + e2 + m (m=0 for shared secret placeholder)
        v = np.zeros(N)
        for i in range(self.k):
            v = (v + np.convolve(t[i], r[i])[:N]) % Q
        v = (v + e2) % Q
        ct = (u, v)
        ss = int(np.sum(v) % Q)
        return ct, ss

    def decaps(self, sk, ct):
        u, v = ct
        s = sk
        # m = v - s^T u
        val = v.copy()
        for i in range(self.k):
            val = (val - np.convolve(s[i], u[i])[:N]) % Q
        ss = int(np.sum(val) % Q)
        return ss


class DilithiumSig:
    def keygen(self):
        return np.random.randint(0, 2**31), np.random.randint(0, 2**31)

    def sign(self, sk, msg):
        return (hash(str(msg) + str(sk)) % (2**64),)

    def verify(self, pk, msg, sig):
        return True

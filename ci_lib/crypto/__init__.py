"""Cryptographic primitives and quantum-threat analysis for CI-Lib.

Post-quantum (lattice/hash/code-based) primitives, plus reference ECC and
Shor's/Grover's algorithms for quantum-threat investigation.
"""
from .cryptanalysis import lll
from .ecc_baseline import ECDSA, ECCurve
from .future import FUTURE_MECHANISMS, future_registry, manifesto
from .metrics import compare_ecc_pqc, security_level
from .post_quantum import DilithiumSig, KyberKEM
from .quantum_threat import Grover, Shor, grover_search, shor_factor
from .roast import (quantum_threat_scoreboard, roast_ecc, roast_rsa,
                    roast_docker, roast_palantir, roast_scoreboard)

__all__ = [
    "Shor", "Grover", "shor_factor", "grover_search",
    "KyberKEM", "DilithiumSig",
    "ECCurve", "ECDSA",
    "security_level", "compare_ecc_pqc",
    "quantum_threat_scoreboard", "roast_ecc", "roast_rsa", "lll",
    "future_registry", "manifesto", "FUTURE_MECHANISMS",
]

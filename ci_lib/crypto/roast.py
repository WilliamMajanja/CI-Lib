"""Roast non-PQC crypto + quantum threat scoreboard."""
from .metrics import compare_ecc_pqc


def roast_rsa():
    return ("RSA: Shor's algorithm factors n in polynomial time on a quantum "
            "computer. Your 2048-bit key is a suggestion, not a wall.")


def roast_ecc():
    return ("ECC: Shor solves ECDLP in polynomial time too. Cute curve, "
            "zero quantum resistance. Harvest-now-decrypt-later says hi.")


def quantum_threat_scoreboard():
    rows = compare_ecc_pqc()
    out = ["=== Quantum Threat Scoreboard ==="]
    for r in rows:
        tag = "QUANTUM-SAFE" if r["quantum_resistant"] else "BROKEN BY SHOR"
        out.append(f"{r['name']:16s} sec={r['security_bits']:3d}b  {tag}")
    out.append(roast_rsa())
    out.append(roast_ecc())
    return "\n".join(out)

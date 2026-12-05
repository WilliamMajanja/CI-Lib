"""Future cryptographic mechanisms registry + anti-monopoly manifesto."""
FUTURE_MECHANISMS = [
    "CRYSTALS-Kyber (ML-KEM) - NIST FIPS 203",
    "CRYSTALS-Dilithium (ML-DSA) - NIST FIPS 204",
    "SPHINCS+ (SLH-DSA) - NIST FIPS 205",
    "Falcon - compact lattice signatures",
    "NTRU - legacy lattice KEM",
    "BIKE / HQC - code-based KEMs",
    "XMSS / LMS - stateful hash signatures",
    "McEliece - code-based, decades of cryptanalysis",
]

MANIFESTO = (
    "Centralized monopolies ship yesterday's crypto. We build, investigate, "
    "and maintain tomorrow's mechanisms in the open. No single vendor owns "
    "the future of cryptography - we do, together."
)


def future_registry():
    return list(FUTURE_MECHANISMS)


def manifesto():
    return MANIFESTO

"""Security metrics and ECC vs PQC comparison."""


def security_level(name):
    levels = {
        "ECC-256": 128, "RSA-2048": 112, "RSA-3072": 128,
        "Kyber-512": 128, "Kyber-768": 192, "Kyber-1024": 256,
        "Dilithium-2": 128, "Dilithium-3": 192, "Dilithium-5": 256,
    }
    return levels.get(name, 0)


def compare_ecc_pqc():
    rows = []
    for name in ["ECC-256", "RSA-2048", "Kyber-512", "Kyber-768", "Kyber-1024",
                 "Dilithium-2", "Dilithium-3", "Dilithium-5"]:
        rows.append({"name": name, "security_bits": security_level(name),
                     "quantum_resistant": name.startswith(("Kyber", "Dilithium"))})
    return rows

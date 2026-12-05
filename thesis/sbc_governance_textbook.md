# Localised Governance Computing on Single-Board Computers
## A Textbook for the Raspberry Pi Community

**Author:** William Mwabali Majanja
**Edition:** 1.0
**License:** CC BY-SA 4.0

---

## Preface

This textbook teaches communities how to assemble, configure, and run localised governance computing on single-board computers (SBCs) such as the Raspberry Pi, instead of relying on expensive, imported "e-garbage" infrastructure. It is written for the Raspberry Pi community, grassroots technologists, and indigenous/underserved communities seeking digital sovereignty.

## 1. Why SBC Governance Computing

- Avoid e-waste and planned obsolescence of proprietary hardware.
- Keep data local and under community control.
- Low cost: $15–$80 per node.
- Offline-first: works without reliable internet.

## 2. Hardware Assembly

- Raspberry Pi 4/5 or Orange Pi / RISC-V boards
- MicroSD (32GB+), power supply, case, heatsink
- Optional: mesh radio (LoRa), UPS, solar panel
- Assembly steps and safety

## 3. Operating System Setup

- Raspberry Pi OS Lite (64-bit)
- Headless SSH setup
- Static IP / mDNS
- Security hardening (SSH keys, firewall, fail2ban)

## 4. Local Governance Stack

- Lightweight web server (nginx / FastAPI)
- Local database (SQLite / PostgreSQL)
- Identity: self-hosted auth (no cloud)
- Mesh networking (batman-adv, Yggdrasil)

## 5. Post-Quantum Cryptography on SBC

- Kyber (ML-KEM) key exchange via CI-Lib
- Dilithium signatures for document signing
- Offline verification
- Key rotation and backup

## 6. Applications

- Community land registry
- Local voting / consensus tools
- Health records (offline-first)
- Indigenous language preservation models
- Conservation monitoring (anti-greenwashing data collection)

## 7. Maintenance & Sustainability

- E-waste reduction and repair
- Community technician training
- Solar power and UPS
- Backup and disaster recovery

## 8. Case Studies

- Kenya: SBC computer labs
- Brazil: community mesh networks
- India: offline health records

## Appendix A: Parts List & Costs
## Appendix B: Troubleshooting
## Appendix C: Further Reading

---

*Published by the CI-Lib / Raspberry Pi community initiative.*
EOF
"""PQC migration planner."""
class PqcMigrationPlan:
    def __init__(self, current, target):
        self.current = current
        self.target = target

    def steps(self):
        return [
            f"Inventory {self.current} keys",
            f"Generate {self.target} keys",
            "Dual-sign transition period",
            "Deprecate legacy",
        ]

    def risk_score(self):
        return {"current": self.current, "target": self.target,
                "risk": "high" if ("RSA" in self.current or "ECC" in self.current) else "low"}

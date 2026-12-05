"""Detection rule helpers."""
def sigma_rule(title, detection):
    return {"title": title, "logsource": {"product": "generic"}, "detection": detection}

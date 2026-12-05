"""Authorized vulnerability scanner (own assets only)."""
import socket


class AuthorizedScanner:
    def __init__(self, allowed_targets):
        self.allowed = set(allowed_targets)

    def scan_port(self, host, port):
        if host not in self.allowed:
            raise PermissionError(f"host {host} not in allowed list")
        try:
            s = socket.socket()
            s.settimeout(1)
            s.connect((host, port))
            s.close()
            return True
        except Exception:
            return False

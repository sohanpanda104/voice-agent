"""Phone access over your Wi-Fi: HTTPS (phones only allow the mic on HTTPS) plus an access code.

The laptop itself keeps plain http://127.0.0.1 with no code. Anything else must log in.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import ipaddress
import socket

from astrix.config import settings

COOKIE = "astrix_access"
_LOCAL = {"127.0.0.1", "::1", "localhost"}


def lan_ip() -> str:
    """This laptop's address on the local network (no packet is actually sent)."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def is_local(host: str | None) -> bool:
    return (host or "") in _LOCAL


def token(code: str) -> str:
    return hmac.new(code.encode(), b"astrix-lan-access", hashlib.sha256).hexdigest()


def valid_cookie(value: str | None) -> bool:
    return bool(settings.access_code) and bool(value) and hmac.compare_digest(value, token(settings.access_code))


def check_code(code: str) -> bool:
    return bool(settings.access_code) and hmac.compare_digest(code.strip(), settings.access_code)


def ensure_certificate() -> tuple[str, str]:
    """A self-signed certificate for this laptop's LAN address, made once and reused."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    folder = settings.memory_path.parent / "certs"
    cert_path, key_path = folder / "astrix-lan.crt", folder / "astrix-lan.key"
    ip = lan_ip()
    if cert_path.exists() and key_path.exists():
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        still_valid = cert.not_valid_after_utc > dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=7)
        if still_valid and ipaddress.ip_address(ip) in names.get_values_for_type(x509.IPAddress):
            return str(cert_path), str(key_path)
    folder.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Astrix on this laptop")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject).issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address(ip)),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


LOGIN_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Astrix · access code</title>
<style>body{font:16px system-ui,sans-serif;background:#0f1014;color:#ececf1;display:grid;place-items:center;min-height:100vh;margin:0}
form{background:#17181e;border:1px solid #2a2c36;border-radius:16px;padding:1.6rem;width:min(340px,88vw)}
h1{font-size:1.2rem;margin:0 0 .4rem}p{color:#9a9ba8;font-size:.9rem;margin:0 0 1rem}
input{width:100%;box-sizing:border-box;font:inherit;padding:.6rem .8rem;border-radius:10px;border:1px solid #2a2c36;background:#1e2028;color:inherit}
button{margin-top:.8rem;width:100%;font:inherit;font-weight:600;padding:.6rem;border:0;border-radius:999px;background:#8b7cff;color:#fff}
.err{color:#ff6b6b}</style></head><body><form method="post" action="/api/login">
<h1>Astrix</h1><p>Enter the access code set in .env.astrix on the laptop.</p>
<input name="code" type="password" autocomplete="current-password" required autofocus>
<button type="submit">Open</button>{error}</form></body></html>"""

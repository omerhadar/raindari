"""Start the rain nowcast web app.

    python run.py                       this computer only: http://localhost:8000 (no invite needed)
    python run.py --lan                 your network:  https://<lan-ip>:8443   (invite needed)
    python run.py --public              the internet:  https://<public-ip>:8443  (invite needed)
                                        (--port N, or "public_port" in secrets/settings.json)

    python run.py --set-domain NAME.duckdns.org   use a DuckDNS name (token in secrets/duckdns.ini)
    python run.py --get-cert                      get a free Let's Encrypt certificate for it
    (with a domain + certificate, --public uses them: no browser warning; renewal is automatic)

    python run.py --new-key             create the shared access link (shown once);
                                        running it again replaces the key: old links stop working
    python run.py --key-info            when the current key was created

Without a domain, network modes use a self-signed certificate (browsers only allow
location access on secure pages), so each device shows a one-time "not secure" warning.
"""
import argparse
import datetime as dt
import ipaddress
import json
import logging
import logging.handlers
import pathlib
import socket
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent
CERT_DIR = ROOT / ".cache" / "cert"
LOG_DIR = ROOT / "logs"
SETTINGS = ROOT / "secrets" / "settings.json"
DEFAULT_PUBLIC_PORT = 8443
DUCKDNS_INI = ROOT / "secrets" / "duckdns.ini"
LE_DIR = ROOT / ".cache" / "le"
CERTBOT = [str(ROOT / ".certbot-venv" / "Scripts" / "python.exe"), str(ROOT / "tools" / "certbot_user.py")]
CERTBOT_DIRS = ["--config-dir", str(LE_DIR / "cfg"), "--work-dir", str(LE_DIR / "work"),
                "--logs-dir", str(LE_DIR / "logs")]


def settings() -> dict:
    return json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}


def save_settings(**kw):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps({**settings(), **kw}, indent=2))


LE_OUT = ROOT / "secrets" / "le"  # our key + issued certificate (no certbot "live" symlinks)
RENEW_DAYS = 30


def le_cert(domain: str) -> tuple[str, str] | None:
    cert, key = LE_OUT / f"{domain}.fullchain.pem", LE_OUT / f"{domain}.key.pem"
    return (str(cert), str(key)) if cert.exists() and key.exists() else None


def cert_days_left(path: str) -> float:
    from cryptography import x509
    c = x509.load_pem_x509_certificate(pathlib.Path(path).read_bytes())
    return (c.not_valid_after_utc - dt.datetime.now(dt.timezone.utc)).total_seconds() / 86400


def duckdns_token() -> str | None:
    if not DUCKDNS_INI.exists():
        return None
    for line in DUCKDNS_INI.read_text(encoding="utf-8-sig").splitlines():
        k, _, v = line.partition("=")
        if k.strip() == "dns_duckdns_token" and v.strip():
            return v.strip()
    return None


def get_cert(domain: str) -> bool:
    """Get a Let's Encrypt certificate using a key and CSR we make ourselves.

    With --csr certbot only proves ownership (DuckDNS TXT record) and writes the
    certificate files; it keeps no "live" folder of symlinks, which normal Windows
    users can't create.
    """
    import shutil
    import tempfile
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    LE_OUT.mkdir(parents=True, exist_ok=True)
    key_file = LE_OUT / f"{domain}.key.pem"
    key = ec.generate_private_key(ec.SECP256R1())  # fresh key on every issue/renewal
    csr = (x509.CertificateSigningRequestBuilder()
           .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, domain)]))
           .add_extension(x509.SubjectAlternativeName([x509.DNSName(domain)]), critical=False)
           .sign(key, hashes.SHA256()))
    with tempfile.TemporaryDirectory(dir=LE_DIR.parent) as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "req.csr").write_bytes(csr.public_bytes(serialization.Encoding.PEM))
        cmd = CERTBOT + ["certonly", "--non-interactive", "--agree-tos", "--register-unsafely-without-email",
                         "--authenticator", "dns-duckdns", "--dns-duckdns-credentials", str(DUCKDNS_INI),
                         "--dns-duckdns-propagation-seconds", "60", "-d", domain, "--csr", str(tmp / "req.csr"),
                         "--cert-path", str(tmp / "cert.pem"), "--fullchain-path", str(tmp / "fullchain.pem"),
                         "--chain-path", str(tmp / "chain.pem")] + CERTBOT_DIRS
        if subprocess.run(cmd).returncode != 0 or not (tmp / "fullchain.pem").exists():
            return False
        # write the key first, then the certificate, so a running server never pairs a new cert with an old key
        key_file.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
        shutil.copyfile(tmp / "fullchain.pem", LE_OUT / f"{domain}.fullchain.pem")
    return True


def keep_domain_fresh(domain: str, ssl_ctx_getter):
    """Every 6 h: point DuckDNS at our current IP, and renew the certificate when it has
    under 30 days left (Let's Encrypt certificates last 90), loading it into the running server."""
    import httpx
    log = logging.getLogger("rain-nowcast")
    sub = domain.split(".")[0]
    while True:
        token = duckdns_token()
        if token:
            try:
                r = httpx.get("https://www.duckdns.org/update", params={"domains": sub, "token": token}, timeout=20)
                log.info("duckdns update: %s", r.text.strip()[:10])
            except Exception as e:
                log.warning("duckdns update failed: %s", e)
        paths = le_cert(domain)
        if paths and cert_days_left(paths[0]) < RENEW_DAYS:
            if get_cert(domain) and ssl_ctx_getter():
                ssl_ctx_getter().load_cert_chain(*le_cert(domain))  # new connections get the renewed cert
                log.info("certificate renewed and reloaded")
            else:
                log.warning("certificate renewal failed (see .cache/le/logs); will retry in 6 h")
        time.sleep(6 * 3600)


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the outward interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def public_ip() -> str | None:
    import httpx
    try:
        ip = httpx.get("https://api.ipify.org", timeout=10).text.strip()
        ipaddress.ip_address(ip)
        return ip
    except Exception:
        return None


def self_signed_cert(ips: list[str]) -> tuple[str, str]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    tag = "_".join(sorted(ips))
    cert_file, key_file = CERT_DIR / f"{tag}.crt", CERT_DIR / f"{tag}.key"
    if cert_file.exists() and key_file.exists():
        return str(cert_file), str(key_file)
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "rain-nowcast")])
    now = dt.datetime.now(dt.timezone.utc)
    sans = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in {*ips, "127.0.0.1"}]
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=397))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    key_file.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                           serialization.NoEncryption()))
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_file), str(key_file)


def setup_logging():
    LOG_DIR.mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("rain-nowcast")
    log.setLevel(logging.INFO)
    fh = logging.handlers.RotatingFileHandler(LOG_DIR / "server.log", maxBytes=5_000_000, backupCount=3,
                                              encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


def clean_cache_forever(max_age_h: float = 6):
    """Radar frames are only needed for ~2 hours; delete old ones so the disk doesn't fill."""
    while True:
        cutoff = time.time() - max_age_h * 3600
        for sub in ("radar", "ims"):
            d = ROOT / ".cache" / sub
            if not d.exists():
                continue
            for f in d.rglob("*.png"):
                try:
                    if f.stat().st_mtime < cutoff:
                        f.unlink()
                except OSError:
                    pass
            for sd in sorted(d.rglob("*"), reverse=True):
                if sd.is_dir():
                    try:
                        sd.rmdir()  # only removes empty folders
                    except OSError:
                        pass
        time.sleep(3600)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--lan", action="store_true", help="serve HTTPS to the local network")
    mode.add_argument("--public", action="store_true", help="serve HTTPS to the internet")
    mode.add_argument("--new-key", action="store_true", help="create/replace the shared access key")
    mode.add_argument("--key-info", action="store_true")
    mode.add_argument("--set-domain", metavar="NAME.duckdns.org")
    mode.add_argument("--get-cert", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--public-ip", help="address visitors use (default: looked up automatically)")
    a = ap.parse_args()

    domain = settings().get("domain")
    if a.set_domain:
        d = a.set_domain.strip().lower()
        if not d.endswith(".duckdns.org") or d.count(".") != 2:
            print("expected a name like myrain.duckdns.org")
            sys.exit(1)
        save_settings(domain=d)
        print(f"domain set to {d}; next: python run.py --get-cert")
        return
    if a.get_cert:
        if not domain:
            print("set a domain first: python run.py --set-domain NAME.duckdns.org")
            sys.exit(1)
        if not duckdns_token():
            print(f"put your DuckDNS token in {DUCKDNS_INI} as: dns_duckdns_token=<token>")
            sys.exit(1)
        ok = get_cert(domain)
        print("certificate ready" if ok else "certificate request failed (see .cache/le/logs)")
        sys.exit(0 if ok else 1)

    from nowcast.security import KeyStore
    keys = KeyStore()
    if a.new_key:
        replacing = bool(keys.info())
        key = keys.new_key()
        host = (domain if domain and le_cert(domain) else None) or a.public_ip or public_ip() or "<your-public-ip>"
        port = a.port or settings().get("public_port", DEFAULT_PUBLIC_PORT)
        if replacing:
            print("Old key replaced: previous links and saved logins stop working now.")
        print("Shared access link (shown once, send it privately):")
        print(f"  https://{host}:{port}/?key={key}")
        return
    if a.key_info:
        info = keys.info()
        print(f"key created {info['created']}" if info else "no key yet (python run.py --new-key)")
        return

    import uvicorn
    from nowcast.server import create_app

    setup_logging()
    threading.Thread(target=clean_cache_forever, daemon=True).start()
    common = dict(access_log=False, server_header=False, date_header=False,
                  limit_concurrency=100, timeout_keep_alive=5, log_level="warning")

    if not (a.lan or a.public):
        uvicorn.run(create_app(require_keys=False, secure_cookie=False), host="127.0.0.1", port=a.port or 8000,
                    **common)
        return

    if not keys.info():
        print("No access key yet. Create one first:  python run.py --new-key")
        sys.exit(1)
    ips = [lan_ip()]
    port = a.port or (settings().get("public_port", DEFAULT_PUBLIC_PORT) if a.public else 8443)
    real = le_cert(domain) if (a.public and domain) else None
    if a.public:
        pub = a.public_ip or public_ip()
        if not pub:
            print("Could not look up the public IP; pass it with --public-ip")
            sys.exit(1)
        ips.append(pub)
        where = f"https://{domain}:{port}" if real else f"https://{pub}:{port}"
        print(f"\n  Internet: {where}   (router must forward TCP {port} to {ips[0]})")
        if domain and not real:
            print(f"  No certificate for {domain} yet (python run.py --get-cert); using a self-signed one.")
    print(f"  Same Wi-Fi: https://{ips[0]}:{port}" + ("  (certificate warning: the name only fits the domain)" if real else ""))
    print("  Visitors need the access link (python run.py --new-key). Log: logs/server.log\n")
    cert, key = real or self_signed_cert(ips)
    config = uvicorn.Config(create_app(require_keys=True), host="0.0.0.0", port=port, ssl_certfile=cert,
                            ssl_keyfile=key, **common)
    server = uvicorn.Server(config)
    if real:
        threading.Thread(target=keep_domain_fresh, args=(domain, lambda: getattr(config, "ssl", None)),
                         daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()

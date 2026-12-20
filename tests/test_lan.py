import ipaddress
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from astrix import lan
from astrix import server


class FakeSettings:
    def __init__(self, folder, code="tiger-123"):
        self.access_code = code
        self.memory_path = Path(folder) / "memory.json"


class LanAccessTests(unittest.TestCase):
    def setUp(self):
        self.patch = patch.object(lan, "settings", FakeSettings(tempfile.mkdtemp()))
        self.patch.start()
        self.addCleanup(self.patch.stop)
        # TestClient's requests come from "testclient", i.e. not from this laptop.
        self.client = TestClient(server.app, base_url="https://phone.local")

    def test_remote_requests_need_the_code(self):
        self.assertEqual(self.client.get("/api/info").status_code, 401)
        page = self.client.get("/", follow_redirects=False)
        self.assertEqual((page.status_code, page.headers["location"]), (303, "/login"))
        self.assertIn("access code", self.client.get("/login").text)

    def test_wrong_then_right_code(self):
        real_sleep = server.asyncio.sleep
        with patch.object(server.asyncio, "sleep", new=lambda *_: real_sleep(0)):
            bad = self.client.post("/api/login", data={"code": "nope"}, follow_redirects=False)
        self.assertEqual(bad.status_code, 401)
        with patch.object(server, "settings", type("S", (), {"access_code": "tiger-123"})()):
            good = self.client.post("/api/login", data={"code": "tiger-123"}, follow_redirects=False)
        self.assertEqual(good.status_code, 303)
        self.assertIn(lan.COOKIE, good.cookies)
        self.assertEqual(self.client.get("/", follow_redirects=False).status_code, 200)

    def test_laptop_itself_needs_no_code(self):
        self.assertTrue(lan.is_local("127.0.0.1"))
        self.assertFalse(lan.is_local("192.168.1.20"))

    def test_no_code_means_nobody_gets_in(self):
        with patch.object(lan, "settings", FakeSettings(tempfile.mkdtemp(), code="")):
            self.assertFalse(lan.check_code(""))
            self.assertFalse(lan.valid_cookie(lan.token("")))

    def test_certificate_covers_lan_address_and_is_reused(self):
        from cryptography import x509

        cert, key = lan.ensure_certificate()
        loaded = x509.load_pem_x509_certificate(Path(cert).read_bytes())
        names = loaded.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        self.assertIn(ipaddress.ip_address(lan.lan_ip()), names.get_values_for_type(x509.IPAddress))
        mtime = Path(cert).stat().st_mtime
        lan.ensure_certificate()
        self.assertEqual(Path(cert).stat().st_mtime, mtime)


if __name__ == "__main__":
    unittest.main()

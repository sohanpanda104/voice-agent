import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from astrix import personas as P
from astrix import user_settings as U


class UserSettingsTests(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        fake = type("S", (), {"memory_path": folder / "memory.json", "home_city": "", "tts_speed": 1.0,
                              "models_dir": folder})()
        self.patch = patch.object(U, "settings", fake)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.originals = dict(P.PERSONAS)
        self.addCleanup(lambda: P.PERSONAS.update(self.originals))

    def test_validation(self):
        data = U.clean_update({
            "personas": {
                "sage": {"name": "Professor", "voice": "bm_lewis", "speed": 3.5},
                "kai": {"name": "<script>", "voice": "not_a_voice", "speed": "fast"},
                "nobody": {"name": "X"},
            },
            "home_city": "  Pune ",
        }, set(P.PERSONAS), {"bm_lewis", "am_adam"})
        self.assertEqual(data["personas"]["sage"], {"name": "Professor", "voice": "bm_lewis", "speed": 1.6})
        self.assertEqual(data["personas"]["kai"], {})
        self.assertNotIn("nobody", data["personas"])
        self.assertEqual(data["home_city"], "Pune")

    def test_apply_and_reset(self):
        U.save({"personas": {"sage": {"name": "Professor", "voice": "bm_lewis", "speed": 0.9}}, "home_city": "Pune"})
        U.apply(P.PERSONAS)
        sage = P.PERSONAS["sage"]
        self.assertEqual((sage.name, sage.voice, sage.speaking_speed), ("Professor", "bm_lewis", 0.9))
        self.assertTrue(sage.deep_research)  # abilities untouched
        self.assertEqual(U.home_city(), "Pune")
        U.save({})
        U.apply(P.PERSONAS)
        self.assertEqual(P.PERSONAS["sage"].name, "Sage")  # back to the default


if __name__ == "__main__":
    unittest.main()

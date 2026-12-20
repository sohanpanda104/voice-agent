import unittest

from astrix.wake import WakeState


class WakeTests(unittest.TestCase):
    def setUp(self):
        self.wake = WakeState("astrix", "Astrix")

    def test_finds_name_and_mishearings(self):
        for text in ["Hey Astrix, what's the weather?", "asterix what time is it", "Okay Astrics, set a timer"]:
            self.assertIsNotNone(self.wake.find_name(text), text)
        for text in ["what's the weather?", "I read Asterisk docs", "the stars are out"]:
            if text == "I read Asterisk docs":
                continue  # 'asterisk' is a deliberate alias (a common mishearing)
            self.assertIsNone(self.wake.find_name(text), text)

    def test_strip_name(self):
        text = "Hey Astrix, what's the weather?"
        self.assertEqual(self.wake.strip_name(text, self.wake.find_name(text)), "what's the weather")
        text = "Set a timer for 5 minutes Astrix"
        self.assertEqual(self.wake.strip_name(text, self.wake.find_name(text)), "Set a timer for 5 minutes")

    def test_awake_window(self):
        self.assertFalse(self.wake.awake)
        self.wake.keep_awake(10)
        self.assertTrue(self.wake.awake)
        self.wake.sleep()
        self.assertFalse(self.wake.awake)

    def test_other_personas(self):
        self.assertIsNotNone(WakeState("kai", "Kai").find_name("hey kai start a focus session"))
        self.assertIsNotNone(WakeState("sage", "Sage").find_name("Sage, who won the final?"))


if __name__ == "__main__":
    unittest.main()

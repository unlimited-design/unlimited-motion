from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from motion.speaker_rig import compute_speech_drive, portrait_speech_drive, portrait_timeline_drive


class PortraitSpeechTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.wav = Path(folder.name) / "test.wav"
        self.words = [{"start": .2, "end": .7}]

    def write(self, freq=400, channels=1, silence=False):
        t = np.arange(24000) / 24000
        signal = np.sin(2 * np.pi * freq * t) * (0 if silence else 12000)
        signal[(t >= .4) & (t < .5)] = 0
        with wave.open(str(self.wav), "wb") as f:
            f.setparams((channels, 2, 24000, 0, "NONE", ""))
            f.writeframes(np.repeat(signal.astype("<i2"), channels).tobytes())

    def test_timing_and_pause(self):
        self.write()
        drive = portrait_speech_drive(self.wav, self.words, 12)
        self.assertEqual(len(drive), 360)
        self.assertTrue(all(0 <= value <= 1 for frame in drive for value in frame.values()))
        for i in (0, 2, 13, 24, 359):
            self.assertEqual(drive[i]["open"], 0)
            self.assertEqual(drive[i]["round"], 0)
        self.assertGreater(drive[9]["open"], .8)
        self.assertGreater(drive[18]["accent"], .4)
        self.assertEqual(drive[359]["accent"], 0)
        legacy = compute_speech_drive(self.wav, self.words, 1, fps=30)
        self.assertEqual(legacy[13], {"o": 0, "w": 1})
        self.assertAlmostEqual(legacy[9]["o"], 1, delta=.01)

    def test_long_film_uses_global_audio_clock(self):
        t = np.arange(24_000 * 16) / 24_000
        with wave.open(str(self.wav), "wb") as f:
            f.setparams((1, 2, 24000, 0, "NONE", ""))
            f.writeframes((11000*np.sin(2*np.pi*450*t)).astype("<i2").tobytes())
        shots = [dict(start_s=0, duration=12.113, words=[dict(start=0, end=.8)]),
                 dict(start_s=12.113, duration=3.887, words=self.words)]
        for fps in (24, 30):
            drive = portrait_timeline_drive(self.wav, shots, 16, fps=fps)
            self.assertEqual(len(drive), 16*fps)
            self.assertGreater(drive[0]["open"], .4)
            self.assertEqual(drive[12*fps]["open"], 0)
            self.assertGreater(drive[round(12.5*fps)]["open"], .7)
            self.assertEqual(drive[14*fps]["open"], 0)
        for invalid in [dict(words=[]), dict(start_s=8), dict(words=[dict(start=4, end=5)])]:
            with self.assertRaises(ValueError):
                portrait_timeline_drive(self.wav, [shots[0], dict(shots[1], **invalid)], 16, fps=24)

    def test_shape_depends_on_the_audio_spectrum(self):
        def sample(freq):
            self.write(freq)
            return portrait_speech_drive(self.wav, self.words, 1)[8]
        low, high, hiss = map(sample, [400, 1800, 4700])
        self.assertGreater(low["round"], high["round"])
        self.assertLess(hiss["open"], high["open"])

    def test_no_silent_success(self):
        self.write()
        for words, duration in [([], 1), (self.words, .9), ([{"start": 1.2, "end": 1.4}], 2)]:
            with self.assertRaises(ValueError):
                portrait_speech_drive(self.wav, words, duration)
        for params in [{"channels": 2}, {"silence": True}]:
            self.write(**params)
            with self.assertRaises(ValueError):
                portrait_speech_drive(self.wav, self.words, 1)

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import web


class VideoDeleteTest(unittest.TestCase):
    def test_move_restore(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(web, 'RUNS_ROOT', Path(tmp).resolve()):
            folder = web.RUNS_ROOT / 'sample'
            folder.mkdir()
            video = folder / 'film.mp4'
            video.write_bytes(b'test')
            (folder / 'evidence.json').write_text('{}')
            url = web._scan_runs()[0]['mp4_url']
            for invalid in ['/media/sample/../sample/film.mp4', '/media/sample/evidence.json']:
                with self.assertRaises(ValueError):
                    web._move_video(invalid)
            web._move_video(url)
            self.assertEqual(web._scan_runs(), [])
            self.assertIsNone(web._visible_video(dict(mp4_url=url))['mp4_url'])
            web._move_video(url, True)
            self.assertEqual(video.read_bytes(), b'test')
            self.assertEqual(len(web._scan_runs()), 1)

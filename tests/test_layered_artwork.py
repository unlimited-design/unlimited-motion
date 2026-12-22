"""Local-only SVG fragments for layered rigging."""
import unittest

from studio.layered_rig import validate_art


class LayeredArtworkTest(unittest.TestCase):
    def test_only_local_graphics(self):
        validate_art("<g><path d='M0 0L5 5' fill='url(#gold)'/></g>")
        for s in [
            "<image href='x'/>",
            "<path fill='url(file:///x)'/>",
            "<g onload='go()'/>",
            "<script/>",
            "<!DOCTYPE x>",
            "",
        ]:
            with self.assertRaises(ValueError):
                validate_art(s)

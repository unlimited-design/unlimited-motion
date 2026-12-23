import unittest
from motion.svg_motion_ai import _attach_animal_details


class FaceBinding(unittest.TestCase):
    def test_tilted_eyes_and_muzzle(self):
        plan = {"part_rig": {"slots": {"head_part": ["head"], "eyes": ["eyes"]}}}
        svg = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <g id="head"/><g id="muzzle"/><g id="eyes">
            <path d="M10 10 L30 30 Z"/><ellipse cx="20" cy="20" rx="2" ry="2"/>
            <path d="M60 30 L80 50 Z"/><ellipse cx="70" cy="40" rx="2" ry="2"/>
            </g></svg>"""
        _, result = _attach_animal_details(svg, plan)
        rig = result["part_rig"]
        self.assertEqual(rig["slots"]["head_part"], ["head", "muzzle", "eyes"])
        self.assertEqual(rig["blink_centers"], {"blink-left": [20, 20], "blink-right": [70, 40]})
        self.assertEqual(rig["blink_outline"]["blink-left"], "M10 10 L30 30 Z")
        self.assertEqual(plan["part_rig"]["slots"]["head_part"], ["head"])

    def test_prebound_whiskers_and_nested_fur(self):
        plan = {"part_rig": {"slots": {"head_part": ["head", "whiskers"]},
                             "pivots": {"head": [50, 50]}}}
        svg = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
          <g id="head"/><g id="whiskers"/><g id="fur-details"><g>
          <path d="M10 10 L20 20"/><path d="M10 80 L20 90"/></g></g></svg>"""
        _, result = _attach_animal_details(svg, plan)
        slots = result["part_rig"]["slots"]
        self.assertEqual(slots["head_part"], ["head", "whiskers", "bound-fur-1-0"])
        self.assertEqual(slots["torso"], ["bound-fur-1-1"])

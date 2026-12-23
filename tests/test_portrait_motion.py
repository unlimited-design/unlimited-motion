import unittest

from motion.svg_motion_ai import summarize_svg_for_director, validate_motion_plan
from motion.svg_portrait import framing, stage_portrait

SVG = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 120">
<defs><clipPath id="crop"><rect width="100" height="120"/></clipPath></defs>
<g id="portrait" clip-path="url(#crop)"><g transform="translate(5 0)">
<g id="hair-back"><path d="M12 100 L23 10 L64 10 L81 100Z"/></g>
<g id="clothing"><path d="M0 120 V100 L45 64 L90 100 V120Z"/></g>
<g id="face"><ellipse cx="45" cy="48" rx="23" ry="31" fill="#efa"/></g>
<g id="eyes"><circle cx="37" cy="49" r="3"/><circle cx="54" cy="49" r="3"/></g>
</g></g></svg>"""


class PortraitTests(unittest.TestCase):
    def test_nested_semantic_groups_in_world_space(self):
        s = summarize_svg_for_director(SVG)
        self.assertEqual([item["id"] for item in s["layers"]], ["hair-back", "clothing", "face", "eyes"])
        self.assertAlmostEqual(s["layers"][2]["center"][0], 50, delta=.4)
        self.assertIn("hair_back", s["available_parts"])
        self.assertIn("eyes", s["part_rig"]["ancestors"])
        profile = framing(SVG, s)
        self.assertEqual(profile["kind"], "bust")
        plan = validate_motion_plan({}, "studio", s)
        stage_portrait(plan, profile)
        self.assertFalse(plan["ground_shadow"]["enabled"])

    def test_full_body_and_object_groups_are_not_split_as_portraits(self):
        other = SVG.replace(b'clothing', b'legs')
        self.assertIsNone(framing(other, summarize_svg_for_director(other)))
        obj = SVG.replace(b'portrait', b'obj-one')
        self.assertEqual([g['id'] for g in summarize_svg_for_director(obj)['layers']], ['obj-one'])

    def test_correct_down_only_input_with_independent_vector_hair(self):
        from motion.svg_portrait import choreograph, validate_dynamics, wants_jump
        from motion.svg_skin import HeadSkin
        self.assertFalse(wants_jump("不要起跳"))
        self.assertTrue(wants_jump("轻快起跳，头发随动"))
        summary = summarize_svg_for_director(SVG)
        plan = validate_motion_plan({"actor":{"translate_y":[[0,0],[.4,.1],[1,0]]}}, "studio", summary)
        stage_portrait(plan, framing(SVG, summary))
        choreograph(plan, summary, "轻快起跳，头发随动", 5)
        y = [v for _,v in plan["actor"]["translate_y"]]
        self.assertLess(min(y), -.075)
        self.assertGreater(max(y[:y.index(min(y))]), .02)
        self.assertGreater(max(y[y.index(min(y)):]), .02)
        dyn = plan['dynamics']
        skin = HeadSkin(SVG, dict(plan["part_rig"],head_region=dyn["face"]), dyn["groups"])
        self.assertNotEqual(skin.flow(dyn['frames'][0]),skin.flow(dyn['frames'][66]))
        self.assertLess(max(abs(x) for x in dyn['frames'][-1]['back']),.5)
        self.assertNotEqual(dyn['frames'][63]['back'],dyn['frames'][63]['front'])
        plan['actor']['translate_y'] = [[0,0],[.4,.12],[1,0]]
        with self.assertRaisesRegex(ValueError,"起跳"):
            validate_dynamics(plan)

    def test_missing_hair_not_reported_as_success(self):
        from motion.svg_portrait import choreograph
        s = summarize_svg_for_director(SVG.replace(b'hair-back', b'unlabelled'))
        with self.assertRaisesRegex(ValueError,"头发"):
            choreograph(validate_motion_plan({}, "studio", s), s, "起跳头发随动", 5)


    def test_motion_measurement_and_sound(self):
        from motion.svg_portrait import inspect_flight, FlightSound
        from PIL import Image
        def render(y):
            im = Image.new("RGBA", (80, 100), "white")
            im.paste((10, 10, 10, 255), (20,y,60,100))
            return im.tobytes()
        frames = [render(n) for n in [20,25,15,10,15,23,20]]
        self.assertEqual(inspect_flight(frames,80,100,False)["rise_px"],10)
        with self.assertRaisesRegex(ValueError, "有效上升"):
            inspect_flight([frames[0]]*6,80,100,False)
        sound = FlightSound({"actor":{"translate_y":[[0,0],[.4,-.10],[1,0]]}}, 5)
        self.assertGreater(sound.at(2)["lift"],70)
        self.assertAlmostEqual(sound.at(0)["lift"],0)


    def test_agent_hair_bones_do_not_widen_face_or_expose_jacket_seam(self):
        from PIL import Image
        import numpy as np
        from unlimited_motion.actor import Actor
        from motion.svg_portrait import portrait_rig

        rig = portrait_rig(SVG,"human")
        self.assertTrue(rig["portrait_layers"])
        self.assertNotIn("fore_shin",rig["bones"])
        actor = Actor(SVG,rig,240)
        self.assertEqual(actor.mode, "portrait-mesh")

        def draw(angle):
            image = Image.new("RGBA",(280,300))
            actor.draw(image, np.array([40.,0.]), 1., 0, 0, 0,
                       offsets=dict(hair_left=angle,hair_right=-angle))
            return np.array(image)

        rest, swing = draw(0), draw(8)
        self.assertTrue(np.array_equal(rest[40:120,96:184],swing[40:120,96:184]))
        self.assertTrue(np.array_equal(rest[224:290],swing[224:290]))
        self.assertTrue(np.all(swing[215:290,136:144,3]>245))
        self.assertFalse(np.array_equal(rest,swing))


    def test_narrow_stage_keeps_both_shoulders_and_covers_lower_edge(self):
        from unlimited_motion.io import raster
        from motion.svg_motion_ai import _extract_svg_inner, build_frame_svg
        from motion.svg_portrait import choreograph
        from motion.svg_skin import HeadSkin
        summary = summarize_svg_for_director(SVG)
        plan = validate_motion_plan({}, "studio", summary)
        stage_portrait(plan, framing(SVG, summary))
        choreograph(plan, summary, "起跳头发随动", 5)
        dyn = plan['dynamics']
        skin = HeadSkin(SVG, dict(plan["part_rig"], head_region=dyn["face"]), dyn["groups"])
        _, vb = _extract_svg_inner(SVG)
        for index in [0, 48, 63, 69, 79, 149]:
            scene = build_frame_svg(skin.flow(dyn["frames"][index]), vb, plan,
                                    frame_idx=index, total_frames=150, fps=30,
                                    width=270, height=480, transparent=True)
            alpha = raster(scene, 270, 480).getchannel("A")
            x0,y0,x1,y1 = alpha.getbbox()
            self.assertGreater(min(x0,270-x1,y0), 3)
            self.assertEqual(y1,480)


class FullBodySkillTests(unittest.TestCase):
    art = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 200">
    <g id="back-hair"><rect x="25" y="5" width="70" height="97" rx="12"/></g>
    <g id="legs"><path d="M43 116h13v74h-13z M64 116h13v74h-13z"/></g>
    <g id="hands"><circle cx="12" cy="103" r="7"/><circle cx="108" cy="103" r="7"/></g>
    <g id="jacket"><rect x="37" y="56" width="46" height="70" fill="#047"/></g>
    <g id="face"><ellipse cx="60" cy="35" rx="25" ry="26" fill="#ffa"/></g>
    </svg>"""

    def test_hair_springs_face_lock_and_frontal_contact(self):
        import numpy as np
        from motion.svg_portrait import portrait_rig
        from unlimited_motion.rig import check_rig, poses, mapped
        from unlimited_motion.actor import Actor
        from PIL import Image
        rig = portrait_rig(self.art, "human")
        check_rig(rig)
        self.assertEqual(set(rig["springs"]), {"hair_left","hair_right","hair_back"})
        self.assertIsNone(portrait_rig(self.art.replace(b"back-hair",b"backdrop"), "human"))
        actor = Actor(self.art,rig,200)
        self.assertEqual(actor.mode, "layered-hair")
        for suffix in ("", "_far"):
            b = rig["bones"]
            self.assertEqual(b["arm"+suffix]["end"], b["forearm"+suffix]["start"])
            self.assertEqual(b["forearm"+suffix]["end"], b["hand"+suffix]["start"])
        offsets = dict(head=0, arm=-16, arm_far=16)
        mats,pins=poses(rig,actor.size,0,1,.8,offsets,planted=True,compression=.02)
        for leg in ("hind_shin","fore_shin"):
            foot = pins[leg][1]
            np.testing.assert_allclose(mapped(mats[leg],foot),foot-[0,4])
        neutral,_=poses(rig,actor.size,0,1,0,offsets,planted=True)
        for key in ("arm","forearm","hand","arm_far","forearm_far","head"):
            np.testing.assert_allclose(mats[key],neutral[key])
        def draw(angle):
            canvas=Image.new("RGBA", (160,230))
            actor.draw(canvas,np.array([20.,0.]),1.,0,1,0,planted=True,
                       offsets=dict(offsets,hair_left=angle,hair_right=-angle))
            return np.asarray(canvas)
        rest, moved = draw(0),draw(12)
        self.assertTrue(np.array_equal(rest[24:48,68:92],moved[24:48,68:92]))
        self.assertFalse(np.array_equal(rest[70:101],moved[70:101]))

    def test_deterministic_springs_and_background_passes(self):
        import tempfile
        from pathlib import Path
        from motion.svg_portrait import portrait_rig
        from unlimited_motion.io import write_json
        from unlimited_motion.render import Stage
        with tempfile.TemporaryDirectory() as directory:
            dest=Path(directory)
            (dest/"actor.svg").write_bytes(self.art)
            write_json(dest/"rig.json",portrait_rig(self.art,"human"))
            spec=dict(version=1,width=180,height=320,fps=24,seed=0,actor_height=285,foot_anchor=.95,
                      ground=446,layers=[dict(asset="builtin:sky",depth=0)],
                      score=[dict(t=t,lift=lift,x=480,camera=0,zoom=1,gesture=0)
                             for t,lift in ((0,0),(.3,72),(.6,0),(1,0))])
            colors=[]
            for background in ("skill","studio","dark","transparent"):
                write_json(dest/"take.json",dict(spec,background=background))
                stage=Stage(dest)
                start=stage.frame(.1)
                colors.append(start.getpixel((0,0)))
                stage.frame(.7)
                self.assertEqual(start.tobytes(),stage.frame(.1).tobytes())
                self.assertGreater(max(abs(stage.springs.samples["hair_left"])),.5)
            self.assertEqual(len(set(colors)),4)
            self.assertEqual(start.getchannel("A").getextrema(),(0,255))
            proof=Stage(dest,(960,540),check=True)
            self.assertEqual(proof.frame(.1).mode,"RGB")
            self.assertEqual(proof.springs.at(.5),stage.springs.at(.5))

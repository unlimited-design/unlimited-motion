import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from unlimited_motion import backend
from unlimited_motion.actor import Actor, prepare_reference
from unlimited_motion.autobind import fit
from unlimited_motion.io import ROOT, read_json, write_json, svg_tree
from unlimited_motion.rig import check_rig, mapped, poses, preset
from unlimited_motion.render import Stage
from unlimited_motion.score import Score
from unlimited_motion.workflow import prepare, check, finish, locked

TEMPLATE=ROOT/"examples/last-light/take.json"
# No semantic groups. An offset viewBox and open space between the feet matter here.
RAW=b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="50 20 100 120"><path fill="#ed9558" d="M88 30h25v24h-4v30l8 32v14h-9l-10-33-9 33h-9v-14l7-32V54h-5V36z"/></svg>'


class GeometryTests(unittest.TestCase):
    def test_score_continuity_and_held_angle(self):
        spec=read_json(TEMPLATE)
        spec["bone_tracks"]={"head":[[1,0],[3,-20],[4,-20]]}
        score=Score(spec)
        dt=.0001
        for k in spec["score"][1:-1]:
            t=k["t"]
            left=(score.at(t)["camera"]-score.at(t-dt)["camera"])/dt
            right=(score.at(t+dt)["camera"]-score.at(t)["camera"])/dt
            self.assertAlmostEqual(left,right,delta=.08)
        self.assertEqual(score.angles(9)["head"],-20)
        self.assertEqual(score.at(-1)["x"],spec["score"][0]["x"])

    def test_reachable_stance_foot_is_planted(self):
        rig=preset("animal")
        size=(300,180)
        positions=[]
        for phase in (.23,.24,.25):
            travel=phase*rig["stride"]
            mats,pins=poses(rig,size,travel,0,0)
            local_pos=mapped(mats["hind_shin"],pins["hind_shin"][1])
            positions.append(local_pos+[travel*size[1],0])
        np.testing.assert_allclose(positions,[positions[0]]*3,atol=1e-7)

    def test_styles_and_embedded_assets(self):
        svg_tree(b'<svg><style>.warm { fill: url(#local); }</style></svg>')
        with self.assertRaises(ValueError):
            svg_tree(b'<svg><image href="somewhere.png"/></svg>')

    def test_reference_matte_keeps_enclosed_white(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            im=Image.new("RGB",(60,60),"white")
            draw=ImageDraw.Draw(im)
            draw.ellipse((12,12,49,49),fill="#c78454")
            draw.ellipse((28,28,32,32),fill="white")
            im.save(p/"in.png")
            prepare_reference(p/"in.png",p/"square.png",p/"matte.png")
            with Image.open(p/"matte.png") as mask:
                self.assertEqual(mask.getpixel((1024,1024)),255)
                self.assertEqual(mask.getpixel((0,0)),0)

    def test_silhouette_fitting_and_deformation(self):
        rig=preset("human")
        before=copy.deepcopy(rig)
        report=fit(RAW,rig)
        self.assertEqual(report["method"],"silhouette-fit")
        self.assertGreaterEqual(report["matched_feet"],1)
        self.assertNotEqual(rig,before)
        actor=Actor(RAW,rig,100)
        self.assertEqual(actor.mode,"weighted-mesh")
        def frame(travel):
            im=Image.new("RGBA",(240,240))
            actor.draw(im,np.array([60,60]),1,travel,.2,.4)
            return np.asarray(im)
        a=frame(0)
        self.assertTrue(np.array_equal(a,frame(0)))
        self.assertGreater(np.sum(np.any(a!=frame(.22),axis=-1)),50)

    def test_parent_angles_propagate(self):
        rig=preset("object")
        a,_=poses(rig,(100,100),0,0,0)
        b,_=poses(rig,(100,100),0,0,0,{"body":24})
        self.assertFalse(np.allclose(a["hinge"],b["hinge"]))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir=Path(self.temp.name)
        spec=read_json(TEMPLATE)
        spec.update(width=320,height=180,fps=12,audio="none")
        spec["score"]=[dict(spec["score"][0]),dict(spec["score"][-1],t=.25)]
        spec["layers"]=[{"asset":"plate.svg","depth":1}]
        (self.dir/"plate.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2000 540"><rect width="2000" height="540" fill="tan"/></svg>')
        self.take=self.dir/"take.json"
        write_json(self.take,spec)

    def test_review_auto_resume_immutability_and_video(self):
        job=prepare(self.dir/"job","human",take=self.take)
        with self.assertRaises(ValueError):
            prepare(job,"animal",take=self.take)
        with self.assertRaises(ValueError):
            finish(job,approve=True)
        self.assertTrue(check(job).is_file())
        self.assertTrue((job/"binding.html").is_file())
        with Image.open(job/"staging-review.jpg") as sheet:
            self.assertEqual(sheet.format,"JPEG")
        rig=read_json(job/"rig.json")
        rig["amplitude"]=.7
        write_json(job/"rig.json",rig)
        with self.assertRaisesRegex(ValueError,"current action check"):
            finish(job,approve=True)
        check(job)
        film=finish(job,approve=True)
        info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(film)]))
        v=info["streams"][0]
        self.assertEqual((v["width"],v["height"],v["codec_name"],v["nb_frames"]),(320,180,"h264","3"))
        self.assertEqual(read_json(job/"state.json")["mode"],"approved")
        with locked(job),self.assertRaisesRegex(ValueError,"Another render"):
            check(job)
        self.assertTrue(finish(job,auto=True).exists())

    def test_portrait_camera_matches_center_crop_and_upper_body_rig(self):
        case = ROOT / "examples/sweet-dreams"
        rig = read_json(case / "rig.json")
        check_rig(rig)
        without_head = copy.deepcopy(rig)
        del without_head["bones"]["head"]
        with self.assertRaises(ValueError):
            check_rig(without_head)
        data = read_json(case / "take.json")
        data.update(width=108, height=144)
        data["layers"] = [{"asset": "plate.svg", "depth": .3}]
        write_json(self.take, data)
        subject = self.dir / "subject.svg"
        subject.write_bytes(RAW)
        job = prepare(self.dir / "portrait", "human", svg=subject, take=self.take, rig=case / "rig.json")
        portrait = Stage(job)
        wide = Stage(job, size=(256,144))
        # Camera and joint motion must use identical world coordinates in both framings.
        for t in (0, 1.45):
            crop = wide.frame(t).crop((74,0,182,144))
            error = np.abs(np.asarray(crop,dtype=float)-np.asarray(portrait.frame(t),dtype=float))
            self.assertLess(error.mean(),.12)
        self.assertFalse(np.array_equal(portrait.frame(0), portrait.frame(1.45)))

    def test_change_during_export_preserves_delivered_movie(self):
        job=prepare(self.dir/"race","object",take=self.take)
        original=finish(job,auto=True).read_bytes()
        def changed(stage,target,fps,audio):
            Path(target).write_bytes(b"outdated render")
            rig=read_json(job/"rig.json")
            rig["amplitude"]=1.2
            write_json(job/"rig.json",rig)
            return {}
        with patch("unlimited_motion.workflow.encode",side_effect=changed):
            with self.assertRaisesRegex(ValueError,"changed during export"):
                finish(job,auto=True)
        self.assertEqual((job/"film.mp4").read_bytes(),original)

    def test_inference_adapter_contract_and_failure(self):
        im=Image.new("RGBA",(92,132))
        ImageDraw.Draw(im).ellipse((8,9,80,120),fill="orange")
        image=self.dir/"actor.png"
        im.save(image)
        def output(path,engine,fresh=False):
            with Image.open(path) as img:
                self.assertEqual(img.size,(2048,2048))
            self.assertEqual(engine,"mlx")
            return b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100" fill="red"/></svg>',{"repo":"contract-fixture","revision":"test","cache_hit":False}
        with patch.object(backend,"trace",side_effect=output):
            job=prepare(self.dir/"from-image","object",image=image,take=self.take,engine="mlx")
        self.assertEqual(read_json(job/"binding-report.json")["binding"],"weighted-mesh")
        self.assertTrue(finish(job,auto=True).exists())
        with patch.object(backend,"trace",side_effect=RuntimeError("backend unavailable")):
            with self.assertRaisesRegex(RuntimeError,"backend unavailable"):
                prepare(self.dir/"failed","object",image=image,take=self.take)
        self.assertFalse((self.dir/"failed").exists())


if __name__=="__main__":
    unittest.main()

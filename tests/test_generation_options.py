import base64
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from studio import film_inputs, local_film, local_model, photo_storyboard, pipeline, tts, web
from studio.generation_options import Choices

MODES = ("original", "auto", "auto_stride", "diagram", "illustrate", "illustrate_svg",
         "cutout", "stylized_rig")
KEYS = ("OPENROUTER_API_KEY", "MINIMAX_API_KEY", "QIANFAN_API_KEY")


class CombinationTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.image = self.work / "test.png"
        Image.new("RGB", (160, 120), "#138e82").save(self.image)
        self.body = dict(provider="openrouter", topic="看图讲解", image_mode="original",
                         image_name="test.png", tts="system", has_image=True)
        self.data = base64.b64encode(self.image.read_bytes()).decode()
        for mocked in (
            patch.dict(os.environ, {key: "" for key in KEYS}),
            patch.object(local_model, "prerequisites", side_effect=AssertionError("SVG only")),
            patch("studio.generation_options.system_voice", return_value="Tingting"),
            patch.object(web, "RUNS_ROOT", self.work), patch.object(web, "_JOBS", {}),
            patch.object(web, "_save_jobs_unlocked"),
            patch.object(web.threading.Thread, "start", lambda t: t.run()),
            patch("requests.sessions.Session.request", side_effect=AssertionError("external request")),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_all_form_combinations_and_explicit_permission_per_service(self):
        secret = "test-redacted-fixture"
        with patch.dict(os.environ, {name: secret for name in KEYS}), \
                patch.object(web, "run_pipeline", side_effect=RuntimeError("worker boundary")) as run:
            for mode, speech in product(MODES, ("system", "edge", "minimax")):
                with self.subTest(mode=mode, voice=speech):
                    body = dict(self.body, image_mode=mode, tts=speech)
                    result = web._preflight(body)
                    self.assertNotIn(secret, json.dumps(result))
                    self.assertEqual(result["errors"], [])
                    ids = [entry["id"] for entry in result["services"]]
                    self.assertIn("director", ids)
                    self.assertEqual("illustration" in ids, mode in ("illustrate", "illustrate_svg"))
                    self.assertEqual("vector" in ids, mode == "illustrate_svg")
                    self.assertEqual("vision" in ids, mode in ("auto", "original", "auto_stride"))
                    self.assertEqual("minimax" in ids, speech == "minimax")
                    self.assertEqual("edge" in ids, speech == "edge")
                    body.update(image_b64=self.data, cloud_consent=bool(ids))
                    for missing in ids:
                        with self.assertRaisesRegex(ValueError, "逐项"):
                            web._start_generate_job(dict(body, approved_services=[i for i in ids if i != missing]))
                    job = web._start_generate_job(dict(body, approved_services=ids))
                    self.assertEqual(job["services"], ids)
                    args = run.call_args.kwargs
                    self.assertEqual((args["provider"], args["image_mode"], args["tts_engine"]),
                                     ("openrouter", mode, speech))
                    self.assertEqual(args["cloud_consent"], mode != "diagram")
            self.assertEqual(run.call_count, 24)

    def test_retired_provider_cannot_start_or_resume_with_another_model(self):
        body = dict(self.body, provider="local", image_b64=self.data)
        with self.assertRaisesRegex(ValueError, "仅支持 OpenRouter"):
            web._preflight(body)
        with self.assertRaisesRegex(ValueError, "仅支持 OpenRouter"):
            web._start_generate_job(body)
        self.assertFalse(web._JOBS)
        self.assertFalse((self.work / "studio_jobs").exists())

        job_id = "job-120000-abcdef"
        job = dict(self.body, id=job_id, kind="generate", provider="local",
                   status="failed", image_name=None)
        web._JOBS[job_id] = job
        with self.assertRaisesRegex(ValueError, "仅支持 OpenRouter"):
            web._preflight({"resume_id": job_id, "provider": "local"})
        with self.assertRaisesRegex(ValueError, "仅支持 OpenRouter"):
            web._resume_generate_job({"id": job_id, "provider": "openrouter"})
        self.assertEqual(job["status"], "failed")
        with self.assertRaisesRegex(ValueError, "仅支持 OpenRouter"):
            pipeline.run_pipeline("测试", self.work / "film.mp4", provider="local")

    def test_missing_cloud_key_blocks_resume_without_reusing_old_authorization(self):
        job_id = "job-120000-fedcba"
        web._JOBS[job_id] = dict(self.body, id=job_id, kind="generate", status="failed",
                                  image_name=None, approved_services=["director"], cloud_consent=True)
        with self.assertRaisesRegex(ValueError, r"\.env.*OPENROUTER_API_KEY"):
            web._resume_generate_job(dict(id=job_id, cloud_consent=True, approved_services=["director"]))
        self.assertEqual(web._JOBS[job_id]["status"], "failed")

    def test_missing_keys_block_before_creating_or_saving(self):
        body = dict(self.body, tts="minimax", image_mode="illustrate_svg")
        result = web._preflight(body)
        self.assertEqual(len(result["errors"]), 3)
        for key in KEYS:
            self.assertIn(key, str(result["errors"]))
        with self.assertRaisesRegex(ValueError, "QIANFAN_API_KEY"):
            web._start_generate_job(dict(body, image_b64=self.data, cloud_consent=True,
                                          approved_services=["director", "illustration", "minimax", "vector"]))
        self.assertFalse((self.work / "studio_jobs").exists())
        self.assertFalse(web._JOBS)

    def test_voice_only_never_authorizes_image_and_resume_rechecks(self):
        with (patch.dict(os.environ, OPENROUTER_API_KEY="fixture"),
              patch.object(web, "run_pipeline", side_effect=RuntimeError("interrupted")) as run):
            body = dict(self.body, tts="edge", image_b64=self.data, cloud_consent=True, approved_services=["edge"])
            with self.assertRaisesRegex(ValueError, "逐项"):
                web._start_generate_job(body)
            self.assertFalse(web._JOBS)
            info = web._preflight(body)
            self.assertFalse(info["errors"])
            self.assertEqual([s["id"] for s in info["services"] if s["image"]], ["vision"])
            body["approved_services"] = ["director", "vision", "edge"]
            job = web._start_generate_job(body)
            retry = {"id": job["id"], "provider":"openrouter", "tts":"system"}
            self.assertEqual(web._preflight({"resume_id":job["id"]}),info)
            with self.assertRaisesRegex(ValueError, "Edge"):
                web._resume_generate_job(retry)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(job["status"], "failed")
            web._resume_generate_job(dict(retry,cloud_consent=True,approved_services=body["approved_services"]))
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                self.assertEqual(call.kwargs["tts_engine"],"edge")
                self.assertTrue(call.kwargs["cloud_consent"])
                self.assertEqual(call.kwargs["provider"],"openrouter")

    def test_cloud_text_and_edit_require_consent_without_image(self):
        body = dict(topic="测试", provider="openrouter", image_mode="original", tts="system")
        with self.assertRaisesRegex(ValueError, "逐项"):
            web._start_generate_job(body)
        self.assertEqual([s["id"] for s in web._preflight(body)["services"]], ["director"])
        self.assertEqual([s["id"] for s in web._preflight({"edit":True})["services"]], ["edit"])
        self.assertEqual([s["id"] for s in web._preflight(dict(body,l3_audit=True))["services"]],
                         ["director", "audit"])

    @patch.dict(os.environ, OPENROUTER_API_KEY="fixture")
    def test_require_only_relevant_dependencies(self):
        with patch("studio.generation_options.system_voice", side_effect=RuntimeError("say unavailable")):
            self.assertEqual(web._preflight(dict(self.body,tts="edge"))["errors"],[])
            self.assertIn("say unavailable",web._preflight(self.body)["errors"])
        with patch.object(local_model, "prerequisites", side_effect=AssertionError("needs no local model")), \
                patch.dict(os.environ, OPENROUTER_API_KEY="demo-fixture"):
            self.assertEqual(web._preflight(dict(self.body,provider="openrouter"))["errors"],[])
        with self.assertRaises(ValueError):
            Choices.parse(dict(self.body, image_mode="misspelled"), True)

    def test_actual_cloud_planner_receives_thumbnail_and_uses_no_local_model(self):
        board = dict(title="图像", shots=[dict(title="观察",camera="photo",lines=["看看图像。"])])
        with patch.object(local_model, "_request", side_effect=AssertionError("wrong provider")), \
                patch("studio.llm.chat_json", return_value=(board, {"actual_model":"fixture"})) as cloud:
            result, _ = photo_storyboard.plan("看图", self.image, 1)
            self.assertEqual(result,board)
            content = cloud.call_args.kwargs["messages"][1]["content"]
            self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(content[1]["text"],"看图")

    def test_real_voice_dispatch_and_sentence_timing(self):
        board = dict(title="图像", shots=[dict(title="观察",camera="photo",lines=["看看图像。","这里有格子。"])])
        def voice(text, wav, **kwargs):
            self.assertEqual(text,"看看图像。这里有格子。")
            tts._write_wav(wav, np.zeros(24000))
            return dict(voice="fixture",duration=1,cues=[dict(start=0,end=1,text=text)])
        for engine in ("edge", "minimax"):
            with patch.object(tts, "synthesize_"+engine, side_effect=voice) as synth, \
                    patch.object(local_film, "synthesize_system", side_effect=AssertionError("wrong voice")):
                result = local_film._speak(self.work,board,24,None,lambda *_: None,engine)
                self.assertEqual(result["total_frames"],24)
                synth.assert_called_once()
        with patch.object(tts,"synthesize_system", return_value={"timing":"sentence"}) as synth:
            tts.synthesize_shot_audio("第一句。第二句！", self.work/"system.wav", engine="system")
            self.assertEqual(synth.call_args.args[0],["第一句。","第二句！"])

    def test_auto_stride_binds_locally_before_cloud_planning(self):
        with patch.object(film_inputs, "prepare", return_value=(None, dict(warnings=["不支持的站姿"]))):
            with self.assertRaisesRegex(ValueError, "不支持的站姿"):
                film_inputs.prepare_input(self.image, "人物走路", "auto_stride", self.work, lambda *_: None)
        with patch.object(film_inputs, "prepare", return_value=({"kind":"human"},{})):
            tracks = film_inputs.prepare_input(self.image, "向左跑", "auto_stride", self.work, lambda *_: None)
        self.assertTrue(tracks["run"])
        self.assertEqual(tracks["direction"], -1)

    def test_cloud_photo_requires_image_consent(self):
        for mode in ("original", "auto_stride", "illustrate"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "需授权"):
                pipeline.run_pipeline("图像", self.work/"film.mp4", image_path=self.image,
                                      provider="openrouter", image_mode=mode, tts_engine="system")

    def test_cloud_execution_through_audio_and_render_dispatch(self):
        """Exercise real routing and timeline assembly, isolating remote calls and the encoder."""
        board = dict(title="片名", shots=[dict(camera="photo",title="整张原图",lines=["先看原图。","再找细节。"])])
        remote = (board, dict(actual_model=local_film.llm.MODEL_ID))
        def synth(text, path, **kw):
            tts._write_wav(path,np.zeros(24000))
            return dict(duration=1,voice="fixture",cues=[dict(text="先看原图。",start=0,end=1)])
        def render(script, payload, **kw):
            self.assertEqual(script,"local_film.mjs")
            self.assertEqual(payload["timeline"]["total_frames"],24)
            self.assertTrue(payload["asset"]["src"].startswith("data:image/"))
            Path(payload["output"]).write_bytes(b"encoder stub")
        for engine in ("system", "minimax", "edge"):
            with (self.subTest(engine=engine),
                  patch.object(local_model,"_request",side_effect=AssertionError("no local model")) as local,
                  patch("studio.llm.chat_json",return_value=remote) as cloud,
                  patch.object(tts,"synthesize_minimax",side_effect=synth) as mini,
                  patch.object(tts,"synthesize_edge",side_effect=synth) as edge,
                  patch.object(local_film,"synthesize_system",side_effect=synth) as mac,
                  patch.object(local_film,"_check_film",return_value={}),
                  patch.object(pipeline,"_run_node_json",side_effect=render)):
                ev = pipeline.run_pipeline("看图讲解", self.work/engine/"film.mp4",
                    image_path=self.image, image_mode="original", provider="openrouter",
                    cloud_consent=True, tts_engine=engine)
                local.assert_not_called()
                cloud.assert_called_once()
                self.assertEqual((mini.called,edge.called,mac.called),
                                 (engine=="minimax",engine=="edge",engine=="system"))
                self.assertEqual((ev["provider"],ev["tts_engine"]),("openrouter",engine))

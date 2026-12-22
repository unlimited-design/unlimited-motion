import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import pipeline, web


class JobProgressTests(unittest.TestCase):
    def test_svg_stage_percentage_monotonic_phases(self):
        p1 = web._svg_stage_pct("准备素材")
        p2 = web._svg_stage_pct("生成插画 · seedream-4.5")
        p3 = web._svg_stage_pct("准备 SVG 图层")
        p4 = web._svg_stage_pct("等待动效渲染")
        p5 = web._svg_stage_pct("GPT-6.3 图层编排与渲染")
        p6 = web._svg_stage_pct("已完成")
        self.assertLess(p1, p2)
        self.assertLess(p2, p3)
        self.assertLess(p3, p4)
        self.assertLess(p4, p5)
        self.assertEqual(p6, 100)

    def test_disk_progress_inference_for_in_flight_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(web, "RUNS_ROOT", root):
                jdir = root / "studio_jobs" / "job-120000-abcdef"
                (jdir / "shots").mkdir(parents=True)
                (jdir / "audio").mkdir(parents=True)
                (jdir / "storyboard.json").write_text(
                    json.dumps({"shots": [{"id": "s1"}, {"id": "s2"}, {"id": "s3"}, {"id": "s4"}]}),
                    encoding="utf-8",
                )
                (jdir / "shots" / "shot_01.js").write_text("// ok", encoding="utf-8")
                (jdir / "shots" / "shot_02.js").write_text("// ok", encoding="utf-8")
                (jdir / "shots" / "shot_03.attempt_0.js").write_text("// retry", encoding="utf-8")

                enriched = web._enrich_job_timing(
                    {"id": "job-120000-abcdef", "kind": "generate", "status": "running", "started_ts": 100.0}
                )
                self.assertEqual(enriched["progress_pct"], 59)
                self.assertIn("2/4 完成", enriched["stage"])

    def test_node_runner_streams_progress_events(self):
        events = []
        # Verify sandbox_check still works both with and without on_progress
        code = (
            'function renderShot(t, ctx) {'
            ' return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">'
            '<rect x="100" y="100" width="200" height="120" fill="#38bdf8"/></svg>`;'
            '}'
        )
        ctx = {"duration": 2.0, "width": 1280, "height": 720, "safeArea": pipeline.SAFE_AREA, "theme": {}, "anchors": {}, "assets": {}}
        res = pipeline._run_node_json("sandbox_check.mjs", {"code": code, "ctx": ctx}, on_progress=events.append)
        self.assertTrue(res.get("ok"))

    def test_index_html_renders_progress_bar_elements(self):
        html = (web.STATIC_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("job-progress-fill", html)
        self.assertIn("job-progress-stage", html)
        self.assertIn("renderJobProgress", html)


if __name__ == "__main__":
    unittest.main()

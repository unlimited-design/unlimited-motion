"""Offline unit tests for Open Motion (anchors, L1 sandbox, L2 Chromium BBox audit, CDP+FFmpeg render)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from PIL import Image

from studio.web import _start_edit_job
from studio.pipeline import SAFE_AREA, _run_node_json, check_shot_l1, check_shot_l2, resolve_image_mode
from studio.tts import SAMPLE_RATE, _write_wav, build_subtitle_cues, resolve_word_anchors
from studio.unlimited_svg import parse_svg_asset
from studio.vision_audit import compose_contact_sheet

GOOD_SHOT_JS = r"""
function renderShot(t, ctx) {
  const p = Math.max(0, Math.min(1, t / Math.max(ctx.duration, 0.1)));
  const x = (220 + 600 * p).toFixed(2);
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">
    <rect x="0" y="0" width="1280" height="720" fill="${ctx.theme.bg}" />
    <circle cx="${x}" cy="300" r="36" fill="${ctx.theme.primary}" />
    <text x="160" y="160" font-size="24" fill="${ctx.theme.text}" font-family="${ctx.theme.font}">锌极负极</text>
    <text x="860" y="160" font-size="24" fill="${ctx.theme.text}" font-family="${ctx.theme.font}">铜极正极</text>
  </svg>`;
}
"""

OVERLAP_SHOT_JS = r"""
function renderShot(t, ctx) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">
    <rect x="0" y="0" width="1280" height="720" fill="#0b1220" />
    <text x="400" y="300" font-size="28" fill="#ffffff">电子从锌极出发</text>
    <text x="410" y="302" font-size="28" fill="#f59e0b">重叠的冲突标签</text>
  </svg>`;
}
"""

SUBTITLE_INTRUSION_JS = r"""
function renderShot(t, ctx) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">
    <rect x="0" y="0" width="1280" height="720" fill="#0b1220" />
    <rect x="200" y="200" width="200" height="120" fill="#38bdf8" />
    <text x="420" y="660" font-size="26" fill="#ffffff">侵入底部字幕区的文字</text>
  </svg>`;
}
"""

DEFAULT_CTX = {
    "duration": 3.0,
    "width": 1280,
    "height": 720,
    "safeArea": SAFE_AREA,
    "theme": {
        "bg": "#0b1220",
        "primary": "#38bdf8",
        "text": "#f8fafc",
        "font": "'PingFang SC', sans-serif",
    },
    "anchors": {"电子": {"start": 0.8, "end": 1.2}},
    "assets": {},
}


class OpenMotionTests(unittest.TestCase):
    def test_image_mode_auto_routing(self) -> None:
        self.assertEqual(resolve_image_mode("让图里的白虎沿街奔跑，跳过一截低矮的木栏。"), "stylized_rig")
        self.assertEqual(resolve_image_mode("让这个铃铛像收到消息那样晃两下，最后停住。"), "cutout")
        self.assertEqual(resolve_image_mode("让这个铃铛晃两下", "stylized_rig"), "stylized_rig")
        self.assertEqual(resolve_image_mode("让白虎奔跑", "cutout"), "cutout")

    def test_edit_requires_a_shot_and_a_note(self):
        with self.assertRaisesRegex(ValueError, "shot_id"):
            _start_edit_job({"run_dir": "a", "note": "提前探眼"})
        with self.assertRaisesRegex(ValueError, "note"):
            _start_edit_job({"run_dir": "a", "shot_id": "shot_01"})

    def test_l3_capture_strip_and_contact_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = _run_node_json(
                "capture_strip.mjs",
                {
                    "code": GOOD_SHOT_JS,
                    "ctx": DEFAULT_CTX,
                    "cues": [{"text": "电子从锌极流向铜极。", "start": 0.1, "end": 2.8}],
                    "sharedBaseCode": None,
                    "outDir": str(root / "frames"),
                },
                timeout=60,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["frames"]), 4)
            strip_path = compose_contact_sheet([Path(f["path"]) for f in res["frames"]], root / "strip.png")
            with Image.open(strip_path) as img:
                self.assertEqual(img.size, (1280, 720))

    def test_unlimited_svg_parse_and_render(self) -> None:
        raw_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
            '<defs><linearGradient id="g1"><stop offset="0%" stop-color="#f59e0b"/></linearGradient></defs>'
            '<circle cx="100" cy="100" r="70" fill="url(#g1)"/>'
            '<path d="M80 90 L120 90 L100 130 Z" fill="#fef08a"/>'
            '</svg>'
        )
        parsed = parse_svg_asset(raw_svg)
        self.assertEqual(parsed["viewBox"], "0 0 200 200")
        self.assertIn('id="usvg_g1"', parsed["inner"])
        self.assertIn("url(#usvg_g1)", parsed["inner"])
        self.assertEqual(parsed["path_count"], 2)

        ctx = {**DEFAULT_CTX, "assets": {"subject_svg": parsed}}
        shot_js = r"""
function renderShot(t, ctx) {
  const rot = Math.sin(t * 4) * 12;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">
    <rect x="0" y="0" width="1280" height="720" fill="${ctx.theme.bg}"/>
    ${ctx.renderSubjectSvg(640, 340, 280, { rotateDeg: rot })}
  </svg>`;
}
"""
        l1 = check_shot_l1(shot_js, ctx)
        self.assertTrue(l1["ok"], l1)
        l2 = check_shot_l2(shot_js, ctx)
        self.assertTrue(l2["ok"], l2)

    def test_word_anchors_and_subtitle_cues(self) -> None:
        words = [
            {"word": "电子", "start": 0.3, "end": 0.7},
            {"word": "从", "start": 0.7, "end": 0.9},
            {"word": "锌极", "start": 0.9, "end": 1.4},
            {"word": "流向", "start": 1.4, "end": 1.9},
            {"word": "铜极", "start": 1.9, "end": 2.4},
        ]
        anchors = resolve_word_anchors(["电子", "铜极"], words, duration=3.0)
        self.assertAlmostEqual(anchors["电子"]["start"], 0.3, places=3)
        self.assertAlmostEqual(anchors["铜极"]["end"], 2.4, places=3)

        cues = build_subtitle_cues("电子从锌极流向铜极。", words, total_duration=3.0)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["text"], "电子从锌极流向铜极。")
        self.assertLess(cues[0]["start"], cues[0]["end"])

    def test_l1_sandbox_accepts_good_and_rejects_bad(self) -> None:
        ok = check_shot_l1(GOOD_SHOT_JS, DEFAULT_CTX)
        self.assertTrue(ok["ok"], ok)

        bad_nan = GOOD_SHOT_JS.replace("300", "${0/0}")
        res_nan = check_shot_l1(bad_nan, DEFAULT_CTX)
        self.assertFalse(res_nan["ok"])
        self.assertTrue(any("NaN" in e for e in res_nan["errors"]), res_nan)

        bad_rand = GOOD_SHOT_JS.replace("600 * p", "600 * Math.random()")
        res_rand = check_shot_l1(bad_rand, DEFAULT_CTX)
        self.assertFalse(res_rand["ok"])
        self.assertTrue(any("Math.random" in e for e in res_rand["errors"]), res_rand)

    def test_l2_chromium_layout_audit(self) -> None:
        ok = check_shot_l2(GOOD_SHOT_JS, DEFAULT_CTX)
        self.assertTrue(ok["ok"], ok)

        overlap = check_shot_l2(OVERLAP_SHOT_JS, DEFAULT_CTX)
        self.assertFalse(overlap["ok"], overlap)
        self.assertTrue(any("overlapping texts" in e for e in overlap["errors"]), overlap)

        intrusion = check_shot_l2(SUBTITLE_INTRUSION_JS, DEFAULT_CTX)
        self.assertFalse(intrusion["ok"], intrusion)
        self.assertTrue(any("subtitle zone" in e for e in intrusion["errors"]), intrusion)

    def test_shared_base_injection(self) -> None:
        shared_js = r"""
const SHARED_COORDS = { rockX: 300, rockY: 420 };
function renderSharedBase(ctx, opts = {}) {
  return {
    defs: `<radialGradient id="sb_sand"><stop offset="0%" stop-color="#f6efe2"/></radialGradient>`,
    backdrop: `<rect x="0" y="0" width="1280" height="720" fill="${ctx.theme.bg}"/>`,
    foreground: `<circle cx="${SHARED_COORDS.rockX}" cy="${SHARED_COORDS.rockY}" r="90" fill="#78716c"/>`
  };
}
function renderHero(x, y, pose = {}) {
  const r = pose.crouch ? 18 : 24;
  return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="#ef4444"/>`;
}
"""
        shot_js = r"""
function renderShot(t, ctx) {
  const base = ctx.sharedBase({});
  const hero = ctx.renderHero(ctx.sharedCoords.rockX + 60, ctx.sharedCoords.rockY, { crouch: 0.5 });
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">
    <defs>${base.defs}</defs>
    ${base.backdrop}
    ${hero}
    ${base.foreground}
  </svg>`;
}
"""
        l1 = check_shot_l1(shot_js, DEFAULT_CTX, shared_base_code=shared_js)
        self.assertTrue(l1["ok"], l1)
        l2 = check_shot_l2(shot_js, DEFAULT_CTX, shared_base_code=shared_js)
        self.assertTrue(l2["ok"], l2)

    def test_stage4_cdp_render_and_mux_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shot_js = root / "shot_01.js"
            shot_js.write_text(GOOD_SHOT_JS, encoding="utf-8")

            wav = root / "master.wav"
            t = np.linspace(0, 1.0, SAMPLE_RATE, endpoint=False)
            _write_wav(wav, 0.25 * np.sin(2 * np.pi * 440.0 * t), SAMPLE_RATE)

            out_mp4 = root / "film.mp4"
            timeline = {
                "topic": "单元测试",
                "title": "锌铜电池测试",
                "genre": "science",
                "width": 1280,
                "height": 720,
                "fps": 24,
                "safeArea": SAFE_AREA,
                "theme": DEFAULT_CTX["theme"],
                "total_duration": 1.0,
                "master_wav": str(wav),
                "out_mp4": str(out_mp4),
                "assets": {},
                "shots": [
                    {
                        "id": "shot_01",
                        "title": "外电路电子流",
                        "narration": "电子从锌极流向铜极。",
                        "start_s": 0.0,
                        "duration": 1.0,
                        "anchors": DEFAULT_CTX["anchors"],
                        "cues": [{"text": "电子从锌极流向铜极。", "start": 0.1, "end": 0.9}],
                        "code_path": str(shot_js),
                        "use_input_image": False,
                    }
                ],
            }
            tl_path = root / "timeline.json"
            tl_path.write_text(json.dumps(timeline, ensure_ascii=False), encoding="utf-8")

            res = _run_node_json("render_film.mjs", {"timelinePath": str(tl_path)}, timeout=90)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["totalFrames"], 24)
            self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 2000)

            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type,width,height,r_frame_rate",
                    "-of",
                    "json",
                    str(out_mp4),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            streams = json.loads(probe.stdout)["streams"]
            v = next(s for s in streams if s["codec_type"] == "video")
            a = next(s for s in streams if s["codec_type"] == "audio")
            self.assertEqual(v["width"], 1280)
            self.assertEqual(v["height"], 720)
            self.assertEqual(v["r_frame_rate"], "24/1")
            self.assertIsNotNone(a)

    def test_speech_activity_and_words(self):
        code = """
        function renderShot(t, ctx) {
          const sp = ctx.speechActivity(t);
          const ry = (2 + sp.openness * 10).toFixed(2);
          return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">
            <rect width="1280" height="720" fill="#0b1220"/>
            <ellipse cx="640" cy="360" rx="14" ry="${ry}" fill="#e11d48" data-speaking="${sp.speaking}"/>
          </svg>`;
        }
        """
        ctx = {
            **DEFAULT_CTX,
            "duration": 2.0,
            "words": [
                {"word": "床前明月光", "start": 0.2, "end": 1.2},
            ],
        }
        res = _run_node_json("sandbox_check.mjs", {"code": code, "ctx": ctx})
        self.assertTrue(res["ok"], res)


if __name__ == "__main__":
    unittest.main()

import os
import subprocess
import sys
import unittest


class RouteTests(unittest.TestCase):
    def test_routes(self):
        for stage in ("director", "vision", "audit"):
            with self.subTest(stage=stage):
                subprocess.run([sys.executable, "-c", """
import json, os, sys
from unittest.mock import patch
from types import SimpleNamespace
from motion import svg_drivers as mesh, svg_motion_ai as svg, astra_route as route
from studio import llm
stage = sys.argv[1]
assert route.KEY_ENV == mesh.VISION_KEY_ENV == "OPENROUTER_API_KEY"
assert llm.MODEL_ID == svg.MODEL == mesh.TEXT == "openai/gpt-6.3-astra"
assert llm.ENDPOINT == mesh.ENDPOINT == route.ENDPOINT == mesh.TEXT_ENDPOINT
assert llm.ENDPOINT == 'https://openrouter.ai/api/v1/chat/completions'
assert mesh.VISION == "deepseek/deepseek-v4.1-flash"
model = mesh.TEXT if stage == 'director' else mesh.VISION
payload = dict(model=model, choices=[dict(finish_reason='stop', message=dict(content='{}'))])
with patch.object(mesh.subprocess, 'run') as call:
    call.return_value = SimpleNamespace(returncode=0, stdout=json.dumps(payload))
    _, meta = mesh.request(stage, [])
    assert meta['provider'] == route.PROVIDER and meta['actual'] == model
    assert 'Bearer expected' in call.call_args.kwargs['input']
    assert call.call_args.args[0][-1] == llm.ENDPOINT
    assert not any('expected' in arg for arg in call.call_args.args[0])
    assert 'OPENROUTER_API_KEY' not in call.call_args.kwargs['env']
    payload['model'] = 'another-model'
    call.return_value.stdout = json.dumps(payload)
    try:
        mesh.request(stage, [])
    except RuntimeError as e:
        assert 'requested model' in str(e)
    else:
        raise AssertionError('accepted unexpected model')
    assert call.call_count == 2
""", stage], check=True, env=dict(os.environ, OPENROUTER_API_KEY="expected"))

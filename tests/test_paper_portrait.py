import base64
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from studio import paper_portrait as pp, web


class PaperPortraitTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", OPENROUTER_API_KEY="creative-test-key")
        env.start()
        self.addCleanup(env.stop)
        im = io.BytesIO()
        Image.new('RGB', (10, 10), '#357177').save(im, 'PNG')
        self.raw = im.getvalue()
        self.body = dict(note='private note', provider=pp.llm.PROVIDER, cloud_consent=True,
                         image_b64=base64.b64encode(self.raw).decode())
        self.receipt = dict(provider=pp.llm.PROVIDER, requested_model=pp.llm.MODEL_ID,
                            actual_model=pp.llm.MODEL_ID, finish_reason='stop')
        self.profile = {key: values[0] for key, values in pp.STYLE.items()}
        self.profile.update({key: '#775599' for key in pp.COLORS})
        self.profile.update(glasses='round', hair='short', outfit='hoodie')
        self.art = pp._ART.read_text()
        self.enqueue = Mock(return_value={'id': 'creative-test', 'status': 'running'})

    def test_invalid_starts(self):
        for change in [dict(cloud_consent=False), dict(provider='other'), dict(note='x'*401),
                       dict(image_b64='bad'), dict(note=[])]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                pp.draft_action('start', dict(self.body, **change))
        for data in [[], {}, {'token': []}]:
            with self.assertRaises(ValueError):
                pp.draft_action('preview', data)

    def test_allowlisted_design_and_exact_model(self):
        for bad in [dict(no_face=True), dict(self.profile, pin='</svg>'), dict(self.profile, iris='url(x)')]:
            with self.assertRaises(ValueError):
                pp._validated(bad)
        data = json.dumps(dict(self.profile, extra='<script>'))
        with patch.object(pp.llm, 'chat_complete', return_value=(data, self.receipt)):
            self.assertEqual(pp.design(self.raw, '')[0], self.profile)
        for change in [dict(provider='other'), dict(actual_model='other'), dict(finish_reason='length')]:
            with patch.object(pp.llm, 'chat_complete', return_value=(data, dict(self.receipt, **change))):
                with self.assertRaises(RuntimeError):
                    pp.design(self.raw, '')

    def draft(self, failure=None):
        with patch.object(pp, 'design', return_value=(self.profile, self.receipt), side_effect=failure):
            key = pp.draft_action('start', self.body)['token']
            self.addCleanup(pp._forget, key)
            for _ in range(500):
                with pp._LOCK:
                    if pp._DRAFTS[key]['status'] != 'drawing':
                        return dict(token=key)
                time.sleep(.02)
        self.fail('worker timeout')

    def test_preview_confirm_share_and_deduplicate(self):
        key = self.draft()
        sha = pp._DRAFTS[key['token']]['sha']
        confirm = dict(key, sha=sha, confirmed=True)
        with self.assertRaises(ValueError):
            pp.draft_action('confirm', confirm)
        result = pp.draft_action('preview', key)
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(pp.llm.sha256_text(result['svg']), sha)
        self.assertNotIn('profile', result)
        film = dict(key, sha=sha, scene='plum', motion='nod', share=True, svg='untrusted')
        with self.assertRaises(ValueError):
            pp.submit(film, self.enqueue)
        for change in [dict(sha='stale'), dict(confirmed=1)]:
            with self.assertRaises(ValueError):
                pp.draft_action('confirm', dict(confirm, **change))
        pp.draft_action('confirm', confirm)
        for change in [dict(scene='bad'), dict(motion=[]), dict(share=1), dict(sha='stale')]:
            with self.assertRaises(ValueError):
                pp.submit(dict(film, **change), self.enqueue)
        self.enqueue.assert_not_called()
        self.assertEqual(pp.submit(film, self.enqueue), pp.submit(film, self.enqueue))
        self.enqueue.assert_called_once()
        cfg, frozen = self.enqueue.call_args.kwargs['portrait']
        self.assertEqual(frozen['svg'], result['svg'])
        self.assertEqual(cfg['portrait_sha256'], sha)
        for secret in [key['token'], self.body['note'], self.body['image_b64'], 'hairColor', 'untrusted']:
            self.assertNotIn(secret, json.dumps([cfg, self.enqueue.call_args.args]))
        pp.submit(dict(film, scene='night'), self.enqueue)
        self.assertEqual(self.enqueue.call_count, 2)
        pp.draft_action('discard', key)
        with self.assertRaises(ValueError):
            pp.submit(film, self.enqueue)

    def test_redacted_failure_and_expiry(self):
        key = self.draft(RuntimeError('private details'))
        result = pp.draft_action('preview', key)
        self.assertEqual(result['status'], 'failed')
        self.assertNotIn('private', str(result))
        with patch.object(pp.time, 'monotonic', return_value=float('inf')):
            with self.assertRaises(ValueError):
                pp.draft_action('preview', key)
        self.assertNotIn(key['token'], pp._DRAFTS)

    def test_all_combinations_reuse_the_same_character(self):
        def proof(profile, scene, motion):
            return pp.proof(pp.program(self.art, profile, scene, motion))
        proofs = {proof(self.profile, s, m) for s in pp.SCENES for m in pp.MOTIONS}
        self.assertEqual(len(proofs), 1)
        other = proof(dict(self.profile, hair='waves', glasses='none'), 'plum', 'nod')
        self.assertNotIn(other, proofs)
        with patch.object(pp.creative, 'render') as render, tempfile.TemporaryDirectory() as folder:
            cfg = dict(scene='plum', motion='nod', portrait_sha256=pp.llm.sha256_text(other))
            frozen = dict(art=self.art, profile=self.profile, svg=other)
            with self.assertRaisesRegex(RuntimeError, '确认版本'):
                pp.run('', frozen, cfg, Path(folder), Mock())
            render.assert_not_called()

    def test_host_and_content_guards(self):
        class Handler(web.StudioHandler):
            def log_message(self, *args):
                pass
        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                host = '127.0.0.1:' + str(server.server_port)
                for origin, body, expected in [('http://other', '{}', 403), ('http://'+host, '[]', 400),
                                                ('http://'+host, 'x'*4097, 413)]:
                    conn = HTTPConnection(host, timeout=5)
                    conn.request('POST', '/api/paper-portrait/confirm', body,
                                 headers={'Origin': origin, 'Content-Type': 'application/json', 'Connection': 'close'})
                    response = conn.getresponse()
                    response.read()
                    self.assertEqual(response.status, expected)
                    conn.close()
            finally:
                server.shutdown()

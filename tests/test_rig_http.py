"""Exercise binary uploads through the public Studio server using a simulated model response."""
import http.client
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from motion import settings
from studio import web, rig_api


class RigHttpTests(unittest.TestCase):
    def test_server_consent_and_provider(self):
        data = io.BytesIO()
        Image.new("RGBA", (150, 300), (45, 123, 255, 0)).save(data, "PNG")
        body = data.getvalue()
        with web.ThreadingHTTPServer(("127.0.0.1",0), web.StudioHandler) as server, \
                tempfile.TemporaryDirectory() as tmp, patch.object(settings,"ROOT",Path(tmp)), \
                patch.dict(os.environ, {}, clear=True), patch.object(rig_api,"completion") as send:
            Path(tmp,".env").write_text("OPENAI_API_KEY=local-test-secret")
            web.load_env()
            threading.Thread(target=server.serve_forever, daemon=True).start()
            host = "127.0.0.1:" + str(server.server_port)

            def post(headers):
                client = http.client.HTTPConnection(host,timeout=10)
                try:
                    client.request("POST", "/api/auto-rig", body, {
                        "Content-Type":"application/octet-stream", "Origin":"http://" + host, **headers})
                    reply = client.getresponse()
                    raw = reply.read()
                    self.assertNotIn(b"local-test-secret",raw)
                    return reply.status,json.loads(raw)
                finally:
                    client.close()
            try:
                with patch("studio.rig_service.analyze_upload",return_value={"pose":"local"}) as local:
                    self.assertEqual(post({}), (200, {"pose":"local"}))
                    local.assert_called_once_with(body)
                headers = {"X-Pose-Provider":"openai"}
                self.assertEqual(post(headers)[0],422)
                self.assertEqual(post({"Origin":"https://example.org"})[0],403)
                send.assert_not_called()
                pose = dict(kind="human",box=[40,20,900,970],
                            points=[[100+30*i,50+45*i,200] for i in range(17)])
                model = rig_api.PROVIDERS["openai"].model
                send.return_value = json.dumps(dict(model=model,choices=[
                    dict(finish_reason="stop",message=dict(content=json.dumps(pose)))])).encode()
                status, result = post({**headers,"X-Image-Consent":"yes"})
                self.assertEqual(status,200)
                self.assertEqual(result["pose"],model)
                self.assertIn("rig.json",result)
                self.assertEqual(send.call_args.args[1],"local-test-secret")
                self.assertTrue(result["warnings"])
                self.assertNotIn("preview.mp4",result)
            finally:
                server.shutdown()

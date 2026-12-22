import io
import json
import os
import unittest
from unittest.mock import patch

from PIL import Image
from studio import rig_api, rig_service


class PublicRigTests(unittest.TestCase):
    @patch("studio.rig_api.request_pose")
    def test_requires_consent_and_explicit_keys(self, pose):
        for provider, permit, error in [
            ("custom",True,ValueError), ("openai", False, ValueError),
            ("openrouter", True, rig_service.RigUnavailable),
        ]:
            with patch.dict(os.environ, {}, clear=True), self.assertRaises(error):
                rig_service.analyze_api(b"x",provider,permit)
        pose.assert_not_called()

    @patch("studio.auto_rig.detect", side_effect=AssertionError)
    @patch("studio.rig_api.completion")
    def test_approved_provider_only(self, completion, local):
        buf = io.BytesIO()
        Image.new("RGBA",(150,300),(45,123,255,0)).save(buf, "PNG")
        for provider, route in rig_api.PROVIDERS.items():
            with self.subTest(provider=provider), patch.dict(os.environ, {route.key:"test-value"}, clear=True):
                with self.assertRaises(rig_service.RigUnavailable):
                    completion.return_value=b'{"model":"mismatch"}'
                    rig_service.analyze_api(buf.getvalue(),provider,True)
                data=dict(kind="human",box=[40,20,900,970],points=[[100+30*i,50+45*i,200] for i in range(17)])
                completion.return_value=json.dumps({"model":route.model,"choices":[dict(finish_reason="stop",message={"content":json.dumps(data)})]}).encode()
                out=rig_service.analyze_api(buf.getvalue(),provider,True)
                self.assertEqual(out["pose"],route.model)
                self.assertIn("rig.json",out)
                self.assertNotIn("test-value",json.dumps(out))
                self.assertTrue(out["warnings"])
        local.assert_not_called()

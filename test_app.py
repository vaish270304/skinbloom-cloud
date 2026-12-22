import io
import os
import unittest
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
import httpx
import app

ID = "7d199ab0-55e4-4e5d-aba9-40659ac8a5a0"
def photo():
    b = io.BytesIO()
    Image.new("RGB", (32,32)).save(b, format="PNG")
    return b.getvalue()

class CloudTests(unittest.TestCase):
    def setUp(self):
        app.state.update(ready=True, models={k: {"ready":True} for k in app.CLASSES})
        app.limits.clear()
        self.client = TestClient(app.app)
        self.env = patch.dict(os.environ, {"SUPABASE_URL":"https://example.supabase.co",
                          "SUPABASE_PUBLISHABLE_KEY":"sb_publishable_test",
                          "SUPABASE_SERVICE_ROLE_KEY":"sb_secret_test"})
        self.env.start()
    def tearDown(self):
        self.env.stop()
        self.client.close()
    def test_health(self):
        self.assertTrue(self.client.get("/api/health").json()["ready"])
    def test_no_auth(self):
        r=self.client.post("/api/scans/analyse",data={"consent":"true"},files={"photo":("scan.png",photo(),"image/png")})
        self.assertEqual(r.status_code,401)
    def test_consent(self):
        r=self.client.post("/api/scans/analyse",data={"consent":"false"},files={"photo":("scan.png",photo(),"image/png")},headers={"Authorization":"Bearer session"})
        self.assertEqual(r.status_code,400)
    def test_scan_contract(self):
        calls=[]
        async def authorize(*args): return ID
        async def save(client,base,key,user,raw,mime,results):
            calls.append((user,mime,len(results)))
            return True
        def fake_model(name,tensor):
            self.assertEqual(tensor.shape,(1,3,224,224))
            return {"concern":name,"label":"uncertain","model_version":"test"}
        with patch.object(app,"authenticated_user",authorize),patch.object(app,"infer_one",fake_model),patch.object(app,"persist_scan",save):
            r=self.client.post("/api/scans/analyse",data={"consent":"true"},files={"photo":("scan.png",photo(),"image/png")},headers={"Authorization":"Bearer session"})
        self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()["saved"])
        self.assertEqual(calls,[(ID,"image/png",2)])
    def test_storage_headers(self):
        self.assertEqual(app.admin_headers("sb_secret_test"),{"apikey":"sb_secret_test"})
        self.assertEqual(app.admin_headers("legacy"),{"apikey":"legacy","Authorization":"Bearer legacy"})

if __name__ == "__main__":
    unittest.main()

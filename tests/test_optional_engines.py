import io,json,os,struct,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import optional_engines as engine

def valid_glb(path,doc=None):
    doc=doc or {"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
                "accessors":[{"count":3}],"materials":[{}], "textures":[{}]}
    data=json.dumps(doc).encode(); data+=b" "*((-len(data))%4)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,20+len(data))+struct.pack("<I4s",len(data),b"JSON")+data)

class OptionalTests(unittest.TestCase):
    def test_disabled_engines(self):
        with patch.dict(os.environ,{},clear=True):
            for name in engine.ENGINES:
                self.assertFalse(engine.status(name)["available"])
                self.assertFalse(engine.status(name)["inference_verified"])
    def test_local_config_and_fake_worker_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); repo=root/"source"; (repo/"sf3d").mkdir(parents=True)
            weights=root/"weights";weights.mkdir()
            for f in ("config.yaml","model.safetensors"): (weights/f).write_bytes(b"fixture")
            py=root/"python";py.touch(); out=root/"result";out.mkdir(); valid_glb(out/"model.glb")
            config={"FORGE3D_SF3D_ENABLE":"1","FORGE3D_SF3D_PYTHON":str(py),
                    "FORGE3D_SF3D_REPO":str(repo),"FORGE3D_SF3D_MODEL":str(weights)}
            with patch.dict(os.environ,config,clear=True),patch.object(engine.subprocess,"run") as run:
                run.side_effect=[Mock(returncode=0,stdout='{"ok":true,"device":"cpu","message":"probe mocked"}'),Mock(returncode=0,stdout='{"ok":true,"seconds":1.0}')]
                result=engine.generate("sf3d",root/"image.png",out)
                self.assertEqual(result["device"],"cpu");self.assertFalse(result["visual_approval"])
                self.assertEqual(result["mesh_count"],1)
                self.assertEqual(run.call_count,2)
                self.assertIn("generate",run.call_args.args[0])
    def test_glb_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.glb"
            p.write_bytes(b"fake"); self.assertRaises(ValueError,engine.glb_metadata,p)
            valid_glb(p,{"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"images":[{"uri":"texture.png"}]})
            self.assertRaises(ValueError,engine.glb_metadata,p)
            valid_glb(p);self.assertEqual(engine.glb_metadata(p)["mesh_count"],1)
    def test_api_rejects_unavailable(self):
        from fastapi.testclient import TestClient
        from PIL import Image
        import server
        with patch.dict(os.environ,{},clear=True):
            with TestClient(server.app) as client:
                health=client.get("/api/health").json()["engines"]
                for name in engine.ENGINES:
                    self.assertFalse(health[name]["available"])
                self.assertTrue(health["procedural"]["available"])
                buf=io.BytesIO();Image.new("RGB",(32,32),"white").save(buf,format="PNG")
                with patch.object(server,"new_job") as new:
                    for e in engine.ENGINES:
                        rsp=client.post("/api/generate/image-to-3d",data={"engine_mode":e},files={"image":("test.png",buf.getvalue(),"image/png")})
                        self.assertEqual(rsp.status_code,503,rsp.text)
                    new.assert_not_called()
if __name__=="__main__":unittest.main()

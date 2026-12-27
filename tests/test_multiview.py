import asyncio, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient
import server
from character_fit import extract
from character_views import register_explicit, fit_depth, align_back
from reference_views import EXTRA_ROLES, load_manifest, MAX_VIEWS

def figure(kind, color):
    im = Image.new("RGBA", (220,260), (255,255,255,0))
    d = ImageDraw.Draw(im)
    if kind == "front":
        d.ellipse((84,22,136,74), fill=color)
        d.rectangle((96,67,124,97), fill=color)
        d.polygon([(72,82),(148,82),(159,153),(139,169),(139,236),(112,236),(110,170),(108,236),(81,236),(81,169),(61,153)], fill=color)
    elif kind == "profile":
        d.ellipse((91,22,130,74),fill=color)
        d.rectangle((100,68,123,100),fill=color)
        d.polygon([(91,84),(129,84),(135,148),(126,170),(126,232),(140,236),(98,236),(96,166),(86,143)],fill=color)
    else: # incompatible silhouette
        d.ellipse((35,22,180,237),fill=color)
    return im

class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        figure("front",(40,30,70,255)).save(self.root/"front.png")
        figure("front",(180,30,60,255)).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(self.root/"back.png")
        figure("profile",(30,160,90,255)).save(self.root/"profile.png")
        figure("bad",(20,20,20,255)).save(self.root/"bad.png")
    def tearDown(self): self.tmp.cleanup()
    def test_real_alpha_segmentation_registration_and_depth(self):
        im, mask, source=extract(self.root/"front.png")
        report=source.copy()
        refs={"back":self.root/"back.png","profile_right":self.root/"profile.png",
              "front_threequarter_right":self.root/"bad.png"}
        views=register_explicit(mask,source,refs,report)
        self.assertIsNotNone(views,report)
        self.assertEqual(report["views"]["layout"],"labeled_front_back_profile")
        self.assertGreaterEqual(report["views"]["silhouette_iou"],.76)
        reg=report["reference_registration"]
        self.assertEqual(reg["used_for_geometry"],["front","profile_right"])
        self.assertEqual(reg["used_for_texture"],["front","back","profile_right"])
        self.assertEqual(reg["retained_only"],["front_threequarter_right"])
        # Invoke the real downstream functions, not a mocked registration.
        h,w=mask.shape
        contour=np.pad(mask,((3,3),(0,0)))
        front=np.where(contour,25.,0.);back=np.where(contour,-25.,0.)
        baseline=front.copy()
        fit_depth(views,contour,front,back)
        self.assertTrue(np.isfinite(front).all())
        self.assertGreater(np.max(np.abs(front-baseline)), .1)
        actual=align_back(views,mask)
        self.assertEqual(actual.size,im.size)
        rgb=np.asarray(actual)[mask]
        self.assertGreater(float(rgb[:,0].mean()),float(rgb[:,1].mean())+50)
    def test_incompatible_and_missing_views_do_not_promote(self):
        _,mask,source=extract(self.root/"front.png")
        for refs in ({"back":self.root/"bad.png","profile_right":self.root/"profile.png"},
                     {"profile_right":self.root/"profile.png"},
                     {"back":self.root/"back.png","profile_right":self.root/"bad.png"}):
            report=source.copy()
            self.assertIsNone(register_explicit(mask,source,refs,report))
            self.assertNotIn("views",report)
            self.assertEqual(report["reference_registration"]["status"],"front_only")
            self.assertEqual(report["reference_registration"]["used_for_geometry"],["front"])
    def test_manifest_rejects_external_paths(self):
        manifest=self.root/"manifest.json"
        manifest.write_text(json.dumps({"schema":1,"views":{"back":"../outside.png"}}))
        with self.assertRaises(ValueError):load_manifest(manifest)

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        buf=io.BytesIO();figure("front",(40,30,70,255)).save(buf,format="PNG");cls.png=buf.getvalue()
    def file(self,key):return (key,("sample.png",self.png,"image/png"))
    def test_eight_slots_store_real_files_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server,"JOBS_DIR",Path(tmp)), patch.object(server,"new_job",return_value={"id":"api-test"}) as new, patch.object(server.threading,"Thread") as worker:
            with TestClient(server.app) as c:
                files=[self.file("image"),*[self.file("view_"+role) for role in EXTRA_ROLES]]
                r=c.post("/api/generate/image-to-3d",files=files,data={"engine_mode":"auto"})
                self.assertEqual(r.status_code,200,r.text)
                self.assertEqual(len(r.json()["references"]["uploaded"]),MAX_VIEWS)
                manifest=Path(tmp)/"api-test"/"reference_manifest.json"
                refs=load_manifest(manifest)
                self.assertEqual(set(refs),set(EXTRA_ROLES))
                self.assertTrue(all(p.read_bytes()==self.png for p in refs.values()))
                self.assertEqual((manifest.parent/"input.png").read_bytes(),self.png)
                self.assertEqual(worker.call_args.kwargs["args"][-1],manifest)
                worker.return_value.start.assert_called_once()
    def test_duplicate_unknown_invalid_and_limits(self):
        with patch.object(server,"new_job") as new, TestClient(server.app) as c:
            valid=[self.file("image")]
            bad=[
                valid+[self.file("view_back"),self.file("view_back")],
                valid+[self.file("view_"+role) for role in EXTRA_ROLES]+[self.file("view_overflow")],
                valid+[("view_back",("bad.png",b"not an image","image/png"))]
            ]
            for files in bad:
                r=c.post("/api/generate/image-to-3d",files=files)
                self.assertEqual(r.status_code,400,r.text)
            with patch.object(server,"MAX_IMAGE_BYTES",8):
                r=c.post("/api/generate/image-to-3d",files=valid)
                self.assertEqual(r.status_code,400)
            with patch.object(server,"MAX_TOTAL_BYTES",len(self.png)+1):
                r=c.post("/api/generate/image-to-3d",files=valid+[self.file("view_back")])
                self.assertEqual(r.status_code,400)
            new.assert_not_called()
    def test_single_view_legacy_and_single_engine_metadata(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server,"JOBS_DIR",Path(tmp)), patch.object(server,"new_job",return_value={"id":"legacy"}), patch.object(server.threading,"Thread") as worker, TestClient(server.app) as c:
            r=c.post("/api/generate/image-to-3d",files=[self.file("image")],data={"engine_mode":"heightmap"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(len(worker.call_args.kwargs["args"]),6)
            r=c.post("/api/generate/image-to-3d",files=[self.file("image"),self.file("view_back")],data={"engine_mode":"heightmap"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()["references"]["status"],"single_image_engine")
            self.assertEqual(r.json()["references"]["retained_only"],["back"])

if __name__=="__main__":unittest.main()

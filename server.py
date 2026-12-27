import os
import sys
import json
import time
import uuid
import math
import random
import sqlite3
import threading
import traceback
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

# local deps (installed into ./pydeps to avoid C: disk pressure)
# Only use pydeps for the base/system interpreter. A venv (like .venv312) has its own deps.
PYDEPS = Path(__file__).resolve().parent / "pydeps"
_in_venv = getattr(sys, "base_prefix", sys.prefix) != sys.prefix
if PYDEPS.exists() and not _in_venv:
    sys.path.insert(0, str(PYDEPS))

# Keep heavy model caches off C: by default.
_cache_root = (Path(__file__).resolve().parent / "tmp").resolve()
os.environ.setdefault("HF_HOME", str(_cache_root / "hf"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_cache_root / "hf" / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(_cache_root / "hf" / "transformers"))
os.environ.setdefault("TORCH_HOME", str(_cache_root / "torch"))
os.environ.setdefault("U2NET_HOME", str(_cache_root / "u2net"))
for _p in [os.environ["HF_HOME"], os.environ["HUGGINGFACE_HUB_CACHE"], os.environ["TRANSFORMERS_CACHE"], os.environ["TORCH_HOME"], os.environ["U2NET_HOME"]]:
    Path(_p).mkdir(parents=True, exist_ok=True)


from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Body, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from optional_engines import ENGINES as OPTIONAL_ENGINES, status as optional_status, generate as optional_generate
from reference_views import (EXTRA_ROLES, CHARACTER_MODES, MAX_VIEWS, MAX_IMAGE_BYTES,
                             MAX_TOTAL_BYTES, MAX_PIXELS, role_summary, load_manifest)

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
JOBS_DIR = ROOT / "jobs"
STATIC_DIR = ROOT / "static"
DB_PATH = ROOT / "forge3d.db"
VENDOR_TRIPOSR = Path(os.environ.get("TRIPOSR_PATH", ROOT / "vendor" / "TripoSR")).resolve()

for p in (OUTPUTS, JOBS_DIR, STATIC_DIR):
    p.mkdir(parents=True, exist_ok=True)

if VENDOR_TRIPOSR.exists():
    sys.path.insert(0, str(VENDOR_TRIPOSR))

app = FastAPI(title="Forge3D", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = None
DEVICE = None
REMBG_SESSION = None
MODEL_LOCK = threading.Lock()


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            type TEXT,
            engine TEXT,
            status TEXT,
            message TEXT,
            input_json TEXT,
            result_json TEXT,
            created_at REAL,
            updated_at REAL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


def row_to_dict(row) -> Dict[str, Any]:
    if not row:
        return {}
    d = dict(row)
    for k in ("input_json", "result_json"):
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except Exception:
                d[k] = {}
        else:
            d[k] = {}
    return d


def upsert_job(job: Dict[str, Any]):
    conn = db()
    conn.execute(
        """
        INSERT INTO jobs (id,type,engine,status,message,input_json,result_json,created_at,updated_at)
        VALUES (:id,:type,:engine,:status,:message,:input_json,:result_json,:created_at,:updated_at)
        ON CONFLICT(id) DO UPDATE SET
            type=excluded.type, engine=excluded.engine, status=excluded.status, message=excluded.message,
            input_json=excluded.input_json, result_json=excluded.result_json,
            created_at=excluded.created_at, updated_at=excluded.updated_at
        """,
        {
            "id": job["id"],
            "type": job.get("type"),
            "engine": job.get("engine"),
            "status": job.get("status"),
            "message": job.get("message"),
            "input_json": json.dumps(job.get("input") or {}, ensure_ascii=False),
            "result_json": json.dumps(job.get("result") or {}, ensure_ascii=False),
            "created_at": job.get("created_at"),
            "updated_at": job.get("updated_at"),
        },
    )
    conn.commit()
    conn.close()


def get_job(job_id: str) -> Dict[str, Any]:
    conn = db()
    row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="job not found")
    return row_to_dict(row)


def update_job(job_id: str, **patch):
    job = get_job(job_id)
    cur = {
        "id": job["id"],
        "type": job.get("type"),
        "engine": job.get("engine"),
        "status": job.get("status"),
        "message": job.get("message"),
        "input": job.get("input_json") or {},
        "result": job.get("result_json") or {},
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
    }
    if "input" in patch and isinstance(patch["input"], dict):
        cur["input"].update(patch.pop("input"))
    if "result" in patch and isinstance(patch["result"], dict):
        cur["result"].update(patch.pop("result"))
    cur.update(patch)
    cur["updated_at"] = time.time()
    upsert_job(cur)
    return get_job(job_id)


def new_job(job_type: str, engine: str, inp: dict) -> Dict[str, Any]:
    job = {
        "id": uuid.uuid4().hex[:12],
        "type": job_type,
        "engine": engine,
        "status": "queued",
        "message": "Na fila...",
        "input": inp or {},
        "result": {},
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    upsert_job(job)
    return job


# ---------------- Local image->3D engine (TripoSR, MIT) ----------------

def _load_local_model():
    global MODEL, DEVICE, REMBG_SESSION
    with MODEL_LOCK:
        if MODEL is not None:
            return MODEL
        try:
            import torch
            from tsr.system import TSR
        except Exception as e:
            raise RuntimeError(
                "Motor local de reconstrução (TripoSR) indisponível neste runtime. "
                f"Detalhe: {e}"
            )

        # memory/thread safety on small machines
        for k, v in {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}.items():
            os.environ.setdefault(k, v)
        try:
            torch.set_num_threads(1)
        except Exception:
            pass

        DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
        # keep HF/torch caches on G:
        os.environ.setdefault("HF_HOME", str((ROOT / "tmp" / "hf").resolve()))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str((ROOT / "tmp" / "hf" / "hub").resolve()))
        os.environ.setdefault("TORCH_HOME", str((ROOT / "tmp" / "torch").resolve()))

        MODEL = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        try:
            MODEL.renderer.set_chunk_size(8192)
        except Exception:
            pass
        MODEL.to(DEVICE)
        MODEL.eval()

        # rembg is optional. Never block TripoSR load on rembg model download.
        REMBG_SESSION = None
        if os.environ.get("FORGE3D_ENABLE_REMBG", "0") == "1":
            try:
                import rembg
                providers = None
                try:
                    import onnxruntime as ort
                    avail = set(ort.get_available_providers())
                    if "CPUExecutionProvider" in avail:
                        providers = ["CPUExecutionProvider"]
                except Exception:
                    providers = None
                REMBG_SESSION = rembg.new_session(providers=providers) if providers else rembg.new_session()
            except Exception:
                REMBG_SESSION = None
        return MODEL


def _run_heightmap_fallback(job_id: str, image_path: Path, remove_bg: bool, mc_resolution: int):
    from heightmap_engine import image_to_heightmap_mesh
    out_dir = OUTPUTS / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_path = out_dir / "model.obj"
    grid = int(max(96, min(320, int(mc_resolution))))
    depth = 0.46
    stats = image_to_heightmap_mesh(str(image_path), str(obj_path), max_grid=grid, depth_scale=depth, remove_bg=remove_bg, mode="pillow")
    preview_path = out_dir / "input.png"
    texture_source = out_dir / "texture_source.png"
    try:
        from PIL import Image
        src = Image.open(image_path).convert("RGBA")
        src.save(preview_path)
        # save a cropped/alpha-aware texture source for projection
        try:
            from heightmap_engine import _try_import_rembg_session, _remove_bg_rembg, _remove_bg_simple, _crop_to_subject
            if remove_bg:
                session = _try_import_rembg_session() if os.environ.get("FORGE3D_ENABLE_REMBG","0") == "1" else None
                if session is not None:
                    tex = _remove_bg_rembg(src, session=session)
                else:
                    tex = _remove_bg_simple(src)
                tex = _crop_to_subject(tex, pad=0.04)
                tex.save(texture_source)
            else:
                src.save(texture_source)
        except Exception:
            src.save(texture_source)
    except Exception:
        pass

    # Optional polish/texturing with trimesh (if available in current runtime)
    glb_url = None
    ply_url = None
    verts = stats.get("vertices")
    faces_n = stats.get("faces")
    try:
        import trimesh
        from mesh_post import export_mesh
        mesh = trimesh.load(str(obj_path), force='mesh')
        src_img = None
        try:
            from PIL import Image
            if texture_source.exists():
                src_img = Image.open(texture_source).convert('RGBA')
            elif preview_path.exists():
                src_img = Image.open(preview_path).convert('RGBA')
        except Exception:
            src_img = None
        estats = export_mesh(mesh, out_dir, basename='model', source_image=src_img, texture_size=1024)
        glb_path = Path(estats['glb']) if estats.get('glb') else None
        ply_path = Path(estats['ply']) if estats.get('ply') else None
        glb_url = f"/api/jobs/{job_id}/file/{glb_path.name}" if glb_path and glb_path.exists() else None
        ply_url = f"/api/jobs/{job_id}/file/{ply_path.name}" if ply_path and ply_path.exists() else None
        verts = estats.get('vertices', verts)
        faces_n = estats.get('faces', faces_n)
    except Exception:
        pass

    update_job(
        job_id,
        status="done",
        message="Prévia em relevo. A reconstrução 3D falhou.",
        result={
            "obj_url": f"/api/jobs/{job_id}/file/model.obj",
            "glb_url": glb_url,
            "ply_url": ply_url,
            "preview_url": f"/api/jobs/{job_id}/file/input.png" if preview_path.exists() else None,
            "engine": "heightmap_pro",
            "visual_approval": False,
            "quality": "relief_only",
            "vertices": verts,
            "faces": faces_n,
            "textured": bool(glb_url),
        },
    )


_image_slot = threading.Semaphore(1)


def _run_image_to_3d(job_id: str, image_path: Path, remove_bg: bool, foreground_ratio: float, mc_resolution: int, engine_mode: str = "auto", reference_manifest: Optional[Path] = None):
    import subprocess
    with _image_slot:
        try:
            engine_mode = (engine_mode or "auto").strip().lower()
            update_job(job_id, status="processing", message="Analisando imagem (vis?o computacional local)...")
            out = OUTPUTS / job_id
            out.mkdir(parents=True, exist_ok=True)
            refs = load_manifest(reference_manifest) if reference_manifest else {}
            if refs:
                registration = role_summary(refs, engine_mode)
                if engine_mode in CHARACTER_MODES:
                    registration.update(status="front_only_fallback", reason="Motor por vistas ainda não confirmou o registro; extras preservadas.")
                update_job(job_id, result={"reference_registration": registration})
            if engine_mode in OPTIONAL_ENGINES:
                from PIL import Image, ImageOps
                from heightmap_engine import _remove_bg_simple
                with Image.open(image_path) as source:
                    image=ImageOps.exif_transpose(source).convert("RGBA")
                    image.thumbnail((1536,1536),Image.Resampling.LANCZOS)
                    if remove_bg:
                        image=_remove_bg_simple(image)
                    ref=out/"optional-input.png"
                    image.save(ref)
                update_job(job_id,status="processing",message=f"Reconstruindo com {OPTIONAL_ENGINES[engine_mode]}...")
                result=optional_generate(engine_mode,ref,out)
                result.update({"glb_url":f"/api/jobs/{job_id}/file/model.glb",
                   "obj_url":None,"quality_note":"GLB exportado; valide a fidelidade visual. Rig/animação não gerados por este motor."})
                if (out/"points.ply").is_file():result["ply_url"]=f"/api/jobs/{job_id}/file/points.ply"
                update_job(job_id,status="done",message="GLB criado; revisão visual pendente.",result=result)
                return
            py = ROOT / ".venv312" / "Scripts" / "python.exe"
            src_for_mode = image_path
            sheet_detected = False

            # CV pre-pass: detect sheet/multi-view and optionally isolate a subject.
            # For AUTO/character modes on a sheet we keep the FULL sheet so character_volume
            # can register front/back/side views (best fidelity). We never auto-route to
            # the fixed swordsman template.
            if not refs and py.exists() and (ROOT / "sheet_model.py").exists() and engine_mode in ("auto","humanoid","creature","universal","triposr","heightmap","swordsman_template","sheet_swordsman"):
                try:
                    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
                    proc = subprocess.run([str(py), "-B", str(ROOT / "sheet_model.py"), str(image_path), str(out)],
                                          env=env, cwd=ROOT, capture_output=True, encoding="utf-8",
                                          errors="replace", timeout=300)
                    if proc.returncode == 0 and proc.stdout.strip():
                        sheet_report = json.loads(proc.stdout.strip().splitlines()[-1])
                        if sheet_report.get("engine") == "isolated_subject" and (out / "subject.png").exists():
                            src_for_mode = out / "subject.png"
                            update_job(job_id, status="processing", message="Vis?o detectou personagem/objeto; usando recorte real para reconstru??o...", input={"isolated_subject": True, "engine_mode": engine_mode})
                        elif sheet_report.get("engine") == "sheet_swordsman":
                            sheet_detected = True
                            if engine_mode in ("triposr", "heightmap"):
                                # Single-object neural/heightmap path needs one clean view crop.
                                try:
                                    from PIL import Image
                                    import numpy as _np
                                    from scipy import ndimage as _nd
                                    with Image.open(image_path) as _im:
                                        _src = _im.convert("RGB")
                                        w, h = _src.size
                                        scale = min(1.0, 1024.0 / max(w, h))
                                        sw, sh = max(1, int(w*scale)), max(1, int(h*scale))
                                        small = _src.resize((sw, sh), Image.Resampling.LANCZOS)
                                        a = _np.asarray(small).astype(_np.int16)
                                        mask = a.min(axis=2) < 245
                                        lab, n = _nd.label(mask)
                                        crop_box = None
                                        if n > 0:
                                            objs = _nd.find_objects(lab)
                                            sizes = _nd.sum(mask, lab, range(1, n+1))
                                            best = None
                                            for i, sl in enumerate(objs, start=1):
                                                if sl is None:
                                                    continue
                                                ys, xs = sl
                                                y0,y1,x0,x1 = ys.start, ys.stop, xs.start, xs.stop
                                                bw,bh = x1-x0, y1-y0
                                                area = float(sizes[i-1])
                                                if bh < sh*0.28 or bw < sw*0.05 or area < (sw*sh)*0.005:
                                                    continue
                                                left_bias = 1.0 + 0.35 * max(0.0, 1.0 - (x0 / max(1, sw)))
                                                height_bias = 1.0 + 0.20 * min(1.0, bh / max(1, sh))
                                                score = area * left_bias * height_bias
                                                cand = (score, x0, y0, x1, y1)
                                                if best is None or cand[0] > best[0]:
                                                    best = cand
                                            if best is not None:
                                                _, x0,y0,x1,y1 = best
                                                inv = 1.0 / scale
                                                pad_x, pad_y = int(0.03*w), int(0.02*h)
                                                crop_box = (max(0, int(x0*inv)-pad_x), max(0, int(y0*inv)-pad_y),
                                                            min(w, int(x1*inv)+pad_x), min(h, int(y1*inv)+pad_y))
                                        if crop_box is None:
                                            crop_box = (int(w*0.02), int(h*0.18), int(w*0.42), int(h*0.92))
                                        crop = _src.crop(crop_box).convert("RGBA")
                                    crop_path = out / "auto_front_crop.png"
                                    crop.save(crop_path)
                                    src_for_mode = crop_path
                                    update_job(job_id, status="processing", message="Prancha detectada; recorte frontal real para reconstru??o single-view...", input={"sheet_detected": True, "engine_mode": engine_mode, "front_crop": list(crop_box)})
                                except Exception:
                                    pass
                            else:
                                # auto/character modes: keep FULL sheet for multi-view registration.
                                update_job(job_id, status="processing", message="Prancha multi-view detectada; tentando reconstru??o por vistas (sem template fixo)...", input={"sheet_detected": True, "engine_mode": engine_mode, "multiview": True})
                except Exception:
                    # CV assist is optional; continue with original image
                    pass

            # Explicit template mode only (never auto). Useful only for compatible swordsman sheets.
            if engine_mode in ("swordsman_template", "sheet_swordsman") and py.exists() and (ROOT / "sheet_model.py").exists():
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
                proc = subprocess.run([str(py), "-B", str(ROOT / "sheet_model.py"), str(image_path), str(out)],
                                      env=env, cwd=ROOT, capture_output=True, encoding="utf-8",
                                      errors="replace", timeout=600)
                if proc.returncode:
                    raise RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "Falha ao analisar a prancha.")
                report = json.loads(proc.stdout.strip().splitlines()[-1])
                if report["engine"] == "sheet_swordsman":
                    url = f"/api/jobs/{job_id}/file/"
                    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    result = dict(report, glb_url=url+"model.glb", sling_url=url+"sling.glb", combat_url=url+"combat.glb",
                                  reference_url=url+"reference.png", report_url=url+"report.json",
                                  textured=True, quality="template_fit")
                    result["quality_note"] = "Template param?trico (swordsman) ajustado ? prancha. N?o ? reconstru??o 1:1 da anatomia do personagem enviado."
                    update_job(job_id, status="done", engine=report["engine"], message="Modelo template gerado (n?o ? fidelidade 1:1).", result=result)
                    return
                if report.get("engine") == "isolated_subject" and (out / "subject.png").exists():
                    src_for_mode = out / "subject.png"

            # Image-driven character/creature volume engine (local CV: segmentation + pose + depth + texture projection).
            if engine_mode in ("auto", "humanoid", "creature", "universal"):
                if not py.exists():
                    raise RuntimeError("Ambiente Python 3.12 de personagens indispon?vel.")
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
                update_job(job_id, status="processing", message="Ajustando contorno, profundidade, articula??es e textura pela imagem...")
                args = [str(py), "-B", str(ROOT / "character_volume.py"), str(src_for_mode), str(out), engine_mode]
                if refs:
                    args.append(str(reference_manifest))
                proc = subprocess.run(args,
                                      env=env, cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=900)
                if proc.returncode == 0 and proc.stdout.strip():
                    report = json.loads(proc.stdout.strip().splitlines()[-1])
                    url = f"/api/jobs/{job_id}/file/"
                    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    result = dict(report,
                                  glb_url=url + "model.glb",
                                  reference_url=url + "reference.png",
                                  report_url=url + "report.json",
                                  textured=True,
                                  quality="review_required")
                    if report.get("views"):
                        result["quality_note"] = "Reconstru??o local por vistas detectadas (frente/costas/perfil) com textura projetada. Melhor fidelidade que single-view; revise detalhes finos."
                    else:
                        result["quality_note"] = "Reconstru??o local guiada por imagem (segmenta??o + pose + depth + textura projetada). N?o ? 1:1 com Tripo cloud; revise frente/verso."
                    if refs:
                        reg = report.get("reference_registration", {})
                        if reg.get("status") == "registered_three_views":
                            result["quality_note"] = "Frente e perfil usados no ajuste de volume; costas alinhadas e projetadas na textura. Demais vistas ficam guardadas para conferência. Revisão visual obrigatória."
                        else:
                            result["quality_note"] = "Somente frente usada: " + reg.get("reason", "vistas adicionais não registradas.")
                    if sheet_detected and not report.get("views"):
                        result["quality_note"] += " Prancha detectada, mas as vistas n?o foram registradas automaticamente; resultado baseado em vista ?nica."
                    if "sling" in report.get("variants", {}):
                        result.update(sling_url=url + "sling.glb", combat_url=url + "combat.glb")
                    update_job(job_id, status="done", engine=report["engine"], message="Modelo gerado (revis?o visual recomendada).", result=result)
                    return
                # CV volume failed -> for explicit character modes surface error; for auto try neural/heightmap fallback.
                err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()
                cv_err = (err[-1] if err else "Falha no ajuste do personagem.")[:300]
                if engine_mode in ("humanoid", "creature", "universal"):
                    raise RuntimeError(cv_err)
                update_job(job_id, status="processing", message=f"CV volume falhou ({cv_err[:120]}). Tentando fallback...", input={"cv_fallback": cv_err[:300], "engine_mode": engine_mode})

            if engine_mode not in ("auto", "heightmap", "triposr"):
                raise ValueError("Modo de reconstru??o indispon?vel.")

            # Keep the single-subject worker's original memory bound.
            from PIL import Image, ImageOps
            with Image.open(src_for_mode) as im:
                if max(im.size) > 1536 or im.getexif().get(274, 1) != 1:
                    im = ImageOps.exif_transpose(im)
                    im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                    src_for_mode = out / "scaled.png"
                    im.convert("RGBA").save(src_for_mode)

            if engine_mode == "heightmap":
                _run_heightmap_fallback(job_id, src_for_mode, remove_bg, mc_resolution)
                try:
                    job = get_job(job_id)
                    res = (job.get("result_json") or {})
                    if isinstance(res, dict):
                        res["quality_note"] = "Heightmap for?ado (modo r?pido). N?o ? reconstru??o neural completa."
                        update_job(job_id, result=res)
                except Exception:
                    pass
                return

            _run_single_image(job_id, src_for_mode, remove_bg, foreground_ratio, mc_resolution)
        except Exception as exc:
            update_job(job_id, status="error", message=f"Falha na gera??o: {str(exc)[:300]}",
                       result={"visual_approval": False})


def _run_single_image(job_id: str, image_path: Path, remove_bg: bool, foreground_ratio: float, mc_resolution: int):
    # Try full local recon (TripoSR) in an isolated subprocess using .venv312.
    # This avoids torch/numpy ABI conflicts and isolates OOM crashes from the API server.
    recon_err = None
    try:
        update_job(job_id, status="loading_model", message="Carregando motor local neural (TripoSR)...")
        out_dir = OUTPUTS / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        venv_py = ROOT / ".venv312" / "Scripts" / "python.exe"
        worker = ROOT / "tripo_worker.py"
        if not venv_py.exists() or not worker.exists():
            raise RuntimeError("TripoSR worker/venv312 não encontrado.")

        # CPU/RAM-safe cap (4GB free on this machine is common)
        safe_mc = int(max(96, min(256, mc_resolution)))
        safe_fg = float(foreground_ratio)
        cmd = [
            str(venv_py),
            str(worker),
            str(image_path),
            str(out_dir),
            str(safe_mc),
            "true" if remove_bg else "false",
            str(safe_fg),
        ]
        env = os.environ.copy()
        env.setdefault("HF_HOME", str((ROOT / "tmp" / "hf").resolve()))
        env.setdefault("HUGGINGFACE_HUB_CACHE", str((ROOT / "tmp" / "hf" / "hub").resolve()))
        env.setdefault("TRANSFORMERS_CACHE", str((ROOT / "tmp" / "hf" / "transformers").resolve()))
        env.setdefault("TORCH_HOME", str((ROOT / "tmp" / "torch").resolve()))
        env.setdefault("U2NET_HOME", str((ROOT / "tmp" / "u2net").resolve()))
        env.setdefault("TMP", str((ROOT / "tmp").resolve()))
        env.setdefault("TEMP", str((ROOT / "tmp").resolve()))
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")

        import subprocess
        update_job(job_id, status="processing", message="Reconstruindo geometria 3D (TripoSR neural)...")
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60*30)

        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        # parse last JSON line from stdout
        payload = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    payload = json.loads(line)
                    break
                except Exception:
                    continue

        if proc.returncode == 0 and payload and payload.get("ok"):
            obj = Path(payload.get("obj") or "")
            glb = Path(payload.get("glb") or "") if payload.get("glb") else None
            ply = Path(payload.get("ply") or "") if payload.get("ply") else None
            preview = Path(payload.get("preview") or "") if payload.get("preview") else None
            if obj.exists():
                update_job(
                    job_id,
                    status="done",
                    message="Pronto (TripoSR local + polimento/textura).",
                    result={
                        "obj_url": f"/api/jobs/{job_id}/file/{obj.name}",
                        "glb_url": f"/api/jobs/{job_id}/file/{glb.name}" if glb and glb.exists() else None,
                        "ply_url": f"/api/jobs/{job_id}/file/{ply.name}" if ply and ply.exists() else None,
                        "preview_url": f"/api/jobs/{job_id}/file/{preview.name}" if preview and preview.exists() else None,
                        "engine": "triposr_local",
                        "visual_approval": False,
                        "quality": "review_required",
                        "device": payload.get("device"),
                        "timings_sec": payload.get("timings_sec"),
                        "vertices": payload.get("vertices"),
                        "faces": payload.get("faces"),
                        "watertight": payload.get("watertight"),
                        "textured": payload.get("textured"),
                        "bg_removed_with": payload.get("bg_removed_with"),
                        "quality_note": "Reconstrução neural single-image local + textura projetada da imagem (melhor fidelidade visual). Não é idêntico ao Tripo cloud.",
                    },
                )
                return

        # If it failed, capture useful error and fallback.
        err = ""
        if payload and payload.get("error"):
            err = str(payload.get("error"))
        if not err:
            # prefer stderr tail (has traceback) then stdout
            err = ((stderr or "")[-1600:] or (stdout or "")[-1600:] or f"TripoSR worker falhou (code {proc.returncode})")
        raise RuntimeError(err)

    except Exception as e:
        update_job(job_id, status="error", message=f"Falha no TripoSR: {str(e)[:180]}. Relevo disponível como prévia manual.",
                   result={"visual_approval": False, "engine": "triposr_local"})


# ---------------- Procedural 3D asset generator (pure Python) ----------------

Vec3 = Tuple[float, float, float]
Face = Tuple[int, int, int]


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def _vmul(a: Vec3, s: float) -> Vec3:
    return (a[0]*s, a[1]*s, a[2]*s)


def _vlen(a: Vec3) -> float:
    return math.sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])


def _vnorm(a: Vec3) -> Vec3:
    l = _vlen(a) or 1.0
    return (a[0]/l, a[1]/l, a[2]/l)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def write_obj(path: Path, vertices: List[Vec3], faces: List[Face], normals: Optional[List[Vec3]] = None, name: str = "asset"):
    lines = [f"o {name}", f"g {name}"]
    for v in vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    # compute face normals if not provided
    if normals is None:
        normals = []
        for f in faces:
            a, b, c = vertices[f[0]-1], vertices[f[1]-1], vertices[f[2]-1]
            n = _vnorm(_cross(_vsub(b, a), _vsub(c, a)))
            normals.append(n)
        for n in normals:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        for i, f in enumerate(faces, start=1):
            lines.append(f"f {f[0]}//{i} {f[1]}//{i} {f[2]}//{i}")
    else:
        for n in normals:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        for f in faces:
            lines.append(f"f {f[0]} {f[1]} {f[2]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_box(w=1.0, h=1.0, d=1.0) -> Tuple[List[Vec3], List[Face]]:
    x, y, z = w/2, h/2, d/2
    verts = [
        (-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),  # back
        (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z),      # front
    ]
    faces = [
        (1,3,2),(1,4,3),  # back
        (5,6,7),(5,7,8),  # front
        (1,2,6),(1,6,5),  # bottom
        (4,7,3),(4,8,7),  # top
        (1,5,8),(1,8,4),  # left
        (2,3,7),(2,7,6),  # right
    ]
    return verts, faces


def make_cylinder(radius=0.5, height=1.0, segments=24) -> Tuple[List[Vec3], List[Face]]:
    verts: List[Vec3] = []
    faces: List[Face] = []
    top_y, bot_y = height/2, -height/2
    # side vertices
    for i in range(segments):
        a = (2*math.pi*i)/segments
        cx, cz = math.cos(a)*radius, math.sin(a)*radius
        verts.append((cx, bot_y, cz))  # 0..n-1
        verts.append((cx, top_y, cz))  # 1..n-1
    # centers
    bot_center = len(verts) + 1
    verts.append((0.0, bot_y, 0.0))
    top_center = len(verts) + 1
    verts.append((0.0, top_y, 0.0))

    def vid(ring, top):
        return ring*2 + (2 if top else 1)  # 1-based
    for i in range(segments):
        j = (i+1) % segments
        b0, t0, b1, t1 = vid(i, False), vid(i, True), vid(j, False), vid(j, True)
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
        faces.append((bot_center, b1, b0))
        faces.append((top_center, t0, t1))
    return verts, faces


def make_sphere(radius=0.6, segments=20, rings=14) -> Tuple[List[Vec3], List[Face]]:
    verts: List[Vec3] = []
    faces: List[Face] = []
    for y in range(rings+1):
        v = y / rings
        phi = v * math.pi
        for x in range(segments+1):
            u = x / segments
            theta = u * 2 * math.pi
            px = radius * math.sin(phi) * math.cos(theta)
            py = radius * math.cos(phi)
            pz = radius * math.sin(phi) * math.sin(theta)
            verts.append((px, py, pz))
    def idx(y,x): return y*(segments+1)+x+1
    for y in range(rings):
        for x in range(segments):
            a,b,c,d = idx(y,x), idx(y+1,x), idx(y+1,x+1), idx(y,x+1)
            if y != 0:
                faces.append((a,b,d))
            if y != rings-1:
                faces.append((b,c,d))
    return verts, faces


def jitter_rock(base_radius=0.6, seed=0) -> Tuple[List[Vec3], List[Face]]:
    rnd = random.Random(seed)
    verts, faces = make_sphere(base_radius, 18, 12)
    new_verts = []
    for (x, y, z) in verts:
        n = _vnorm((x, y, z))
        j = 0.72 + rnd.random() * 0.55
        yy = y * (0.75 + rnd.random() * 0.2)
        new_verts.append((n[0] * base_radius * j, yy * j, n[2] * base_radius * j))
    return new_verts, faces


def make_plane(w=2.0, d=2.0) -> Tuple[List[Vec3], List[Face]]:
    x, z = w / 2, d / 2
    verts = [(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)]
    faces = [(1, 2, 3), (1, 3, 4)]
    return verts, faces


def make_cone(radius=0.5, height=1.0, segments=20) -> Tuple[List[Vec3], List[Face]]:
    verts: List[Vec3] = []
    faces: List[Face] = []
    top = (0.0, height / 2, 0.0)
    bot_y = -height / 2
    for i in range(segments):
        a = (2 * math.pi * i) / segments
        verts.append((math.cos(a) * radius, bot_y, math.sin(a) * radius))
    top_i = len(verts) + 1
    verts.append(top)
    bot_center_i = len(verts) + 1
    verts.append((0.0, bot_y, 0.0))
    for i in range(segments):
        j = (i + 1) % segments
        vi = i + 1
        vj = j + 1
        faces.append((vi, vj, top_i))
        faces.append((bot_center_i, vj, vi))
    return verts, faces


def make_torus(radius=0.7, tube=0.2, segments=24, ring=12) -> Tuple[List[Vec3], List[Face]]:
    verts: List[Vec3] = []
    faces: List[Face] = []
    for i in range(segments):
        u = (2 * math.pi * i) / segments
        cu, su = math.cos(u), math.sin(u)
        for j in range(ring):
            v = (2 * math.pi * j) / ring
            cv, sv = math.cos(v), math.sin(v)
            x = (radius + tube * cv) * cu
            y = tube * sv
            z = (radius + tube * cv) * su
            verts.append((x, y, z))
    def idx(i, j):
        return (i % segments) * ring + (j % ring) + 1
    for i in range(segments):
        for j in range(ring):
            a1, b1, c1, d1 = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            faces.append((a1, b1, d1))
            faces.append((b1, c1, d1))
    return verts, faces


def merge_meshes(meshes: List[Tuple[List[Vec3], List[Face]]]) -> Tuple[List[Vec3], List[Face]]:
    all_v: List[Vec3] = []
    all_f: List[Face] = []
    offset = 0
    for verts, faces in meshes:
        all_v.extend(verts)
        for f in faces:
            all_f.append((f[0] + offset, f[1] + offset, f[2] + offset))
        offset += len(verts)
    return all_v, all_f


def transform_mesh(verts: List[Vec3], faces: List[Face], translate=(0, 0, 0), scale=(1, 1, 1), rotate_y=0.0, rotate_z=0.0) -> Tuple[List[Vec3], List[Face]]:
    out = []
    cy, sy = math.cos(rotate_y), math.sin(rotate_y)
    cz, sz = math.cos(rotate_z), math.sin(rotate_z)
    for x, y, z in verts:
        # scale
        x, y, z = x * scale[0], y * scale[1], z * scale[2]
        # rotate z
        if rotate_z:
            x, y = x * cz - y * sz, x * sz + y * cz
        # rotate y
        if rotate_y:
            x, z = x * cy + z * sy, -x * sy + z * cy
        out.append((x + translate[0], y + translate[1], z + translate[2]))
    return out, faces


def _place_on_ground(verts: List[Vec3]) -> List[Vec3]:
    if not verts:
        return verts
    miny = min(p[1] for p in verts)
    return [(p[0], p[1] - miny, p[2]) for p in verts]


def _scale_to_size(verts: List[Vec3], target_w: float, target_h: float, target_d: float) -> List[Vec3]:
    if not verts:
        return verts
    xs = [p[0] for p in verts]; ys = [p[1] for p in verts]; zs = [p[2] for p in verts]
    w = max(1e-6, max(xs) - min(xs))
    h = max(1e-6, max(ys) - min(ys))
    d = max(1e-6, max(zs) - min(zs))
    sx, sy, sz = target_w / w, target_h / h, target_d / d
    cx = (max(xs) + min(xs)) / 2
    cz = (max(zs) + min(zs)) / 2
    miny = min(ys)
    out = [((p[0] - cx) * sx, (p[1] - miny) * sy, (p[2] - cz) * sz) for p in verts]
    return out


def make_asset(kind: str, params: Dict[str, Any]) -> Tuple[List[Vec3], List[Face], str]:
    k = (kind or "crate").lower().strip()
    seed = int(params.get("seed") or random.randint(1, 999999))
    rnd = random.Random(seed)
    W = float(params.get("width", 1.0))
    H = float(params.get("height", 1.0))
    D = float(params.get("depth", 1.0))

    if k == "crate":
        v, f = make_box(W, H, D)
        v = _place_on_ground(v)
        return v, f, "crate"

    if k == "barrel":
        r = float(params.get("radius", W * 0.45))
        h = float(params.get("height", H if H > 0 else 1.2))
        seg = int(params.get("segments", 28))
        v, f = make_cylinder(r, h, seg)
        v = _place_on_ground(v)
        return v, f, "barrel"

    if k == "pedestal":
        base = transform_mesh(*make_cylinder(0.7, 0.2, 28), translate=(0, 0.1, 0))
        col = transform_mesh(*make_cylinder(0.35, 0.8, 24), translate=(0, 0.6, 0))
        top = transform_mesh(*make_cylinder(0.55, 0.18, 28), translate=(0, 1.09, 0))
        v, f = merge_meshes([base, col, top])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "pedestal"

    if k == "rock":
        v, f = jitter_rock(float(params.get("radius", max(W, D) * 0.5)), seed)
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "rock"

    if k == "wall":
        v, f = make_box(W, H, max(0.1, D))
        v = _place_on_ground(v)
        return v, f, "wall"

    if k == "ramp":
        v, f = make_box(W, H, D)
        v2 = list(v)
        lift = H
        for idx in [2, 3, 6, 7]:
            x, y, z = v2[idx]
            if z < 0:
                v2[idx] = (x, y + lift, z)
            else:
                v2[idx] = (x, y, z)
        v2 = _place_on_ground(v2)
        return v2, f, "ramp"

    if k == "stairs":
        steps = int(params.get("steps", 5))
        sw = W
        sd = max(0.15, D / max(1, steps))
        sh = max(0.08, H / max(1, steps))
        meshes = []
        for i in range(steps):
            meshes.append(transform_mesh(*make_box(sw, sh, sd), translate=(0, sh / 2 + i * sh, -i * sd + (D / 2 - sd / 2))))
        v, f = merge_meshes(meshes)
        v = _place_on_ground(v)
        return v, f, "stairs"

    if k == "coin":
        r = max(W, D) * 0.5
        h = max(0.05, H * 0.12)
        v, f = make_cylinder(r, h, 40)
        v = _place_on_ground(v)
        return v, f, "coin"

    if k == "sign":
        post = transform_mesh(*make_box(0.12, 1.2, 0.12), translate=(0, 0.6, 0))
        board = transform_mesh(*make_box(0.9, 0.5, 0.08), translate=(0, 1.15, 0.08))
        v, f = merge_meshes([post, board])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "sign"

    if k == "table":
        top = transform_mesh(*make_box(1.4, 0.12, 0.9), translate=(0, 0.75, 0))
        legs = []
        for sx in (-0.6, 0.6):
            for sz in (-0.35, 0.35):
                legs.append(transform_mesh(*make_box(0.1, 0.75, 0.1), translate=(sx, 0.375, sz)))
        v, f = merge_meshes([top] + legs)
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "table"

    if k == "tree":
        trunk = transform_mesh(*make_cylinder(0.14, 1.0, 14), translate=(0, 0.5, 0))
        c1 = transform_mesh(*make_sphere(0.58, 16, 12), translate=(0, 1.3, 0))
        c2 = transform_mesh(*make_sphere(0.42, 14, 10), translate=(0.22, 1.65, 0.06))
        c3 = transform_mesh(*make_sphere(0.36, 14, 10), translate=(-0.2, 1.55, -0.12))
        v, f = merge_meshes([trunk, c1, c2, c3])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "tree"

    if k == "sword":
        blade = transform_mesh(*make_box(0.14, 1.2, 0.05), translate=(0, 0.95, 0))
        tip = transform_mesh(*make_cone(0.09, 0.25, 8), translate=(0, 1.67, 0))
        guard = transform_mesh(*make_box(0.42, 0.08, 0.12), translate=(0, 0.32, 0))
        handle = transform_mesh(*make_cylinder(0.055, 0.34, 12), translate=(0, 0.12, 0))
        pommel = transform_mesh(*make_sphere(0.075, 10, 8), translate=(0, -0.08, 0))
        v, f = merge_meshes([blade, tip, guard, handle, pommel])
        v = _scale_to_size(_place_on_ground(v), max(0.15, W), H, max(0.05, D))
        return v, f, "sword"

    if k == "shield":
        body = transform_mesh(*make_cylinder(0.52, 0.1, 28), translate=(0, 0.5, 0))
        bv, bf = body
        bv = [(p[0], p[2] + 0.5, p[1] * 0.25) for p in bv]
        boss = transform_mesh(*make_sphere(0.13, 12, 10), translate=(0, 0.5, 0.08))
        rim = transform_mesh(*make_torus(0.48, 0.05, 28, 10), translate=(0, 0.5, 0.05), scale=(1, 1, 0.3))
        v, f = merge_meshes([(bv, bf), boss, rim])
        v = _scale_to_size(_place_on_ground(v), W, H, max(0.08, D))
        return v, f, "shield"

    if k == "house":
        base = transform_mesh(*make_box(1.6, 1.0, 1.4), translate=(0, 0.5, 0))
        roof = transform_mesh(*make_box(1.75, 0.8, 1.55), translate=(0, 1.35, 0))
        rv, rf = roof
        rv2 = []
        for (x, y, z) in rv:
            if y > 1.35 and abs(z) > 0.01:
                rv2.append((x * 0.82, y + 0.15, z * 0.08))
            else:
                rv2.append((x, y, z))
        door = transform_mesh(*make_box(0.35, 0.55, 0.08), translate=(0, 0.275, 0.73))
        win1 = transform_mesh(*make_box(0.28, 0.28, 0.06), translate=(-0.42, 0.62, 0.73))
        win2 = transform_mesh(*make_box(0.28, 0.28, 0.06), translate=(0.42, 0.62, 0.73))
        chimney = transform_mesh(*make_box(0.22, 0.55, 0.22), translate=(0.45, 1.55, -0.25))
        v, f = merge_meshes([base, (rv2, rf), door, win1, win2, chimney])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "house"

    if k == "platform":
        v, f = make_box(W, max(0.06, H), D)
        v = _place_on_ground(v)
        return v, f, "platform"

    if k == "tower":
        base = transform_mesh(*make_cylinder(0.7, 0.25, 24), translate=(0, 0.125, 0))
        body = transform_mesh(*make_cylinder(0.48, 1.8, 24), translate=(0, 1.15, 0))
        top = transform_mesh(*make_cylinder(0.72, 0.25, 24), translate=(0, 2.15, 0))
        roof = transform_mesh(*make_cone(0.78, 0.9, 24), translate=(0, 2.72, 0))
        v, f = merge_meshes([base, body, top, roof])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "tower"

    if k == "chair":
        seat = transform_mesh(*make_box(0.75, 0.08, 0.72), translate=(0, 0.45, 0))
        back = transform_mesh(*make_box(0.75, 0.75, 0.1), translate=(0, 0.86, -0.31))
        legs = []
        for sx in (-0.3, 0.3):
            for sz in (-0.28, 0.28):
                legs.append(transform_mesh(*make_box(0.08, 0.45, 0.08), translate=(sx, 0.225, sz)))
        v, f = merge_meshes([seat, back] + legs)
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "chair"

    if k == "chest":
        base = transform_mesh(*make_box(1.0, 0.58, 0.72), translate=(0, 0.29, 0))
        lid = transform_mesh(*make_box(1.02, 0.2, 0.74), translate=(0, 0.68, 0))
        lid_round = transform_mesh(*make_cylinder(0.37, 1.02, 16), translate=(0, 0.78, 0), rotate_z=math.pi / 2)
        # trim lid_round look by scaling flat
        lv, lf = lid_round
        lv = [(p[0], p[1] * 0.65 + 0.25, p[2] * 0.95) for p in lv]
        clasp = transform_mesh(*make_box(0.08, 0.12, 0.05), translate=(0, 0.42, 0.39))
        v, f = merge_meshes([base, lid, (lv, lf), clasp])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "chest"

    if k == "mushroom":
        stem = transform_mesh(*make_cylinder(0.18, 0.7, 16), translate=(0, 0.35, 0))
        cap = transform_mesh(*make_sphere(0.55, 20, 14), translate=(0, 0.85, 0))
        capv, capf = cap
        capv = [(p[0] * 1.05, (p[1] - 0.85) * 0.7 + 0.85, p[2] * 1.05) for p in capv]
        v, f = merge_meshes([stem, (capv, capf)])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "mushroom"

    if k == "crystal":
        top = transform_mesh(*make_cone(0.45, 0.9, 7), translate=(0, 1.05, 0))
        bot = transform_mesh(*make_cone(0.45, 0.5, 7), translate=(0, 0.25, 0), rotate_y=0.0)
        # flip bottom cone
        bv, bf = bot
        bv = [(p[0], 0.5 - (p[1] - 0.25), p[2]) for p in bv]
        v, f = merge_meshes([top, (bv, bf)])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "crystal"

    if k == "rocket":
        body = transform_mesh(*make_cylinder(0.35, 1.3, 20), translate=(0, 0.85, 0))
        nose = transform_mesh(*make_cone(0.35, 0.7, 20), translate=(0, 1.85, 0))
        fin1 = transform_mesh(*make_box(0.08, 0.45, 0.5), translate=(0, 0.35, 0.35))
        fin2 = transform_mesh(*make_box(0.08, 0.45, 0.5), translate=(0, 0.35, -0.35))
        fin3 = transform_mesh(*make_box(0.5, 0.45, 0.08), translate=(0.35, 0.35, 0))
        fin4 = transform_mesh(*make_box(0.5, 0.45, 0.08), translate=(-0.35, 0.35, 0))
        window = transform_mesh(*make_sphere(0.16, 14, 10), translate=(0, 1.1, 0.32))
        v, f = merge_meshes([body, nose, fin1, fin2, fin3, fin4, window])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "rocket"

    if k == "potion":
        body = transform_mesh(*make_sphere(0.45, 18, 14), translate=(0, 0.42, 0))
        neck = transform_mesh(*make_cylinder(0.16, 0.35, 16), translate=(0, 0.88, 0))
        lip = transform_mesh(*make_cylinder(0.22, 0.08, 16), translate=(0, 1.08, 0))
        cork = transform_mesh(*make_cylinder(0.13, 0.1, 12), translate=(0, 1.16, 0))
        v, f = merge_meshes([body, neck, lip, cork])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "potion"

    if k == "car":
        base = transform_mesh(*make_box(1.8, 0.45, 0.9), translate=(0, 0.35, 0))
        cabin = transform_mesh(*make_box(0.9, 0.45, 0.82), translate=(-0.1, 0.75, 0))
        w1 = transform_mesh(*make_cylinder(0.22, 0.12, 18), translate=(0.6, 0.18, 0.48), rotate_z=math.pi/2)
        w2 = transform_mesh(*make_cylinder(0.22, 0.12, 18), translate=(-0.6, 0.18, 0.48), rotate_z=math.pi/2)
        w3 = transform_mesh(*make_cylinder(0.22, 0.12, 18), translate=(0.6, 0.18, -0.48), rotate_z=math.pi/2)
        w4 = transform_mesh(*make_cylinder(0.22, 0.12, 18), translate=(-0.6, 0.18, -0.48), rotate_z=math.pi/2)
        v, f = merge_meshes([base, cabin, w1, w2, w3, w4])
        v = _scale_to_size(_place_on_ground(v), W, max(0.2, H), D)
        return v, f, "car"

    if k == "hammer":
        handle = transform_mesh(*make_cylinder(0.08, 1.1, 12), translate=(0, 0.55, 0))
        head = transform_mesh(*make_box(0.55, 0.28, 0.28), translate=(0, 1.2, 0))
        v, f = merge_meshes([handle, head])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "hammer"

    if k == "ring":
        v, f = make_torus(max(W, D) * 0.35, max(0.05, H * 0.18), 28, 14)
        v = _place_on_ground(v)
        return v, f, "ring"

    if k in {"sphere_asset", "sphere", "ball", "orb"}:
        r = max(W, H, D) * 0.5
        v, f = make_sphere(r, 22, 16)
        v = _place_on_ground(v)
        v = _scale_to_size(v, W, H, D)
        return v, f, "sphere"

    if k in {"cylinder_asset", "cylinder", "pipe", "tube"}:
        r = max(W, D) * 0.5
        v, f = make_cylinder(r, H, 28)
        v = _place_on_ground(v)
        return v, f, "cylinder"

    if k in {"cone_asset", "cone", "pyramid"}:
        r = max(W, D) * 0.5
        v, f = make_cone(r, H, 24)
        v = _place_on_ground(v)
        return v, f, "cone"

    if k == "star":
        # simple extruded star made of two pyramids + center
        top = transform_mesh(*make_cone(0.55, 0.35, 10), translate=(0, 0.18, 0))
        bot = transform_mesh(*make_cone(0.55, 0.35, 10), translate=(0, -0.18, 0))
        bv, bf = bot
        bv = [(p[0], -p[1], p[2]) for p in bv]
        ring = transform_mesh(*make_torus(0.45, 0.06, 20, 10), translate=(0, 0, 0), scale=(1, 1, 0.5))
        v, f = merge_meshes([top, (bv, bf), ring])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "star"

    if k == "skull":
        cranium = transform_mesh(*make_sphere(0.55, 22, 16), translate=(0, 0.9, 0))
        jaw = transform_mesh(*make_box(0.55, 0.28, 0.55), translate=(0, 0.42, 0.08))
        eye1 = transform_mesh(*make_sphere(0.11, 12, 10), translate=(-0.18, 0.95, 0.45))
        eye2 = transform_mesh(*make_sphere(0.11, 12, 10), translate=(0.18, 0.95, 0.45))
        nose = transform_mesh(*make_cone(0.08, 0.16, 8), translate=(0, 0.78, 0.5), rotate_y=0)
        # flip nose to point forward a bit by rebuilding as small box
        nose = transform_mesh(*make_box(0.1, 0.14, 0.18), translate=(0, 0.78, 0.48))
        tooth_parts = []
        for i in range(4):
            tx = -0.18 + i * 0.12
            tooth_parts.append(transform_mesh(*make_box(0.07, 0.12, 0.08), translate=(tx, 0.25, 0.28)))
        v, f = merge_meshes([cranium, jaw, eye1, eye2, nose] + tooth_parts)
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "skull"

    if k == "robot":
        torso = transform_mesh(*make_box(0.8, 0.9, 0.5), translate=(0, 1.1, 0))
        hips = transform_mesh(*make_box(0.7, 0.25, 0.45), translate=(0, 0.62, 0))
        head = transform_mesh(*make_box(0.55, 0.5, 0.5), translate=(0, 1.85, 0))
        eye = transform_mesh(*make_box(0.35, 0.1, 0.06), translate=(0, 1.9, 0.26))
        ant = transform_mesh(*make_cylinder(0.03, 0.25, 10), translate=(0, 2.22, 0))
        ant_ball = transform_mesh(*make_sphere(0.06, 10, 8), translate=(0, 2.36, 0))
        arm_l = transform_mesh(*make_box(0.18, 0.75, 0.2), translate=(-0.58, 1.05, 0))
        arm_r = transform_mesh(*make_box(0.18, 0.75, 0.2), translate=(0.58, 1.05, 0))
        hand_l = transform_mesh(*make_box(0.22, 0.18, 0.22), translate=(-0.58, 0.62, 0))
        hand_r = transform_mesh(*make_box(0.22, 0.18, 0.22), translate=(0.58, 0.62, 0))
        leg_l = transform_mesh(*make_box(0.22, 0.75, 0.24), translate=(-0.2, 0.18, 0))
        leg_r = transform_mesh(*make_box(0.22, 0.75, 0.24), translate=(0.2, 0.18, 0))
        foot_l = transform_mesh(*make_box(0.26, 0.12, 0.36), translate=(-0.2, -0.18, 0.06))
        foot_r = transform_mesh(*make_box(0.26, 0.12, 0.36), translate=(0.2, -0.18, 0.06))
        v, f = merge_meshes([torso, hips, head, eye, ant, ant_ball, arm_l, arm_r, hand_l, hand_r, leg_l, leg_r, foot_l, foot_r])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "robot"

    if k == "character":
        torso = transform_mesh(*make_box(0.7, 0.8, 0.38), translate=(0, 1.05, 0))
        hips = transform_mesh(*make_box(0.62, 0.25, 0.35), translate=(0, 0.62, 0))
        head = transform_mesh(*make_sphere(0.32, 18, 14), translate=(0, 1.78, 0))
        neck = transform_mesh(*make_cylinder(0.12, 0.18, 12), translate=(0, 1.52, 0))
        arm_l = transform_mesh(*make_cylinder(0.1, 0.75, 12), translate=(-0.48, 1.0, 0))
        arm_r = transform_mesh(*make_cylinder(0.1, 0.75, 12), translate=(0.48, 1.0, 0))
        leg_l = transform_mesh(*make_cylinder(0.12, 0.85, 12), translate=(-0.18, 0.15, 0))
        leg_r = transform_mesh(*make_cylinder(0.12, 0.85, 12), translate=(0.18, 0.15, 0))
        foot_l = transform_mesh(*make_box(0.2, 0.1, 0.34), translate=(-0.18, -0.3, 0.06))
        foot_r = transform_mesh(*make_box(0.2, 0.1, 0.34), translate=(0.18, -0.3, 0.06))
        v, f = merge_meshes([torso, hips, head, neck, arm_l, arm_r, leg_l, leg_r, foot_l, foot_r])
        v = _scale_to_size(_place_on_ground(v), W, H, D)
        return v, f, "character"

    if k == "monster":
        # stylized chunky monster (readable silhouette, not a cube)
        body = transform_mesh(*make_sphere(0.62, 22, 16), translate=(0, 0.75, 0))
        bv, bf = body
        bv = [(p[0] * 1.05, (p[1] - 0.75) * 0.95 + 0.75, p[2] * 0.95) for p in bv]
        belly = transform_mesh(*make_sphere(0.42, 18, 14), translate=(0, 0.62, 0.22))
        head = transform_mesh(*make_sphere(0.42, 20, 14), translate=(0, 1.35, 0.05))
        hv, hf = head
        hv = [(p[0] * 1.0, (p[1] - 1.35) * 0.9 + 1.35, p[2] * 1.0) for p in hv]
        eye_l = transform_mesh(*make_sphere(0.1, 12, 10), translate=(-0.16, 1.42, 0.38))
        eye_r = transform_mesh(*make_sphere(0.1, 12, 10), translate=(0.16, 1.42, 0.38))
        pupil_l = transform_mesh(*make_sphere(0.05, 10, 8), translate=(-0.16, 1.42, 0.46))
        pupil_r = transform_mesh(*make_sphere(0.05, 10, 8), translate=(0.16, 1.42, 0.46))
        brow = transform_mesh(*make_box(0.48, 0.08, 0.18), translate=(0, 1.55, 0.33))
        mouth = transform_mesh(*make_box(0.28, 0.08, 0.12), translate=(0, 1.18, 0.42))
        tooth1 = transform_mesh(*make_cone(0.04, 0.1, 8), translate=(-0.07, 1.12, 0.44))
        tooth2 = transform_mesh(*make_cone(0.04, 0.1, 8), translate=(0.07, 1.12, 0.44))
        tv1, tf1 = tooth1
        tv1 = [(p[0], 1.12 - (p[1] - 1.12), p[2]) for p in tv1]
        tv2, tf2 = tooth2
        tv2 = [(p[0], 1.12 - (p[1] - 1.12), p[2]) for p in tv2]
        horn_l = transform_mesh(*make_cone(0.1, 0.35, 10), translate=(-0.22, 1.78, 0.0))
        horn_r = transform_mesh(*make_cone(0.1, 0.35, 10), translate=(0.22, 1.78, 0.0))
        arm_l = transform_mesh(*make_cylinder(0.12, 0.55, 12), translate=(-0.72, 0.82, 0.0), rotate_z=0.7)
        arm_r = transform_mesh(*make_cylinder(0.12, 0.55, 12), translate=(0.72, 0.82, 0.0), rotate_z=-0.7)
        hand_l = transform_mesh(*make_sphere(0.16, 12, 10), translate=(-0.98, 0.58, 0.05))
        hand_r = transform_mesh(*make_sphere(0.16, 12, 10), translate=(0.98, 0.58, 0.05))
        leg_l = transform_mesh(*make_cylinder(0.16, 0.45, 12), translate=(-0.24, 0.15, 0.0))
        leg_r = transform_mesh(*make_cylinder(0.16, 0.45, 12), translate=(0.24, 0.15, 0.0))
        foot_l = transform_mesh(*make_box(0.28, 0.14, 0.42), translate=(-0.24, -0.08, 0.08))
        foot_r = transform_mesh(*make_box(0.28, 0.14, 0.42), translate=(0.24, -0.08, 0.08))
        parts = [(bv, bf), belly, (hv, hf), eye_l, eye_r, pupil_l, pupil_r, brow, mouth, (tv1, tf1), (tv2, tf2), horn_l, horn_r, arm_l, arm_r, hand_l, hand_r, leg_l, leg_r, foot_l, foot_r]

        if params.get("spiky"):
            for i in range(5):
                t = -0.3 + i * 0.15
                spike = transform_mesh(*make_cone(0.08, 0.22, 8), translate=(0, 1.0 + abs(i - 2) * -0.03, t - 0.2), rotate_z=math.pi)
                sv, sf = spike
                # point spikes backward/up
                sv = [(p[0], p[1], p[2]) for p in sv]
                parts.append((sv, sf))
        if params.get("cute"):
            # bigger eyes / smaller horns effect by adding extra eye shine
            shine_l = transform_mesh(*make_sphere(0.025, 8, 6), translate=(-0.14, 1.45, 0.5))
            shine_r = transform_mesh(*make_sphere(0.025, 8, 6), translate=(0.18, 1.45, 0.5))
            parts.extend([shine_l, shine_r])

        v, f = merge_meshes(parts)
        v = _scale_to_size(_place_on_ground(v), W * 1.1, H * 1.2, D)
        return v, f, "monster"

    # fallback: try to make something sensible
    if k in {"avatar", "personagem"}:
        return make_asset("character", params)
    if k in {"creature", "beast", "enemy"}:
        return make_asset("monster", params)

    # default: stylized prop instead of plain cube
    v, f = make_asset("monster", params)
    return v, f, k
def _run_procedural(job_id: str, kind: str, params: Dict[str, Any]):
    try:
        update_job(job_id, status="processing", message="Gerando geometria procedural...")
        verts, faces, name = make_asset(kind, params)
        out_dir = OUTPUTS / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        obj_path = out_dir / f"{name}.obj"
        write_obj(obj_path, verts, faces, name=name)
        # simple metadata
        (out_dir / "meta.json").write_text(json.dumps({"kind": name, "params": params, "vertices": len(verts), "faces": len(faces)}, ensure_ascii=False, indent=2), encoding="utf-8")
        update_job(
            job_id,
            status="done",
            message="Asset 3D criado.",
            result={
                "obj_url": f"/api/jobs/{job_id}/file/{name}.obj",
                "glb_url": None,
                "preview_url": None,
                "engine": "procedural",
                "kind": name,
                "vertices": len(verts),
                "faces": len(faces),
            },
        )
    except Exception as e:
        update_job(job_id, status="error", message=str(e), result={"trace": traceback.format_exc(limit=10)})


# ---------------- API ----------------

@app.get("/api/health")
def health():
    return {
        "ok": True,
        "name": "Forge3D Studio",
        "reference_views": {"api": 1, "max_images": MAX_VIEWS},
        "engines": {
            **{key: optional_status(key) for key in OPTIONAL_ENGINES},
            "procedural": {"available": True, "modes": ["text_params_to_3d_asset"]},
            "text_to_3d": {"available": True},
            "image_to_3d_heightmap": {"available": True},
            "sheet_swordsman": {"available": (ROOT / "sheet_model.py").is_file() and (ROOT / ".venv312/Scripts/python.exe").is_file()},
            "character_volume": {"available": all((ROOT / item).is_file() for item in (
                "character_volume.py",".venv312/Scripts/python.exe","vendor/character/movenet.onnx",
                "vendor/character/depth.onnx","vendor/character/u2netp.onnx"))},
            "local_recon_advanced": {
                "available": VENDOR_TRIPOSR.exists() and (ROOT / ".venv312" / "Scripts" / "python.exe").exists(),
                "model_loaded": MODEL is not None,
                "device": DEVICE,
                "path": str(VENDOR_TRIPOSR),
            },
        },
        "notes": {
            "image_pipeline":"Automática usa a prancha completa ou ajusta o personagem pela imagem. Relevo somente no modo de prévia.",
            "text_pipeline": "parser de prompt -> gerador procedural paramétrico local (sem API externa)",
            "limits": "CPU local = lento; fidelidade 1:1 tipo Tripo cloud requer GPU/modelos maiores. Sem bypass de API Tripo."
        },
    }


def local_motions(request: Request):
    # Only the local studio may list or read the dedicated motion directory.
    if (request.client.host not in {"127.0.0.1", "::1", "testclient"}
            or request.url.hostname not in {"127.0.0.1", "localhost", "::1", "testserver"}
            or request.headers.get("sec-fetch-site", "same-origin") not in {"same-origin", "none"}
            or request.headers.get("origin", str(request.base_url).rstrip("/")) != str(request.base_url).rstrip("/")):
        raise HTTPException(status_code=403, detail="Biblioteca disponível apenas no estúdio local.")
    folder=ROOT / "motions"
    if not folder.is_dir() or folder.is_symlink() or folder.resolve().parent != ROOT.resolve():
        return {}
    files={}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".fbx",".glb"} or path.is_symlink():
            continue
        try:
            if path.is_file() and 0 < path.stat().st_size <= 64 * 1024 * 1024:
                files[path.name]=path
        except OSError:
            continue
    return files


@app.get("/api/motions")
def list_local_motions(request: Request):
    return list(local_motions(request))


@app.get("/api/motions/{name}")
def read_local_motion(name: str, request: Request):
    path=local_motions(request).get(name)
    if not path:
        raise HTTPException(status_code=404, detail="Movimento indisponível.")
    return FileResponse(str(path),filename=name,headers={"Cache-Control":"no-store"})


@app.get("/api/jobs")
def list_jobs(limit: int = 50):
    conn = db()
    rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (max(1, min(200, int(limit))),)).fetchall()
    conn.close()
    return {"jobs": [row_to_dict(r) for r in rows]}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    return get_job(job_id)


@app.get("/api/jobs/{job_id}/file/{name}")
def get_job_file(job_id: str, name: str):
    _ = get_job(job_id)
    safe = Path(name).name
    path = OUTPUTS / job_id / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    media = "application/octet-stream"
    if safe.endswith(".obj"): media = "text/plain"
    elif safe.endswith(".glb"): media = "model/gltf-binary"
    elif safe.endswith(".png"): media = "image/png"
    elif safe.endswith(".json"): media = "application/json"
    return FileResponse(str(path), media_type=media, filename=safe)



@app.post("/api/generate/text-to-3d")
def generate_text_to_3d(payload: Dict[str, Any] = Body(...)):
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Digite um prompt.")
    # parse prompt into kind+params
    try:
        from prompt_parser import parse_prompt
        kind, params = parse_prompt(prompt)
    except Exception:
        kind, params = "crate", {"width":1.0,"height":1.0,"depth":1.0,"seed": random.randint(1,999999)}
    # allow overrides
    overrides = payload.get("params") or {}
    if isinstance(overrides, dict):
        for k,v in overrides.items():
            if isinstance(v,(int,float)) and math.isfinite(float(v)):
                params[k]=float(v)
    job = new_job("text_to_3d", "text_to_3d", {"prompt": prompt, "kind": kind, "params": params})
    t = threading.Thread(target=_run_procedural, args=(job["id"], kind, params), daemon=True)
    t.start()
    return {"job_id": job["id"], "status": "queued", "kind": kind, "params": params}

@app.post("/api/generate/image-to-3d")
async def generate_image_to_3d(
    request: Request,
    image: UploadFile = File(...),
    remove_bg: bool = Form(True),
    foreground_ratio: float = Form(0.85),
    mc_resolution: int = Form(256),
    engine_mode: str = Form("auto"),
    view_back: Optional[UploadFile] = File(None),
    view_profile_right: Optional[UploadFile] = File(None),
    view_profile_left: Optional[UploadFile] = File(None),
    view_front_threequarter_right: Optional[UploadFile] = File(None),
    view_front_threequarter_left: Optional[UploadFile] = File(None),
    view_back_threequarter_right: Optional[UploadFile] = File(None),
    view_back_threequarter_left: Optional[UploadFile] = File(None),
):
    # Explicit named slots preserve the legacy front-only API. Reject unknown,
    # repeated or excessive images rather than silently discarding them.
    import io
    from PIL import Image
    from starlette.datastructures import UploadFile as StarletteUploadFile

    form = await request.form()
    allowed = {"image", *("view_" + role for role in EXTRA_ROLES)}
    uploads = {}
    for key, value in form.multi_items():
        if isinstance(value, StarletteUploadFile) or key.startswith("view_"):
            if key not in allowed or key in uploads or not isinstance(value, StarletteUploadFile):
                raise HTTPException(400, "Rótulo de vista inválido ou repetido.")
            uploads[key] = value
    if len(uploads) > MAX_VIEWS:
        raise HTTPException(400, "Máximo de oito imagens, incluindo a frente.")
    # All files validated before creating a job; bounded aggregate memory.
    validated = {}
    total = 0
    for field, file in uploads.items():
        role = "front" if field == "image" else field[5:]
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(400, f"{role}: envie uma imagem.")
        data = await file.read(MAX_IMAGE_BYTES + 1)
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(400, f"{role}: imagem vazia ou maior que 20 MB.")
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise HTTPException(400, "Limite total de 80 MB nas referências.")
        try:
            with Image.open(io.BytesIO(data)) as im0:
                if im0.width * im0.height > MAX_PIXELS:
                    raise HTTPException(400, f"{role}: limite de 26 megapixels por imagem.")
                ext = {"PNG":".png","JPEG":".jpg","WEBP":".webp","BMP":".bmp","TIFF":".tiff","GIF":".gif"}.get(im0.format)
                if not ext:
                    raise ValueError("Formato de imagem não suportado.")
                im0.verify()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(400, f"{role}: arquivo de imagem inválido.") from exc
        validated[role] = (data, ext)
    if "front" not in validated:
        raise HTTPException(400, "Imagem frontal obrigatória.")
    engine_mode = (engine_mode or "auto").strip().lower()
    if engine_mode in OPTIONAL_ENGINES and not optional_status(engine_mode)["available"]:
        raise HTTPException(status_code=503, detail=optional_status(engine_mode)["note"])
    if engine_mode not in {"auto","triposr","heightmap","swordsman_template","universal","creature","humanoid",*OPTIONAL_ENGINES}:
        engine_mode = "auto"
    refs = {role: "references/" + role + validated[role][1] for role in EXTRA_ROLES if role in validated}
    summary = role_summary(refs, engine_mode)
    job = new_job("image_to_3d", "local_recon", {
        "filename": image.filename, "remove_bg": remove_bg, "mc_resolution": mc_resolution,
        "engine_mode": engine_mode, "reference_registration": summary,
    })
    job_dir = JOBS_DIR / job["id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    front_data, ext = validated.pop("front")
    input_path = job_dir / ("input" + ext)
    input_path.write_bytes(front_data)
    manifest = None
    if refs:
        (job_dir / "references").mkdir(exist_ok=True)
        for role, rel in refs.items():
            (job_dir / rel).write_bytes(validated[role][0])
        manifest = job_dir / "reference_manifest.json"
        manifest.write_text(json.dumps({"schema":1,"views":refs}, indent=2),encoding="utf-8")
    args = (job["id"], input_path, bool(remove_bg), float(foreground_ratio), int(mc_resolution), engine_mode)
    if manifest:
        args += (manifest,)
    t = threading.Thread(target=_run_image_to_3d,args=args,daemon=True)
    t.start()
    return {"job_id": job["id"], "status": "queued", "references": summary}


@app.post("/api/generate/procedural")
def generate_procedural(payload: Dict[str, Any] = Body(...)):
    kind = str(payload.get("kind") or "crate").strip().lower()
    params = payload.get("params") or {}
    if not isinstance(params, dict):
        params = {}
    # sanitize numeric params
    clean = {}
    for k,v in params.items():
        if isinstance(v, (int,float)) and math.isfinite(float(v)):
            clean[k] = float(v)
        elif isinstance(v, str) and v.strip() != "":
            try:
                clean[k] = float(v.strip())
            except Exception:
                pass
    if "seed" not in clean:
        clean["seed"] = float(random.randint(1, 999999))
    job = new_job("procedural_asset", "procedural", {"kind": kind, "params": clean})
    t = threading.Thread(target=_run_procedural, args=(job["id"], kind, clean), daemon=True)
    t.start()
    return {"job_id": job["id"], "status": "queued"}


@app.get("/api/engines")
def engines():
    return {
        "engines": [
            *[{"id":key,"name":name,**optional_status(key)} for key,name in OPTIONAL_ENGINES.items()],
            {"id": "sheet_swordsman", "name": "Prancha de espadachim", "available": health()["engines"]["sheet_swordsman"]["available"], "note": "Ajusta um perfil paramétrico às vistas compatíveis e exporta GLBs com textura."},
            {"id": "triposr_local", "name": "Imagem -> 3D (TripoSR local, neural)", "available": VENDOR_TRIPOSR.exists() and (ROOT / ".venv312" / "Scripts" / "python.exe").exists(), "note": "Reconstrução neural local (TripoSR MIT) + polimento + textura projetada. Melhor que heightmap, mas CPU e mais lento."},
            {"id": "heightmap_pro", "name": "Imagem -> 3D (Heightmap Pro fallback)", "available": True, "note": "Fallback local com silhueta/profundidade + polimento/textura projetada. Útil quando RAM/ambiente bloqueia o neural."},
            {"id": "procedural", "name": "Gerador Procedural (assets 3D)", "available": True, "note": "Cria assets 3D paramétricos localmente (OBJ/GLB quando possível)."},
            {"id": "text_to_3d", "name": "Texto -> 3D (local)", "available": True, "note": "Interpreta prompt e gera asset 3D procedural local (sem API externa)."},
        ],
        "procedural_kinds": ["crate","barrel","pedestal","rock","wall","ramp","stairs","coin","sign","table","tree","sword","shield","house","platform","tower","chair","chest","monster","robot","character","skull","mushroom","crystal","rocket","potion","car","hammer","ring","sphere_asset","cylinder_asset","cone_asset","star"],
        "limits": ["Sem Tripo API (autenticação/licença).", "Sem garantia de anatomia perfeita 1:1 em foto única no CPU local.", "TripoSR local melhora fidelidade vs heightmap, mas não iguala Tripo cloud."],
    }


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8787"))
    print(f"[Forge3D] http://{host}:{port}")
    print(f"[Forge3D] local recon available={VENDOR_TRIPOSR.exists()} path={VENDOR_TRIPOSR}")
    uvicorn.run(app, host=host, port=port)

import json, os, sys, time, traceback
from pathlib import Path

def _log(msg):
    print(msg, flush=True)

def main():
    if len(sys.argv) < 3:
        print(json.dumps({"ok": False, "error": "usage: tripo_worker.py <input_image> <out_dir> [mc_resolution] [remove_bg] [foreground_ratio]"}))
        return 2
    image_path = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    mc_resolution = int(sys.argv[3]) if len(sys.argv) > 3 else 192
    remove_bg = (sys.argv[4].lower() not in ("0","false","no")) if len(sys.argv) > 4 else True
    foreground_ratio = float(sys.argv[5]) if len(sys.argv) > 5 else 0.85

    root = Path(__file__).resolve().parent
    vendor = root / "vendor" / "TripoSR"
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(vendor))

    # caches/temp on G:
    tmp = root / "tmp"
    for k,v in {
        "HF_HOME": str(tmp/"hf"),
        "HUGGINGFACE_HUB_CACHE": str(tmp/"hf"/"hub"),
        "TRANSFORMERS_CACHE": str(tmp/"hf"/"transformers"),
        "TORCH_HOME": str(tmp/"torch"),
        "U2NET_HOME": str(tmp/"u2net"),
        "TMP": str(tmp),
        "TEMP": str(tmp),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }.items():
        os.environ.setdefault(k, v)
        Path(v).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    import torch
    from PIL import Image
    from tsr.utils import resize_foreground
    from heightmap_engine import _remove_bg_simple

    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # -------- 1) PREPROCESS FIRST (lower peak RAM before model load) --------
    orig = Image.open(image_path).convert("RGBA")
    img = orig.copy()

    # Background removal.
    # Default to lightweight local remover (stable on low-RAM machines).
    # Enable bria-rmbg only when explicitly requested: FORGE3D_ENABLE_REMBG=1
    used_rembg = False
    if remove_bg:
        want_rembg = os.environ.get("FORGE3D_ENABLE_REMBG", "0") == "1"
        if want_rembg:
            try:
                # Only use rembg if model is already present locally; avoid surprise download.
                local_bria = root / "tmp" / "u2net" / "models" / "bria-rmbg" / "bria-rmbg.onnx"
                local_u2 = root / "tmp" / "u2net" / "u2net.onnx"
                if local_bria.exists() or local_u2.exists():
                    os.environ.setdefault("U2NET_HOME", str((root / "tmp" / "u2net").resolve()))
                    import rembg
                    session = None
                    # Prefer bria-rmbg when present (best quality). Do NOT create 'u2net' session if not cached.
                    if local_bria.exists():
                        try:
                            session = rembg.new_session("bria-rmbg")
                        except Exception:
                            session = None
                    if session is None and local_u2.exists():
                        try:
                            session = rembg.new_session("u2net")
                        except Exception:
                            session = None
                    if session is not None:
                        _log("[worker] removing background with rembg")
                        img = rembg.remove(img, session=session).convert("RGBA")
                        used_rembg = True
                        # free rembg session memory before loading torch model
                        try:
                            del session
                        except Exception:
                            pass
                        import gc as _gc
                        _gc.collect()
                    else:
                        img = _remove_bg_simple(img)
                else:
                    img = _remove_bg_simple(img)
            except Exception:
                try:
                    img = _remove_bg_simple(img)
                except Exception:
                    img = orig.convert("RGBA")
        else:
            try:
                img = _remove_bg_simple(img)
            except Exception:
                img = orig.convert("RGBA")
        try:
            img = resize_foreground(img, float(foreground_ratio))
        except Exception:
            pass

    # memory-safe size
    max_side = 384 if device == "cpu" else 768
    w,h = img.size
    m = max(w,h)
    if m > max_side:
        scale = max_side/float(m)
        img = img.resize((max(1,int(w*scale)), max(1,int(h*scale))), Image.LANCZOS)

    # Keep a source image for texture projection (subject-cropped RGBA over transparent bg)
    texture_source = img.copy()
    # model input must be RGB
    bg = Image.new("RGBA", img.size, (128,128,128,255))
    bg.alpha_composite(img)
    img_rgb = bg.convert("RGB")
    t_prep = time.time()

    # -------- 2) LOAD MODEL AFTER PREPROCESS --------
    _log(f"[worker] loading model device={device}")
    import gc
    gc.collect()
    try:
        if device == "cpu":
            torch.set_num_threads(1)
    except Exception:
        pass

    from tsr.system import TSR
    def _load_model():
        # Prefer mmap on CPU to reduce peak resident memory.
        import gc, torch as _torch
        gc.collect()
        _orig_torch_load = _torch.load
        def _torch_load_mmap(*args, **kwargs):
            kwargs.setdefault('map_location', 'cpu')
            kwargs.setdefault('mmap', True)
            return _orig_torch_load(*args, **kwargs)
        try:
            _torch.load = _torch_load_mmap
            return TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
        finally:
            _torch.load = _orig_torch_load
    try:
        model = _load_model()
    except RuntimeError as e:
        if "not enough memory" not in str(e).lower():
            raise
        _log("[worker] low RAM during mmap model load, retrying normal load")
        import gc
        gc.collect()
        model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
    try:
        model.renderer.set_chunk_size(4096)
    except Exception:
        pass
    # CPU RAM safety: avoid fp16 conversion on CPU (can spike memory by duplicating weights).
    use_half = False
    if device != "cpu":
        try:
            model = model.half()
            use_half = True
        except Exception:
            use_half = False
    model.to(device).eval()
    t_model = time.time()

    # Low-memory CPU clamp (this machine often has ~3-4GB free).
    if device == "cpu":
        recon_res = int(max(96, min(128, mc_resolution)))
    else:
        recon_res = int(max(96, min(256, mc_resolution)))
    _log(f"[worker] running reconstruction (res={recon_res}, half={use_half})")
    with torch.no_grad():
        try:
            if use_half:
                with torch.autocast(device_type='cpu', dtype=torch.float16):
                    scene_codes = model([img_rgb], device=device)
            else:
                scene_codes = model([img_rgb], device=device)
        except Exception:
            # retry in float32
            if use_half:
                try:
                    model = model.float()
                except Exception:
                    pass
                use_half = False
                scene_codes = model([img_rgb], device=device)
            else:
                raise
        t_code = time.time()
        # clamp resolution hard for low-memory CPU
        try:
            meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=recon_res)
        except RuntimeError as e:
            if "not enough memory" in str(e).lower() and recon_res > 96:
                _log(f"[worker] OOM at res={recon_res}, retrying at 96")
                import gc as _gc
                _gc.collect()
                meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=96)
                recon_res = 96
            else:
                raise
        t_mesh = time.time()
    try:
        del scene_codes
    except Exception:
        pass
    import gc
    gc.collect()

    mesh = meshes[0]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Post-process + texture projection + export
    from mesh_post import export_mesh, clean_mesh, project_texture_front
    # try to use original colors: project source texture for visual fidelity
    export_stats = export_mesh(mesh, out_dir, basename='model', source_image=texture_source, texture_size=1024)

    preview_path = out_dir / "input.png"
    try:
        img_rgb.save(preview_path)
    except Exception:
        pass
    # also save the texture source used (debug/useful)
    try:
        texture_source.save(out_dir / "texture_source.png")
    except Exception:
        pass

    result = {
        "ok": True,
        "obj": export_stats.get("obj"),
        "glb": export_stats.get("glb"),
        "ply": export_stats.get("ply"),
        "preview": str(preview_path) if preview_path.exists() else None,
        "device": device,
        "resolution": int(max(64, min(320, mc_resolution))),
        "vertices": export_stats.get("vertices"),
        "faces": export_stats.get("faces"),
        "watertight": export_stats.get("watertight"),
        "textured": True,
        "bg_removed_with": "rembg" if used_rembg else ("simple" if remove_bg else "none"),
        "timings_sec": {
            "model_load": round(t_model - t0, 2),
            "prep": round(t_prep - t_model, 2),
            "scene_code": round(t_code - t_prep, 2),
            "mesh_extract": round(t_mesh - t_code, 2),
            "total": round(time.time() - t0, 2),
        }
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        traceback.print_exc()
        print(json.dumps({"ok": False, "error": str(e), "trace": traceback.format_exc(limit=8)}, ensure_ascii=False))
        raise SystemExit(1)

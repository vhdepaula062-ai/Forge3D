"""Isolated official-model adapter. No model download on probe."""
import json, os, sys, time
from pathlib import Path

def report(ok, **kw):
    print(json.dumps({"ok":ok,**kw},ensure_ascii=False),flush=True)

def available_ram():
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"): return int(line.split()[1])*1024
        if os.name=="nt":
            import ctypes
            class Memory(ctypes.Structure):
                _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
                    ("total","avail","page_total","page_avail","virtual_total","virtual_avail","extended")]
            memory=Memory(); memory.length=ctypes.sizeof(memory)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):return memory.avail
        return 0

def main():
    engine,action,repo,model=sys.argv[1:5]
    if engine not in ("sf3d","spar3d","trellis2") or action not in ("probe","generate"):
        raise ValueError("Motor ou ação inválidos.")
    sys.path.insert(0,repo)
    device="cuda" if engine=="trellis2" else "cpu"
    if engine!="trellis2":
        os.environ[("SF3D" if engine=="sf3d" else "SPAR3D")+"_USE_CPU"]="1"
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    # Conservative memory guard; no interference with other applications.
    minimum=(12 if engine=="spar3d" else 8)*1024**3
    if available_ram()<minimum:
        raise RuntimeError(f"Memória livre insuficiente para prova isolada (mínimo conservador: {minimum//1024**3} GiB).")
    import torch
    if engine=="trellis2":
        if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<24_000_000_000:
            raise RuntimeError("TRELLIS.2 exige GPU NVIDIA compatível de pelo menos 24 GB.")
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        import o_voxel
    elif engine=="sf3d":
        from sf3d.system import SF3D
        from sf3d.utils import resize_foreground
    else:
        from spar3d.system import SPAR3D
        from spar3d.utils import foreground_crop
    if action=="probe":
        report(True,device=device,message="Dependências importadas, pesos locais encontrados; geração real ainda não validada.")
        return
    from PIL import Image
    image=Image.open(sys.argv[5]).convert("RGBA")
    dest=Path(sys.argv[6]); dest.mkdir(parents=True,exist_ok=True)
    t=time.monotonic();torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
    final=dest/"model.glb"
    with torch.no_grad():
        if engine=="trellis2":
            pipeline=Trellis2ImageTo3DPipeline.from_pretrained(model)
            pipeline.cuda()
            mesh=pipeline.run(image,seed=42,pipeline_type="512")[0]
            mesh.simplify(16777216)
            glb=o_voxel.postprocess.to_glb(vertices=mesh.vertices,faces=mesh.faces,
                attr_volume=mesh.attrs,coords=mesh.coords,attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,aabb=[[-.5,-.5,-.5],[.5,.5,.5]],
                decimation_target=300000,texture_size=1024,remesh=True,
                remesh_band=1,remesh_project=0,verbose=True)
            glb.export(str(final),extension_webp=True)
        elif engine=="sf3d":
            pipeline=SF3D.from_pretrained(model,config_name="config.yaml",weight_name="model.safetensors")
            pipeline.to(device);pipeline.eval()
            mesh,_=pipeline.run_image([resize_foreground(image,.85)],bake_resolution=1024,remesh="none",vertex_count=-1)
            mesh.export(str(final),include_normals=True)
        else:
            pipeline=SPAR3D.from_pretrained(model,config_name="config.yaml",weight_name="model.safetensors",low_vram_mode=False)
            pipeline.to(device);pipeline.eval()
            mesh,data=pipeline.run_image([foreground_crop(image,1.3)],bake_resolution=1024,
                                         remesh="none",vertex_count=-1,return_points=True)
            mesh.export(str(final),include_normals=True)
            if data.get("point_clouds"): data["point_clouds"][0].export(str(dest/"points.ply"))
    if not final.is_file(): raise RuntimeError("Motor não exportou GLB.")
    report(True,device=device,seconds=round(time.monotonic()-t,3))

if __name__=="__main__":
    try: main()
    except Exception as exc:
        report(False,message=f"{type(exc).__name__}: {str(exc)[:250]}")
        sys.exit(1)

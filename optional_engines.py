"""Optional local image-to-3D engines. Disabled until explicitly configured."""
import json
import os
import platform
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINES = {"sf3d": "Stable Fast 3D", "spar3d": "SPAR3D", "trellis2": "TRELLIS.2"}
PREFIX = {"sf3d": "FORGE3D_SF3D", "spar3d": "FORGE3D_SPAR3D", "trellis2": "FORGE3D_TRELLIS2"}


def config(engine):
    prefix=PREFIX[engine]
    if os.environ.get(prefix+"_ENABLE")!="1":
        raise RuntimeError("Motor opcional: configure o ambiente e os pesos locais antes de ativar.")
    if engine=="trellis2" and platform.system()!="Linux":
        raise RuntimeError("TRELLIS.2 requer Linux e GPU NVIDIA de pelo menos 24 GB.")
    vals=[os.environ.get(prefix+"_"+key,"") for key in ("PYTHON","REPO","MODEL")]
    if not all(vals): raise RuntimeError("Configure PYTHON, REPO e MODEL para este motor.")
    python,repo,model=map(lambda p:Path(p).expanduser().resolve(),vals)
    if not python.is_file() or not repo.is_dir() or not model.is_dir():
        raise RuntimeError("Ambiente, repositório ou pasta de pesos inexistente.")
    package={"sf3d":"sf3d","spar3d":"spar3d","trellis2":"trellis2"}[engine]
    if not (repo/package).is_dir():
        raise RuntimeError("Código oficial do motor não encontrado.")
    expected=("pipeline.json",) if engine=="trellis2" else ("config.yaml","model.safetensors")
    if not all((model/name).is_file() for name in expected): raise RuntimeError("Arquivos de modelo local incompletos.")
    return python,repo,model


def _command(engine, action, config_values, *args):
    python,repo,model=config_values
    return [str(python),str(ROOT/"optional_engine_worker.py"),engine,action,str(repo),str(model),*map(str,args)]


def _env():
    env=dict(os.environ)
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONIOENCODING="utf-8",
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    return env


def _last_json(stdout):
    for line in reversed(stdout.splitlines()):
        try:
            result=json.loads(line)
            if isinstance(result,dict) and "ok" in result: return result
        except json.JSONDecodeError: pass
    raise RuntimeError("Motor não retornou um relatório válido.")


def status(engine, force=False):
    try:
        cfg=config(engine)
        if not force:
            # Never start a Python/Torch process from periodic health polling.
            return {"available":True,"note":"Configurado; pré-verificação ao gerar. Inferência ainda não validada.",
                    "inference_verified":False}
        p=subprocess.run(_command(engine,"probe",cfg),cwd=cfg[1],env=_env(),capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=60)
        result=_last_json(p.stdout)
        ans={"available":p.returncode==0 and result.get("ok") is True,
             "note":result.get("message","Dependências verificadas; inferência ainda não validada."),
             "device":result.get("device"),"inference_verified":False}
        return ans
    except Exception as exc:
        return {"available":False,"note":str(exc)[:200],"inference_verified":False}


def glb_metadata(path):
    p=Path(path)
    if not p.is_file() or p.is_symlink(): raise ValueError("GLB não criado.")
    with p.open("rb") as f:
        header=f.read(12)
        if len(header)!=12: raise ValueError("GLB truncado.")
        magic,ver,size=struct.unpack("<4sII",header)
        if magic!=b"glTF" or ver!=2 or size!=p.stat().st_size: raise ValueError("GLB inválido.")
        info=f.read(8)
        if len(info)!=8: raise ValueError("GLB sem JSON.")
        n,kind=struct.unpack("<I4s",info)
        if kind!=b"JSON" or n>16*1024*1024 or n>size-20: raise ValueError("JSON GLB inválido.")
        doc=json.loads(f.read(n))
    meshes=doc.get("meshes",[])
    primitives=[x for m in meshes for x in m.get("primitives",[])]
    if not primitives or not any("POSITION" in x.get("attributes",{}) for x in primitives):
        raise ValueError("GLB sem malha 3D.")
    if any(x.get("uri") for x in doc.get("buffers",[])+doc.get("images",[])):
        raise ValueError("GLB deve conter recursos incorporados.")
    return {"mesh_count":len(meshes),"material_count":len(doc.get("materials",[])),
            "texture_count":len(doc.get("textures",[])),"file_bytes":size}


def generate(engine, image, out):
    cfg=config(engine)
    preflight=status(engine,force=True)
    if not preflight["available"]: raise RuntimeError(preflight["note"])
    dest=Path(out).resolve(); dest.mkdir(parents=True,exist_ok=True)
    p=subprocess.run(_command(engine,"generate",cfg,Path(image).resolve(),dest),
                     cwd=cfg[1],env=_env(),capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=7200)
    result=_last_json(p.stdout)
    if p.returncode!=0 or result.get("ok") is not True:
        raise RuntimeError(result.get("message","Geração interrompida.")[:300])
    meta=glb_metadata(dest/"model.glb")
    return {**meta,"device":preflight.get("device"),"elapsed_seconds":result.get("seconds"),
            "engine":engine,"visual_approval":False,"quality":"review_required"}

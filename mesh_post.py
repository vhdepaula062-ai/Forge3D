import math
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import numpy as np
from PIL import Image


def _largest_component(mesh):
    try:
        parts = mesh.split(only_watertight=False)
        if not parts:
            return mesh
        parts.sort(key=lambda m: (float(getattr(m, "area", 0.0)), len(m.faces)), reverse=True)
        return parts[0]
    except Exception:
        return mesh


def _safe_smooth(mesh, iterations: int = 2, lamb: float = 0.35):
    # Laplacian smoothing (in-place API varies by trimesh version)
    try:
        import trimesh.smoothing as sm

        # Work on a copy to avoid surprises
        m = mesh.copy()
        # Prefer laplacian; taubin may not exist in all versions
        if hasattr(sm, "filter_laplacian"):
            sm.filter_laplacian(m, lamb=float(lamb), iterations=int(iterations))
        elif hasattr(sm, "filter_taubin"):
            sm.filter_taubin(m, lamb=float(lamb), nu=-0.53, iterations=int(iterations))
        return m
    except Exception:
        return mesh


def clean_mesh(mesh, smooth_iterations: int = 2):
    m = mesh
    try:
        # remove NaNs / infs
        if hasattr(m, "remove_infinite_values"):
            m.remove_infinite_values()
    except Exception:
        pass
    try:
        if hasattr(m, "remove_unreferenced_vertices"):
            m.remove_unreferenced_vertices()
    except Exception:
        pass
    try:
        # degenerate/duplicate cleanup
        if hasattr(m, "update_faces"):
            # trimesh has masks; easiest is process()
            pass
        if hasattr(m, "remove_duplicate_faces"):
            m.remove_duplicate_faces()
        if hasattr(m, "remove_degenerate_faces"):
            m.remove_degenerate_faces()
        if hasattr(m, "remove_unreferenced_vertices"):
            m.remove_unreferenced_vertices()
    except Exception:
        pass
    try:
        m = _largest_component(m)
    except Exception:
        pass
    try:
        m = _safe_smooth(m, iterations=smooth_iterations, lamb=0.35)
    except Exception:
        pass
    try:
        m.fix_normals()
    except Exception:
        pass
    return m


def _to_numpy_rgba(image: Image.Image, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    im = image.convert("RGBA")
    if size is not None:
        im = im.resize(size, Image.LANCZOS)
    arr = np.asarray(im, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
    if arr.shape[2] == 3:
        alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=2)
    return arr


def _sample_image_colors(img_rgba: np.ndarray, u: np.ndarray, v01: np.ndarray) -> np.ndarray:
    """Sample RGBA image using normalized coords (u right, v01 up)."""
    h, w = img_rgba.shape[:2]
    sx = np.clip((u * (w - 1)).round().astype(int), 0, w - 1)
    sy = np.clip(((1.0 - v01) * (h - 1)).round().astype(int), 0, h - 1)
    return img_rgba[sy, sx]


def project_texture_front(mesh, image: Image.Image, texture_size: int = 1024) -> Any:
    """Project input image onto mesh (front + mirrored back + side blend).
    Returns a trimesh.Trimesh with TextureVisuals when possible; otherwise original mesh.
    """
    import trimesh
    from trimesh.visual.texture import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    m = mesh.copy()
    if not hasattr(m, "vertices") or len(m.vertices) == 0 or len(m.faces) == 0:
        return m

    # Use vertex bounds in XY for projection
    v = np.asarray(m.vertices, dtype=np.float64)
    x0, y0 = v[:, 0].min(), v[:, 1].min()
    x1, y1 = v[:, 0].max(), v[:, 1].max()
    dx = max(1e-8, x1 - x0)
    dy = max(1e-8, y1 - y0)

    # Use the source image as the texture (crop transparent borders for better UV usage)
    img = image.convert("RGBA")
    # crop transparent borders for better UV usage
    arr = np.asarray(img)
    alpha = arr[:, 3] if arr.shape[2] == 4 else np.full(arr.shape[:2], 255, dtype=np.uint8)
    ys, xs = np.where(alpha > 8)
    if len(xs) and len(ys):
        pad = int(0.02 * max(img.size))
        xA, xB = max(0, xs.min() - pad), min(img.size[0], xs.max() + 1 + pad)
        yA, yB = max(0, ys.min() - pad), min(img.size[1], ys.max() + 1 + pad)
        img = img.crop((xA, yA, xB, yB))

    # Fit image into texture canvas preserving aspect
    tex_w = tex_h = int(max(256, min(2048, texture_size)))
    canvas = Image.new("RGBA", (tex_w, tex_h), (255, 255, 255, 0))
    src_w, src_h = img.size
    scale = min(tex_w / max(1, src_w), tex_h / max(1, src_h))
    nw, nh = max(1, int(src_w * scale)), max(1, int(src_h * scale))
    img_resized = img.resize((nw, nh), Image.LANCZOS)
    ox = (tex_w - nw) // 2
    oy = (tex_h - nh) // 2
    canvas.paste(img_resized, (ox, oy), img_resized)

    # UVs from XY projection. V axis inverted because image origin is top-left.
    u = (v[:, 0] - x0) / dx
    vcoord = (v[:, 1] - y0) / dy
    # map into the pasted image area inside the canvas
    uv_u = (ox + u * nw) / tex_w
    uv_v = 1.0 - ((oy + (1.0 - vcoord) * nh) / tex_h)
    uv = np.stack([uv_u, uv_v], axis=1)
    uv = np.clip(uv, 0.0, 1.0)

    # Vertex colors: project front, mirror back, blend sides by normal.
    try:
        src_arr = np.asarray(img.convert("RGBA"))
        front = _sample_image_colors(src_arr, u, vcoord).astype(np.float32)
        back = _sample_image_colors(src_arr, (1.0 - u), vcoord).astype(np.float32)

        # normals for facing blend
        try:
            norms = np.asarray(m.vertex_normals, dtype=np.float64)
        except Exception:
            norms = np.zeros_like(v)
            norms[:, 2] = 1.0
        nz = norms[:, 2] if norms.shape[1] >= 3 else np.ones((len(v),), dtype=np.float64)
        front_w = np.clip((nz + 0.15) / 0.75, 0.0, 1.0)  # mostly front when facing camera
        front_w = front_w.reshape(-1, 1)

        cols = front * front_w + back * (1.0 - front_w)

        # side darkening/shading cue for depth perception (subtle)
        nx = norms[:, 0] if norms.shape[1] >= 3 else np.zeros((len(v),), dtype=np.float64)
        ny = norms[:, 1] if norms.shape[1] >= 3 else np.zeros((len(v),), dtype=np.float64)
        side = np.clip(1.0 - np.abs(nz), 0.0, 1.0)
        shade = (0.92 + 0.10 * np.clip(ny, -1, 1) - 0.10 * side).reshape(-1, 1)
        cols[:, :3] = np.clip(cols[:, :3] * shade, 0, 255)

        # ensure alpha is visible
        if np.mean(cols[:, 3]) < 10:
            cols[:, 3] = 255
        else:
            # for backfaces with transparent sampled pixels, borrow front alpha a bit
            cols[:, 3] = np.clip(np.maximum(cols[:, 3], front[:, 3] * 0.7), 0, 255)

        m.visual.vertex_colors = cols.astype(np.uint8)
    except Exception:
        pass

    try:
        material = PBRMaterial(
            baseColorTexture=canvas,
            baseColorFactor=[255, 255, 255, 255],
            metallicFactor=0.03,
            roughnessFactor=0.9,
            doubleSided=True,
        )
        m.visual = TextureVisuals(uv=uv, image=canvas, material=material)
    except Exception:
        # fallback to vertex colors only
        pass
    return m


def export_mesh(mesh, out_dir: Path, basename: str = "model", source_image: Optional[Image.Image] = None, texture_size: int = 1024) -> Dict[str, Any]:
    import trimesh

    out_dir.mkdir(parents=True, exist_ok=True)
    m = mesh
    m = clean_mesh(m, smooth_iterations=2)

    textured = m
    if source_image is not None:
        try:
            textured = project_texture_front(m, source_image, texture_size=texture_size)
        except Exception:
            textured = m

    obj_path = out_dir / f"{basename}.obj"
    glb_path = out_dir / f"{basename}.glb"
    ply_path = out_dir / f"{basename}.ply"

    # Export OBJ (no texture MTL complexity; vertex colors may be lost in OBJ but file is useful)
    try:
        textured.export(str(obj_path))
    except Exception:
        m.export(str(obj_path))

    glb_ok = False
    try:
        textured.export(str(glb_path))
        glb_ok = glb_path.exists() and glb_path.stat().st_size > 0
    except Exception:
        try:
            m.export(str(glb_path))
            glb_ok = glb_path.exists() and glb_path.stat().st_size > 0
        except Exception:
            glb_ok = False

    ply_ok = False
    try:
        textured.export(str(ply_path))
        ply_ok = ply_path.exists() and ply_path.stat().st_size > 0
    except Exception:
        ply_ok = False

    stats = {
        "obj": str(obj_path),
        "glb": str(glb_path) if glb_ok else None,
        "ply": str(ply_path) if ply_ok else None,
        "vertices": int(len(getattr(textured, "vertices", []))),
        "faces": int(len(getattr(textured, "faces", []))),
        "watertight": bool(getattr(textured, "is_watertight", False)),
    }
    return stats

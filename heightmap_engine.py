import math
from pathlib import Path
from typing import Tuple, List, Dict, Any

import numpy as np
from PIL import Image, ImageFilter

Vec3 = Tuple[float, float, float]
Face = Tuple[int, int, int]


def _try_import_rembg_session():
    """Use rembg only when explicitly enabled.
    Prevents surprise downloads / RAM spikes in server process.
    The TripoSR worker handles high-quality bg removal separately.
    """
    import os
    from pathlib import Path
    if os.environ.get("FORGE3D_ENABLE_REMBG", "0") != "1":
        return None
    try:
        import rembg  # type: ignore
        root = Path(__file__).resolve().parent
        u2 = Path(os.environ.get("U2NET_HOME", str(root / "tmp" / "u2net")))
        # prefer local bria if present
        if (u2 / "models" / "bria-rmbg" / "bria-rmbg.onnx").exists():
            try:
                return rembg.new_session("bria-rmbg")
            except Exception:
                pass
        if (u2 / "u2net.onnx").exists():
            try:
                return rembg.new_session("u2net")
            except Exception:
                pass
        return rembg.new_session()
    except Exception:
        return None


def _remove_bg_rembg(img: Image.Image, session=None) -> Image.Image:
    import rembg  # type: ignore
    kwargs = {"session": session} if session is not None else {}
    out = rembg.remove(img, **kwargs)
    return out.convert("RGBA")


def _remove_bg_simple(img: Image.Image) -> Image.Image:
    """Fallback background removal: corner color distance + alpha.
    Memory-safe: computes mask on a downscaled copy, then upsamples mask.
    """
    im = img.convert("RGBA")
    # Work on a small copy for mask estimation to avoid huge float arrays.
    max_side = 768
    scale = 1.0
    w0, h0 = im.size
    if max(w0, h0) > max_side:
        scale = max_side / float(max(w0, h0))
        sw = max(8, int(round(w0 * scale)))
        sh = max(8, int(round(h0 * scale)))
        im_small = im.resize((sw, sh), Image.LANCZOS)
    else:
        im_small = im

    arr = np.asarray(im_small, dtype=np.uint8)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3].astype(np.float32)

    # sample corners/edges
    s = max(4, min(h, w) // 20)
    samples = []
    for box in [(0, s, 0, s), (0, s, w - s, w), (h - s, h, 0, s), (h - s, h, w - s, w)]:
        patch = rgb[box[0]:box[1], box[2]:box[3], :].reshape(-1, 3)
        if patch.size:
            samples.append(patch)
    samples.append(rgb[:s, :, :].reshape(-1, 3))
    samples.append(rgb[-s:, :, :].reshape(-1, 3))
    samples.append(rgb[:, :s, :].reshape(-1, 3))
    samples.append(rgb[:, -s:, :].reshape(-1, 3))
    bg = np.concatenate(samples, axis=0).mean(axis=0)

    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))
    # Adaptive threshold: images with soft backgrounds need a gentler cut.
    thr = float(np.clip(np.percentile(dist, 35) + 18.0, 18.0, 56.0))
    mask = (dist > thr).astype(np.uint8) * 255
    if (alpha < 250).any():
        mask = np.maximum(mask, ((alpha > 10).astype(np.uint8) * 255))

    mask_img = Image.fromarray(mask, mode="L").filter(ImageFilter.GaussianBlur(1.2))
    mask_arr = (np.asarray(mask_img, dtype=np.float32) / 255.0)
    mask_arr = (mask_arr > 0.38).astype(np.uint8) * 255
    m = Image.fromarray(mask_arr, mode="L").filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(0.8))

    # Upsample mask back to original size
    if m.size != (w0, h0):
        m = m.resize((w0, h0), Image.LANCZOS)

    out = im.copy()
    out.putalpha(m)
    return out


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep largest connected component (4-neighborhood). Pure numpy BFS."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    best = None
    best_n = 0
    ys, xs = np.where(mask)
    # limit scan to mask pixels
    # To keep it cheap, iterate through mask pixels and BFS when unvisited
    for i in range(len(xs)):
        y, x = int(ys[i]), int(xs[i])
        if visited[y, x]:
            continue
        stack = [(y, x)]
        visited[y, x] = 1
        comp = [(y, x)]
        while stack:
            cy, cx = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and (not visited[ny, nx]) and mask[ny, nx]:
                    visited[ny, nx] = 1
                    stack.append((ny, nx))
                    comp.append((ny, nx))
        if len(comp) > best_n:
            best_n = len(comp)
            best = comp
    out = np.zeros_like(mask, dtype=bool)
    if best:
        for y, x in best:
            out[y, x] = True
    return out


def _crop_to_subject(img: Image.Image, pad=0.06) -> Image.Image:
    arr = np.array(img.convert("RGBA"))
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 12)
    if len(xs) == 0 or len(ys) == 0:
        return img
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    h, w = arr.shape[:2]
    pw, ph = int((x1 - x0 + 1) * pad), int((y1 - y0 + 1) * pad)
    x0 = max(0, x0 - pw)
    y0 = max(0, y0 - ph)
    x1 = min(w - 1, x1 + pw)
    y1 = min(h - 1, y1 + ph)
    return img.crop((x0, y0, x1 + 1, y1 + 1))


def _smooth_float(img_arr: np.ndarray, radius: float) -> np.ndarray:
    # gaussian blur on float image [0,1]
    img = Image.fromarray((np.clip(img_arr, 0, 1) * 255).astype(np.uint8), mode="L")
    img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.array(img).astype(np.float32) / 255.0


def _distance_transform_approx(mask: np.ndarray) -> np.ndarray:
    """Approx distance-to-edge (normalized) using chamfer passes. No scipy needed."""
    h, w = mask.shape
    inf = 10**6
    dist = np.where(mask, inf, 0).astype(np.int32)
    # forward
    for y in range(h):
        for x in range(w):
            if dist[y, x] == 0:
                continue
            best = dist[y, x]
            if y > 0:
                best = min(best, dist[y - 1, x] + 3)
            if x > 0:
                best = min(best, dist[y, x - 1] + 3)
            if y > 0 and x > 0:
                best = min(best, dist[y - 1, x - 1] + 4)
            if y > 0 and x + 1 < w:
                best = min(best, dist[y - 1, x + 1] + 4)
            dist[y, x] = best
    # backward
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            if dist[y, x] == 0:
                continue
            best = dist[y, x]
            if y + 1 < h:
                best = min(best, dist[y + 1, x] + 3)
            if x + 1 < w:
                best = min(best, dist[y, x + 1] + 3)
            if y + 1 < h and x + 1 < w:
                best = min(best, dist[y + 1, x + 1] + 4)
            if y + 1 < h and x - 1 >= 0:
                best = min(best, dist[y + 1, x - 1] + 4)
            dist[y, x] = best
    d = dist.astype(np.float32)
    mx = d.max()
    if mx > 0:
        d = d / mx
    # sqrt gives a rounder pillow shape
    d = np.sqrt(np.clip(d, 0, 1))
    return d


def image_to_heightmap_mesh(
    image_path: str,
    out_obj: str,
    max_grid: int = 160,
    depth_scale: float = 0.35,
    remove_bg: bool = True,
    mode: str = "pillow",  # relief | pillow
) -> Dict[str, Any]:
    img = Image.open(image_path).convert("RGBA")

    rembg_used = False
    if remove_bg:
        session = _try_import_rembg_session()
        if session is not None:
            try:
                img = _remove_bg_rembg(img, session=session)
                rembg_used = True
            except Exception:
                img = _remove_bg_simple(img)
        else:
            img = _remove_bg_simple(img)
        img = _crop_to_subject(img, pad=0.04)

    # keep aspect, fit into max_grid
    img.thumbnail((max_grid, max_grid), Image.LANCZOS)
    w, h = img.size
    if w < 8 or h < 8:
        raise RuntimeError("Imagem pequena demais após processamento.")

    arr = np.array(img.convert("RGBA")).astype(np.float32) / 255.0
    rgb = arr[:, :, :3]
    a = arr[:, :, 3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # build mask
    if remove_bg:
        mask = a > 0.18
    else:
        # no bg removal: use whole image but still try to avoid pure-white borders a bit
        mask = np.ones((h, w), dtype=bool)

    # keep largest component to kill noise
    if mask.any():
        mask = _largest_component(mask)

    # soften mask edges
    mask_f = mask.astype(np.float32)
    mask_f = _smooth_float(mask_f, 0.8)
    mask_bin = mask_f > 0.35
    if not mask_bin.any():
        mask_bin = mask
        mask_f = mask.astype(np.float32)

    # --- depth construction ---
    # 1) volume from distance transform (gives solid rounded body)
    dt = _distance_transform_approx(mask_bin)

    # 2) luminance detail (subtle). Invert a bit so darker areas don't create holes badly;
    # we use mid-centered luminance as gentle detail.
    lum_s = _smooth_float(lum * mask_f, 0.9)
    lum_detail = (lum_s - 0.5) * 0.25

    # 3) edge-aware-ish detail: local contrast
    lum_blur = _smooth_float(lum_s, 2.2)
    local = (lum_s - lum_blur) * 0.25

    depth = dt * 0.82 + np.clip(lum_detail + local, -0.12, 0.18) + 0.06
    depth = depth * mask_f
    depth = np.clip(depth, 0.0, 1.0)

    # smooth depth but preserve silhouette
    depth = _smooth_float(depth, 1.2)
    depth = depth * (mask_f > 0.2).astype(np.float32)
    # re-normalize inside mask
    mvals = depth[mask_bin]
    if mvals.size and mvals.max() > mvals.min():
        depth = (depth - mvals.min()) / (mvals.max() - mvals.min() + 1e-6)
        depth = depth * mask_f
    depth = np.clip(depth, 0.0, 1.0)

    # final mask used for mesh
    final_mask = mask_f > 0.30
    if not final_mask.any():
        raise RuntimeError("Não consegui separar o objeto da imagem. Tente uma imagem com fundo mais limpo.")

    # --- build mesh ---
    verts: List[Vec3] = []
    vidx = -np.ones((h, w), dtype=np.int32)
    # normalize to fit in a 2x2 square
    max_dim = max(w, h)
    sx = 2.0 / max_dim
    # center
    cx_off = w / 2.0
    cy_off = h / 2.0

    front_z = depth_scale
    back_z = -depth_scale * 0.55 if mode == "pillow" else -depth_scale * 0.15

    # front vertices
    for y in range(h):
        for x in range(w):
            if not final_mask[y, x]:
                continue
            px = (x - cx_off) * sx
            py = (cy_off - y) * sx
            pz = float(depth[y, x]) * front_z
            vidx[y, x] = len(verts)
            verts.append((px, py, pz))

    faces: List[Face] = []

    def add_face(i1: int, i2: int, i3: int):
        # i1,i2,i3 are 0-based indices into verts
        if i1 >= 0 and i2 >= 0 and i3 >= 0:
            faces.append((i1 + 1, i2 + 1, i3 + 1))

    # front faces
    for y in range(h - 1):
        for x in range(w - 1):
            i00 = int(vidx[y, x]); i10 = int(vidx[y, x + 1]); i01 = int(vidx[y + 1, x]); i11 = int(vidx[y + 1, x + 1])
            if i00 >= 0 and i11 >= 0 and i10 >= 0:
                add_face(i00, i11, i10)
            if i00 >= 0 and i01 >= 0 and i11 >= 0:
                add_face(i00, i01, i11)

    # back vertices
    back_offset = len(verts)
    for y in range(h):
        for x in range(w):
            if int(vidx[y, x]) < 0:
                continue
            px = (x - cx_off) * sx
            py = (cy_off - y) * sx
            if mode == "pillow":
                pz = -float(depth[y, x]) * abs(back_z)
            else:
                pz = back_z
            verts.append((px, py, pz))

    def bidx(y: int, x: int) -> int:
        v = int(vidx[y, x])
        return -1 if v < 0 else (back_offset + v)

    # back faces (reverse winding)
    for y in range(h - 1):
        for x in range(w - 1):
            i00 = bidx(y, x); i10 = bidx(y, x + 1); i01 = bidx(y + 1, x); i11 = bidx(y + 1, x + 1)
            if i00 >= 0 and i11 >= 0 and i10 >= 0:
                add_face(i00, i10, i11)
            if i00 >= 0 and i01 >= 0 and i11 >= 0:
                add_face(i00, i11, i01)

    # side walls on mask boundaries
    # horizontal/vertical neighbor checks; create quads between front and back
    for y in range(h):
        for x in range(w):
            f0 = int(vidx[y, x])
            if f0 < 0:
                continue
            bk0 = bidx(y, x)
            # left boundary
            if x == 0 or int(vidx[y, x - 1]) < 0:
                if y < h - 1 and int(vidx[y + 1, x]) >= 0:
                    f1 = int(vidx[y + 1, x]); bk1 = bidx(y + 1, x)
                    add_face(f0, bk1, bk0); add_face(f0, f1, bk1)
            # right boundary
            if x == w - 1 or int(vidx[y, x + 1]) < 0:
                if y < h - 1 and int(vidx[y + 1, x]) >= 0:
                    f1 = int(vidx[y + 1, x]); bk1 = bidx(y + 1, x)
                    add_face(f0, bk0, bk1); add_face(f0, bk1, f1)
            # top boundary
            if y == 0 or int(vidx[y - 1, x]) < 0:
                if x < w - 1 and int(vidx[y, x + 1]) >= 0:
                    f1 = int(vidx[y, x + 1]); bk1 = bidx(y, x + 1)
                    add_face(f0, bk0, bk1); add_face(f0, bk1, f1)
            # bottom boundary
            if y == h - 1 or int(vidx[y + 1, x]) < 0:
                if x < w - 1 and int(vidx[y, x + 1]) >= 0:
                    f1 = int(vidx[y, x + 1]); bk1 = bidx(y, x + 1)
                    add_face(f0, bk1, bk0); add_face(f0, f1, bk1)

    if len(verts) < 3 or len(faces) < 1:
        raise RuntimeError("Falha ao gerar malha 3D da imagem.")

    # write obj
    lines = ["# Forge3D heightmap mesh", "o image_mesh", "g image_mesh"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for f in faces:
        lines.append(f"f {f[0]} {f[1]} {f[2]}")
    Path(out_obj).write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "vertices": len(verts),
        "faces": len(faces),
        "width": w,
        "height": h,
        "engine": "heightmap",
        "mode": mode,
        "rembg": rembg_used,
    }

"""Labels and registration for local reference images (no learned multiview fusion)."""
from pathlib import Path
import json

# Stable API field names; 'front' is the existing required image upload.
EXTRA_ROLES = (
    "back", "profile_right", "profile_left",
    "front_threequarter_right", "front_threequarter_left",
    "back_threequarter_right", "back_threequarter_left",
)
PROFILE_ROLES = ("profile_right", "profile_left")
CHARACTER_MODES = frozenset(("auto", "humanoid", "creature", "universal"))
MAX_VIEWS = 8
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 80 * 1024 * 1024
MAX_PIXELS = 26_000_000

def load_manifest(path):
    """Return only recognized files inside the local job's reference directory."""
    if not path:
        return {}
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != 1 or not isinstance(data.get("views"), dict):
        raise ValueError("Manifesto de referências inválido.")
    refs = {}
    for role, file in data["views"].items():
        if role not in EXTRA_ROLES or not isinstance(file, str):
            raise ValueError("Rótulo de referência inválido.")
        item = (path.parent / file).resolve()
        if item.parent != (path.parent / "references").resolve() or not item.is_file():
            raise ValueError("Referência local ausente ou inválida.")
        refs[role] = item
    return refs

def role_summary(refs, mode):
    return {"uploaded": ["front", *[r for r in EXTRA_ROLES if r in refs]],
            "used_for_geometry": ["front"], "used_for_texture": ["front"],
            "retained_only": [r for r in EXTRA_ROLES if r in refs],
            "status": "pending_registration" if mode in CHARACTER_MODES else "single_image_engine",
            "reason": ("O motor selecionado usa somente a imagem frontal." if mode not in CHARACTER_MODES else
                       "Aguardando validação de silhuetas rotuladas.")}

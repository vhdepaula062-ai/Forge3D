import re
import random
from typing import Dict, Any, Tuple

# keyword -> (kind, default_params)
KEYMAP = [
    (["monster", "creature", "alien", "demon", "beast", "goblin", "orc", "troll", "ogre", "slime", "zombie", "dragon", "dinossauro", "dinosaur", "monstro", "criatura", "bicho"], ("monster", {"width": 1.2, "height": 1.4, "depth": 1.0})),
    (["robot", "mech", "droid", "androide", "robo", "robô", "bot"], ("robot", {"width": 1.0, "height": 1.6, "depth": 0.8})),
    (["character", "person", "human", "humanoid", "guy", "man", "woman", "hero", "npc", "boneco", "personagem"], ("character", {"width": 0.9, "height": 1.8, "depth": 0.6})),
    (["skull", "caveira", "crânio", "cranio", "head"], ("skull", {"width": 0.9, "height": 1.0, "depth": 1.0})),
    (["mushroom", "cogumelo", "shroom"], ("mushroom", {"width": 0.9, "height": 1.1, "depth": 0.9})),
    (["crystal", "gem", "diamond", "cristal", "gema", "joia"], ("crystal", {"width": 0.7, "height": 1.3, "depth": 0.7})),
    (["rocket", "spaceship", "ship", "foguete", "nave"], ("rocket", {"width": 0.7, "height": 1.8, "depth": 0.7})),
    (["potion", "bottle", "flask", "poção", "pocao", "garrafa", "frasco"], ("potion", {"width": 0.6, "height": 1.1, "depth": 0.6})),
    (["car", "vehicle", "truck", "carro", "veiculo", "carrinho"], ("car", {"width": 1.2, "height": 0.7, "depth": 2.0})),
    (["hammer", "mallet", "martelo"], ("hammer", {"width": 0.8, "height": 1.4, "depth": 0.4})),
    (["sword", "espada", "blade", "weapon", "knife", "faca", "adaga", "dagger"], ("sword", {"width": 0.25, "height": 1.4, "depth": 0.08})),
    (["shield", "escudo"], ("shield", {"width": 0.8, "height": 1.0, "depth": 0.12})),
    (["tree", "arvore", "árvore", "pine", "plant", "planta"], ("tree", {"width": 0.8, "height": 1.8, "depth": 0.8})),
    (["house", "casa", "hut", "cabana", "building", "predio", "prédio"], ("house", {"width": 1.6, "height": 1.4, "depth": 1.6})),
    (["tower", "torre", "castle", "castelo"], ("tower", {"width": 0.8, "height": 2.2, "depth": 0.8})),
    (["chair", "cadeira", "seat", "bench", "banco"], ("chair", {"width": 0.7, "height": 0.9, "depth": 0.7})),
    (["table", "mesa", "desk"], ("table", {"width": 1.4, "height": 0.75, "depth": 0.9})),
    (["chest", "bau", "baú", "treasure", "loot"], ("chest", {"width": 1.0, "height": 0.7, "depth": 0.7})),
    (["barrel", "barril", "drum", "keg"], ("barrel", {"width": 0.45, "height": 1.2, "depth": 0.45})),
    (["rock", "stone", "pedra", "rocha", "boulder"], ("rock", {"width": 1.0, "height": 0.8, "depth": 1.0})),
    (["crate", "box", "caixa", "wooden box", "container"], ("crate", {"width": 1.0, "height": 1.0, "depth": 1.0})),
    (["pedestal", "pillar", "stand", "plinth", "coluna"], ("pedestal", {"width": 0.8, "height": 1.0, "depth": 0.8})),
    (["wall", "muro", "parede", "fence"], ("wall", {"width": 2.2, "height": 1.2, "depth": 0.25})),
    (["ramp", "rampa", "slope"], ("ramp", {"width": 1.2, "height": 0.8, "depth": 2.0})),
    (["stairs", "stair", "escada", "steps", "degrau"], ("stairs", {"width": 1.2, "height": 1.0, "depth": 1.8})),
    (["platform", "plataforma", "floor", "base"], ("platform", {"width": 2.0, "height": 0.2, "depth": 2.0})),
    (["coin", "moeda", "token", "gold coin"], ("coin", {"width": 0.6, "height": 0.12, "depth": 0.6})),
    (["sign", "placa", "signpost", "board"], ("sign", {"width": 0.9, "height": 1.4, "depth": 0.2})),
    (["ring", "donut", "anel", "rosquinha", "torus"], ("ring", {"width": 1.0, "height": 0.35, "depth": 1.0})),
    (["sphere", "ball", "orb", "esfera", "bola"], ("sphere_asset", {"width": 1.0, "height": 1.0, "depth": 1.0})),
    (["cylinder", "pipe", "tube", "cilindro", "cano"], ("cylinder_asset", {"width": 0.8, "height": 1.4, "depth": 0.8})),
    (["cone", "pyramid", "piramide", "pirâmide"], ("cone_asset", {"width": 1.0, "height": 1.4, "depth": 1.0})),
    (["star", "estrela"], ("star", {"width": 1.0, "height": 1.0, "depth": 0.3})),
]

SIZE_WORDS = {
    "small": 0.7, "tiny": 0.5, "mini": 0.5, "little": 0.7,
    "big": 1.5, "large": 1.6, "huge": 2.2, "giant": 2.5, "massive": 2.8,
    "pequeno": 0.7, "pequena": 0.7, "grande": 1.6, "enorme": 2.2, "gigante": 2.5,
}
TALL_WORDS = {"tall", "alto", "alta", "high", "long", "longo", "comprido"}
WIDE_WORDS = {"wide", "largo", "larga", "broad", "fat", "gordo"}
FLAT_WORDS = {"flat", "plano", "plana", "low", "baixo", "baixa", "thin", "fino"}

# Fallback heuristics by category
CREATURE_HINTS = {"creature", "animal", "pet", "monster", "enemy", "boss", "npc", "character", "minion", "mob"}
OBJECT_HINTS = {"object", "prop", "asset", "model", "thing", "item", "objeto", "coisa"}


def parse_prompt(prompt: str) -> Tuple[str, Dict[str, Any]]:
    raw = (prompt or "").strip()
    p = raw.lower()
    # normalize common punctuation
    p = re.sub(r"[\s_]+", " ", p)

    chosen_kind = None
    params: Dict[str, Any] = {}

    # longest-keyword match priority by checking more specific entries first (KEYMAP order is specific->general)
    best_score = -1
    for keys, (kind, defaults) in KEYMAP:
        for key in keys:
            if re.search(r"\b" + re.escape(key.lower()) + r"\b", p) or (len(key) > 4 and key.lower() in p):
                score = len(key)
                if score > best_score:
                    best_score = score
                    chosen_kind = kind
                    params = dict(defaults)

    if not chosen_kind:
        # Heuristic fallback
        if any(w in p for w in CREATURE_HINTS):
            chosen_kind, params = "monster", {"width": 1.2, "height": 1.4, "depth": 1.0}
        elif any(w in p for w in ["spiky", "scary", "cute", "angry"]):
            chosen_kind, params = "monster", {"width": 1.2, "height": 1.4, "depth": 1.0}
        else:
            # default to a stylized hero prop rather than a plain crate
            chosen_kind, params = "monster", {"width": 1.1, "height": 1.3, "depth": 1.0}

    scale = 1.0
    for w, s in SIZE_WORDS.items():
        if re.search(r"\b" + re.escape(w) + r"\b", p):
            scale = s
            break
    params["width"] = float(params.get("width", 1.0)) * scale
    params["height"] = float(params.get("height", 1.0)) * scale
    params["depth"] = float(params.get("depth", 1.0)) * scale

    if any(re.search(r"\b" + re.escape(w) + r"\b", p) for w in TALL_WORDS):
        params["height"] = float(params.get("height", 1.0)) * 1.5
    if any(re.search(r"\b" + re.escape(w) + r"\b", p) for w in WIDE_WORDS):
        params["width"] = float(params.get("width", 1.0)) * 1.45
        params["depth"] = float(params.get("depth", 1.0)) * 1.45
    if any(re.search(r"\b" + re.escape(w) + r"\b", p) for w in FLAT_WORDS):
        params["height"] = max(0.08, float(params.get("height", 1.0)) * 0.35)

    # explicit numbers like 2m / 1.5 height
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|cm|u)?\b", p)
    if m and ("size" in p or "tamanho" in p or "scale" in p):
        v = float(m.group(1))
        if v > 10:
            v = v / 100.0
        factor = v / max(0.001, float(params.get("height", 1.0)))
        params["width"] = float(params.get("width", 1.0)) * factor
        params["depth"] = float(params.get("depth", 1.0)) * factor
        params["height"] = v

    # style hints passed through
    if any(w in p for w in ["spiky", "spike", "espinho", "pontudo"]):
        params["spiky"] = 1.0
    if any(w in p for w in ["cute", "fofo", "chibi"]):
        params["cute"] = 1.0
    if any(w in p for w in ["evil", "angry", "dark", "mal", "bravo"]):
        params["angry"] = 1.0

    params["seed"] = float(random.randint(1, 999999))
    params["prompt"] = raw[:200]
    return chosen_kind, params

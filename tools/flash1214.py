"""Flash 1214 publisher layouts shared by local registration and the download catalog."""
from dataclasses import dataclass
from pathlib import Path

from tools.gguf_reader import GGUFFile

BASE = "DeepSeek-V4.1-Flash-1214-"
PREFIX_1214 = BASE + "GSQ-RCO-IQ2_XXS"
DRAFT_1214 = BASE + "DSpark.gguf"
PROJECTOR_1214 = "mmproj-" + BASE + "BF16.gguf"
UNSLOTH_DRAFT = "dspark/dspark-" + BASE + "BF16.gguf"
UNSLOTH_VISION = "mmproj-BF16.gguf"
MAYA_DRAFT = ("dspark/dspark-xs2.json", "dspark/dspark-xs2.bin")
MAYA_VISION = ("vision/vision.json", "vision/vision.bin")
MAYA_CACHE = ".mantic-1214"


@dataclass(frozen=True)
class Layout:
    folder: str
    prefix: str
    count: int
    rows: str

    @property
    def maya(self):
        return self.folder.startswith("Maya-")

    @property
    def draft(self):
        if self.maya:
            return MAYA_DRAFT
        return (DRAFT_1214,) if self == ATOMIC else (UNSLOTH_DRAFT,)

    @property
    def vision(self):
        if self.maya:
            return MAYA_VISION
        return (PROJECTOR_1214,) if self == ATOMIC else (UNSLOTH_VISION,)

    def shard(self, i):
        return f"{self.prefix}-{i:05d}-of-{self.count:05d}.gguf"

    def files(self):
        shards = {f"{self.folder}/{self.shard(i)}" for i in range(1, self.count + 1)}
        return shards.union(self.draft, self.vision, {"SHA256SUMS"} if self == ATOMIC else set())


ATOMIC = Layout("IQ2_XXS", PREFIX_1214, 7, "IQ4_NL")
LAYOUTS = {
    "1214-unsloth-iq1_m": Layout("UD-IQ1_M", BASE + "UD-IQ1_M", 5, "IQ4_NL"),
    "1214-unsloth-iq2_xxs": Layout("UD-IQ2_XXS", BASE + "UD-IQ2_XXS", 6, "Q5_K"),
    "1214-maya-s": Layout("Maya-S", BASE + "Maya-S-IQ2_XXS", 6, "Q6_K"),
    "1214-maya-xs": Layout("Maya-XS", BASE + "Maya-XS-IQ1_S", 5, "Q6_K"),
}


def identify(folder, model):
    """Match manual registrations by first shard. Also handle configured destinations before download."""
    for name, layout in LAYOUTS.items():
        if (folder / layout.shard(1)).is_file():
            if model in LAYOUTS and name != model:
                raise ValueError(f"{folder} holds {name}, not {model}")
            return name
    if model in LAYOUTS:
        return model
    if (folder / ATOMIC.shard(1)).is_file():
        return "atomic"
    return None


def projector_path(folder, layout, settings):
    """Prefer the publisher's shared files, then a GGUF beside manually added shards."""
    if "mmproj_file" in settings and settings["mmproj_file"] is None:
        return None
    parent = folder.parent
    if layout.maya:
        if settings.get("mmproj_file") or all((parent / name).is_file() for name in layout.vision):
            return parent / MAYA_CACHE / "mmproj.gguf"
        return None
    shared = parent / layout.vision[0]
    local = folder / layout.vision[0]
    if shared.is_file() or settings.get("mmproj_file"):
        return shared
    return local if local.is_file() else None


def companions(cfg):
    layout = LAYOUTS.get(cfg.get("layout_1214"), ATOMIC)
    root = Path(cfg["draft_dir"])
    paths = [root / name for name in layout.draft]
    if cfg.get("mmproj_file"):
        paths.extend([root / name for name in layout.vision] if layout.maya else [Path(cfg["mmproj_file"])])
    return paths


def split_shards(paths, prefix):
    """Validate the GGUF directory before using any part of a 1214 set as a table."""
    layout = next((x for x in (ATOMIC, *LAYOUTS.values()) if x.prefix == prefix), None)
    if not layout or len(paths) != layout.count:
        raise ValueError(f"{paths[0]}: unsupported Flash 1214 shard set")
    expected = ["blk.1.engram_embd.weight", "blk.14.engram_embd.weight"] if layout.maya else [
        "per_layer_token_embd.weight"]
    tables = []
    table_rows = []
    names = []
    for i, path in enumerate(paths):
        if not path.is_file():
            raise ValueError(f"{path.name}: missing shard, download may still be in progress")
        if path.is_symlink() or path.stat().st_nlink != 1:
            raise ValueError(f"{path}: expected an independent regular file")
        try:
            gguf = GGUFFile(path)
            if i == 0:
                metadata = gguf.metadata
            if layout != ATOMIC and (gguf.metadata.get("split.no") != i or
                                     gguf.metadata.get("split.count") != layout.count or
                                     gguf.metadata.get("split.tensors.count") != metadata.get("split.tensors.count")):
                raise ValueError("inconsistent GGUF split metadata")
            size = path.stat().st_size
            end = 0
            for t in sorted(gguf.tensors, key=lambda tensor: tensor.offset):
                length = t.expected_bytes()
                if not length or gguf.data_start + t.offset + length > size:
                    raise ValueError(f"unsupported or incomplete tensor {t.name}")
                if t.offset < end or t.offset % gguf.alignment:
                    raise ValueError(f"overlapping or misaligned tensor {t.name}")
                names.append(t.name)
                end = t.offset + length
                if t.name.endswith(("per_layer_token_embd.weight", "engram_embd.weight")):
                    if (len(gguf.tensors) != 1 or len(tables) >= len(expected) or t.name != expected[len(tables)]
                            or t.type_name != layout.rows or len(t.shape) != 2 or t.shape[0] != 256):
                        raise ValueError(f"expected standalone {layout.rows} Engram tables of width 256 in layer order")
                    tables.append(path)
                    table_rows.append(t.shape[1])
        except Exception as e:
            raise ValueError(f"{path.name}: {e}") from e
    if len(tables) != len(expected):
        raise ValueError(f"{paths[0].parent}: expected {'two Engram tables' if layout.maya else 'one Engram table'}")
    if len(set(names)) != len(names):
        raise ValueError(f"{paths[0].parent}: duplicate tensor names in shard set")
    if layout != ATOMIC:
        if tables != paths[-len(tables):] or len(names) != metadata.get("split.tensors.count"):
            raise ValueError(f"{paths[0].parent}: incorrect Engram positions or tensor count")
        key = "deepseek41.engram." if layout.maya else "deepseek41.ple."
        sizes = metadata.get(key + ("primes" if layout.maya else "head_vocab_sizes"))
        if (metadata.get(key + "layers") != [1, 14] or not isinstance(sizes, list) or len(sizes) != 48
                or any(type(n) != int or n <= 0 for n in sizes)):
            raise ValueError(f"{paths[0]}: invalid Engram geometry")
        required = [sum(sizes[:24]), sum(sizes[24:])] if layout.maya else [sum(sizes)]
        if table_rows != required:
            raise ValueError(f"{paths[0].parent}: expected {required} Engram rows, found {table_rows}")
    return [p for p in paths if p not in tables], tables

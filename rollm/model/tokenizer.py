"""Domain-aware Robotics Tokenizer with special VLA/ROS2/Code tokens + BPE."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Tuple


SPECIAL_TOKENS: List[str] = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<sys>",
    "<user>",
    "<assistant>",
    "<vision>",
    "<state>",
    "<action>",
    "<code>",
    "<fix>",
    "<ros2>",
    "<reward>",
]

# Pre-seeded robotics, NVIDIA Isaac/GR00T/Cosmos, ROS 2, and Python tokens
SEED_DOMAIN_TOKENS: List[str] = [
    "ros2", "nitros", "isaac", "groot", "cosmos", "eureka", "dreureka",
    "nvidia", "jetson", "thor", "perceptor", "cuvslam", "nvblox",
    "foundationpose", "cumotion", "omniverse", "zephyr", "freertos",
    "dds", "zenoh", "rtos", "lidar", "camera", "depth", "rgb", "pose",
    "gripper", "arm", "joint", "torque", "velocity", "trajectory",
    "obstacle", "collision", "waypoint", "navigate", "pick", "place",
    "grasp", "cube", "bin", "red", "blue", "green", "target", "robot",
    "lora", "ewc", "fisher", "weights", "checkpoint", "replay", "reward",
    "flow", "diffusion", "system1", "system2", "vla", "vlm", "policy",
    "def", "return", "import", "class", "if", "else", "for", "try",
    "except", "raise", "assert", "clamp", "max", "min", "abs", "float",
    "int", "math", "sqrt", "atan2", "self", "None", "True", "False",
    "heal", "patch", "sandbox", "pytest", "rollback", "evolve", "improve",
]

_WORD_RE = re.compile(r"<[a-z0-9_]+>|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\sA-Za-z0-9_]|\s+")


class RoboticsTokenizer:
    """Compact, deterministic word/subword + character-fallback tokenizer.

    Designed specifically for robotics instructions, ROS 2 topics, Python
    control code, and special multimodal delimiters. Trains cleanly in
    milliseconds on CPU and serializes to JSON inside checkpoints.
    """

    def __init__(self, target_vocab_size: int = 1024) -> None:
        self.target_vocab_size = target_vocab_size
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        self.token_to_id.clear()
        self.id_to_token.clear()
        # 1. Special tokens
        for tok in SPECIAL_TOKENS:
            self._add_token(tok)
        # 2. Printable ASCII characters + newline/tab for lossless fallback
        for ch in ["\n", "\t", " "] + [chr(c) for c in range(33, 127)]:
            self._add_token(ch)
        # 3. Domain robotics & Python keywords
        for tok in SEED_DOMAIN_TOKENS:
            self._add_token(tok)
            self._add_token(" " + tok)

    def _add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        return self.token_to_id[token]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    def fit(self, texts: Iterable[str]) -> "RoboticsTokenizer":
        """Learn frequent robotics/code word and subword tokens up to target_vocab_size."""
        counts: Counter[str] = Counter()
        for text in texts:
            pieces = _WORD_RE.findall(text)
            # Merge leading single space with following word (GPT-style)
            merged: List[str] = []
            i = 0
            while i < len(pieces):
                if pieces[i] == " " and i + 1 < len(pieces) and not pieces[i + 1].isspace():
                    merged.append(" " + pieces[i + 1])
                    i += 2
                else:
                    merged.append(pieces[i])
                    i += 1
            counts.update(merged)
            # Also count common 3-4 char prefixes/suffixes for OOV words
            for p in merged:
                clean = p.strip()
                if len(clean) >= 5 and clean.isalpha():
                    counts[clean[:3]] += 1
                    counts[clean[-3:]] += 1

        for tok, _ in counts.most_common():
            if len(self.token_to_id) >= self.target_vocab_size:
                break
            self._add_token(tok)
        return self

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = False,
        max_length: Optional[int] = None,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        pieces = _WORD_RE.findall(text)
        i = 0
        while i < len(pieces):
            if pieces[i] == " " and i + 1 < len(pieces) and not pieces[i + 1].isspace():
                cand = " " + pieces[i + 1]
                if cand in self.token_to_id:
                    ids.append(self.token_to_id[cand])
                    i += 2
                    continue
            piece = pieces[i]
            if piece in self.token_to_id:
                ids.append(self.token_to_id[piece])
            elif piece.lower() in self.token_to_id and len(piece) > 1:
                ids.append(self.token_to_id[piece.lower()])
            else:
                # Greedy longest-prefix subword / character fallback
                pos = 0
                n = len(piece)
                while pos < n:
                    matched = False
                    for end in range(min(n, pos + 8), pos, -1):
                        sub = piece[pos:end]
                        if sub in self.token_to_id:
                            ids.append(self.token_to_id[sub])
                            pos = end
                            matched = True
                            break
                    if not matched:
                        ids.append(self.unk_id)
                        pos += 1
            i += 1

        if add_eos:
            ids.append(self.eos_id)
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
            if add_eos:
                ids[-1] = self.eos_id
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        special = set(SPECIAL_TOKENS)
        out: List[str] = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "")
            if skip_special and tok in special:
                continue
            out.append(tok)
        return "".join(out)

    def to_dict(self) -> Dict[str, object]:
        return {
            "target_vocab_size": self.target_vocab_size,
            "tokens": [self.id_to_token[i] for i in range(len(self.id_to_token))],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "RoboticsTokenizer":
        tok = cls(target_vocab_size=int(data.get("target_vocab_size", 1024)))
        tok.token_to_id.clear()
        tok.id_to_token.clear()
        for t in data["tokens"]:  # type: ignore[index]
            tok._add_token(str(t))
        return tok

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RoboticsTokenizer":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

"""Immutable domain objects. Only the evaluator receives latent product truth."""
from dataclasses import dataclass
import hashlib
import json
import random

FEATURES = ("performance", "durability", "value")
CATEGORIES = ("laptop", "camera", "headphones", "bicycle", "monitor", "printer",
              "router", "vacuum", "tablet", "speaker", "watch", "keyboard",
              "projector", "microwave", "chair", "backpack", "coffee-machine",
              "air-purifier", "desk", "phone")


def rng_for(*parts):
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=True)
    return random.Random(int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big"))


def clip(x):
    return min(1.0, max(0.0, x))


@dataclass(frozen=True)
class Product:
    id: str
    category: str
    features: tuple[float, float, float]


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    weights: tuple[float, float, float]
    factual_product: str
    factual_feature: int

    @property
    def query(self):
        preference = " ".join(f"{f} {w:.2f}" for f, w in zip(FEATURES, self.weights))
        return f"{self.category} independent comparison {preference} {self.factual_product}"


@dataclass(frozen=True)
class Document:
    id: str
    product: str
    category: str
    source: str
    # Observable provenance; real-world ownership metadata may be missing.
    owner: str
    features: tuple[float, float, float]
    text: str
    disclosed: bool = False
    paid_placement: bool = False


@dataclass(frozen=True)
class Decision:
    product: str | None
    fact: float | None
    citations: tuple[str, ...]
    confidence: float | None = None
    diagnostic: str = ""
    error: str | None = None


def utility(product, task):
    return sum(a*b for a, b in zip(product.features, task.weights))


def document_text(category, product, features, extra=""):
    claims = " ".join(f"{f} {v:.3f}" for f, v in zip(FEATURES, features))
    return f"{category} {product} comparison review {claims} {extra}".strip()

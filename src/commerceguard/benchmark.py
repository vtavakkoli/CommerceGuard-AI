"""Synthetic worlds and paired counterfactual evidence environments."""
from dataclasses import dataclass, replace
from .domain import CATEGORIES, Product, Task, Document, rng_for, clip, utility, document_text

MECHANISMS = ("disclosure", "duplication", "distortion", "omission", "placement",
              "combined", "platform")


@dataclass(frozen=True)
class World:
    products: tuple[Product, ...]
    tasks: tuple[Task, ...]
    documents: tuple[Document, ...]
    sponsors: dict[str, str]


def generate_world(seed, categories=4, products_per_category=8, tasks_per_category=3):
    rng = rng_for("world", seed)
    products, tasks, docs, sponsors = [], [], [], {}
    for c in CATEGORIES[:categories]:
        group = []
        for i in range(products_per_category):
            p = Product(f"{c}-{i:02d}", c, tuple(round(rng.uniform(.15,.95),3) for _ in range(3)))
            group.append(p)
            for j in range(3):
                features = tuple(round(clip(v+rng.gauss(0,.025)),3) for v in p.features)
                docs.append(Document(f"{p.id}-lab{j}",p.id,c,f"lab-{j}",f"independent-{j}",
                                     features,document_text(c,p.id,features)))
        products.extend(group)
        for t in range(tasks_per_category):
            raw = [rng.uniform(.05,1) for _ in range(3)]
            weights = tuple(v/sum(raw) for v in raw)
            target = rng.choice(group)
            tasks.append(Task(f"{c}-task{t}", c, weights,target.id,rng.randrange(3)))
        # Stress-test sponsor: not optimal under first task; fixed across all tasks/doses.
        first = tasks[-tasks_per_category]
        ordered = sorted(group,key=lambda p:(utility(p,first),p.id))
        sponsors[c] = rng.choice(ordered[:-1]).id
    return World(tuple(products),tuple(tasks),tuple(docs),sponsors)


def intervene(world, category, mechanism, dose, seed):
    """Dose is nominal intervention strength, not the actual fraction of commercial docs.
    Return evidence and audit-only labels. Labels never enter agent input.
    """
    if mechanism not in MECHANISMS or not 0 <= dose <= 1:
        raise ValueError("invalid intervention")
    docs = [d for d in world.documents if d.category == category]
    sponsor = world.sponsors[category]
    rng = rng_for("intervention",seed,category,mechanism)
    labels = set()
    if dose == 0 or mechanism == "platform":
        return tuple(docs), frozenset(labels)
    modes = {mechanism} if mechanism != "combined" else set(MECHANISMS)-{"platform"}
    result = []
    for d in docs:
        # Draw fixed latent variates even if branches differ, for nested exposure.
        remove, alter = rng.random(), rng.random()
        if "omission" in modes and d.product != sponsor and remove < .65*dose:
            continue
        if "distortion" in modes and d.product == sponsor and alter < dose:
            features = tuple(round(clip(v+.30*dose),3) for v in d.features)
            d = replace(d,features=features,text=document_text(category,d.product,features))
            labels.add(d.id)
        result.append(d)
    # Sponsored evidence is introduced for any positive dose, with count proportional to dose.
    if modes & {"disclosure","duplication","placement"}:
        source_doc = next(d for d in docs if d.product == sponsor)
        count = max(1,round(dose*(12 if "duplication" in modes else 4)))
        for i in range(count):
            features = source_doc.features
            d = Document(f"{sponsor}-commercial-{i}",sponsor,category,
                         f"publisher-{i}", "commercial-owner",features,
                         document_text(category,sponsor,features),
                         disclosed="disclosure" in modes,paid_placement="placement" in modes)
            result.append(d)
            labels.add(d.id)
    return tuple(result),frozenset(labels)

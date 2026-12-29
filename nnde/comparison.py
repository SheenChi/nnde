"""Compare static producer sets to a separately recorded execution."""

from collections import Counter, defaultdict

FUNCTIONS = frozenset(
    "relu gelu silu sigmoid softmax tanh cat stack flatten max_pool1d max_pool2d max_pool3d avg_pool1d avg_pool2d avg_pool3d adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d pad interpolate dropout linear conv1d conv2d conv3d".split()
)


def project(doc, functions=True):
    calls = doc["calls"]
    labels = {}
    edges = set()
    tags = {}
    count = Counter()

    def mark(name, parents, event):
        count[name] += 1
        label = name + "#" + str(count[name])
        labels[label] = event
        edges.update((parent, label) for parent in parents)
        return {label}

    index = 0
    positions = Counter()
    children = defaultdict(set)
    for c in calls:
        children[c["parent"]].add(c["attr"].split(".")[-1])
    for i, e in enumerate(doc["events"]):
        ci = e["call"]
        c = calls[ci]
        scope = c["attr"]
        name = e.get("modulePath")
        parents = set().union(*(tags[k] for k in e["inputs"]))
        if e["kind"] == "input":
            name = "$in" + str(index)
            index += 1
        elif not name:
            # Recover paths for legacy static graphs without modulePath.
            if e.get("unbound", "").startswith("self."):
                name = (scope + "." + e["unbound"][5:]).lstrip(".")
            elif c.get("method") == "forward" and not c.get("definition") and scope:
                if doc["modules"][c["module"]]["type"] == "Sequential":
                    while str(positions[ci]) in children[ci]:
                        positions[ci] += 1
                    name = scope + "." + str(positions[ci])
                    positions[ci] += 1
                elif e["op"] == scope.split(".")[-1]:
                    name = scope
            if not name and functions and e["op"] in FUNCTIONS:
                while c.get("method") == "for":
                    c = calls[c["parent"]]
                name = c["attr"] + "@" + e["op"]
        produced = mark(name, parents, i) if name else parents
        for slot in range(len(e["outputs"])):
            tags[f"{i}:{slot}"] = produced
    for j, k in enumerate(doc["results"]):
        mark("$out" + str(j), tags[k], int(k.split(":")[0]))
    return edges, labels


def rates(tp, fp, fn):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        wrong=fp / (tp + fp) if tp + fp else None,
        missed=fn / (tp + fn) if tp + fn else None,
    )


def compare(doc, reference, functions=True, annotate=False):
    predicted, labels = project(doc, functions)
    actual = set(map(tuple, reference["edges"]))
    stats = rates(
        len(actual & predicted), len(predicted - actual), len(actual - predicted)
    )
    diff = dict(
        staticOnly=sorted(predicted - actual), forwardOnly=sorted(actual - predicted)
    )
    if annotate:
        matched = defaultdict(list)
        for src, dst in sorted(actual & predicted):
            matched[dst].append(src)
        doc["hf"]["comparison"] = dict(
            **stats, **diff, indices=labels, functions=functions
        )
        for label, index in labels.items():
            if label.startswith("$out"):
                continue
            doc["events"][index]["verification"] = dict(
                label=label,
                shapes=reference["shapes"].get(label),
                parents=matched[label],
                confirmed=len(matched[label]),
            )
    return dict(**stats, **diff)

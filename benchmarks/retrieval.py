"""Matched single-hop and two-hop records for lexical and graph RAG."""

import heapq
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass


def terms(text):
    return re.findall(r"[a-z]+[0-9]*|[0-9]+", text.lower())


class Index:
    """BM25 postings with optional document edges through explicit route IDs."""

    def __init__(self, records, graph=False):
        self.postings = defaultdict(list)
        self.edges = defaultdict(list)
        self.size = len(records)
        lengths = []
        for i, record in enumerate(records):
            tokens = terms(record)
            lengths.append(len(tokens))
            for word, frequency in Counter(tokens).items():
                self.postings[word].append((i, frequency))
                if graph and re.fullmatch("r[0-9]+", word):
                    self.edges[word].append(i)
        mean = sum(lengths) / self.size
        self.norm = [1.2 * (0.25 + 0.75 * x / mean) for x in lengths]
        self.neighbors = defaultdict(list)
        for group in self.edges.values():
            for i in group:
                self.neighbors[i].extend(j for j in group if j != i)

    def scores(self, query):
        scores = Counter()
        for word in sorted(set(terms(query))):
            entries = self.postings.get(word, ())
            idf = math.log((self.size + 1) / (len(entries) + 0.5))
            for i, tf in entries:
                scores[i] += idf * tf * 2.2 / (tf + self.norm[i])
        return scores

    def search(self, query, limit):
        scores = self.scores(query)
        ranked = heapq.nsmallest(limit, scores, key=lambda i: (-scores[i], i))
        selected = {}
        for i in ranked:
            selected[i] = None
            for adjacent in self.neighbors.get(i, ()):
                selected[adjacent] = None
        return list(selected)[:limit]


@dataclass
class Example:
    records: list[str]
    blocks: list[list[int]]
    query: str
    target: str
    evidence: set[int]


def corpus(model, length, example, hops, depth, block=32, seed=42):
    """Keep record IDs, answer and question stable across document lengths."""
    if (
        length < 4 * block
        or length % (2 * block)
        or hops not in (1, 2)
        or not 0 <= depth <= 1
    ):
        raise ValueError(
            "Use at least four blocks, an even block count, one or two hops and depth in [0,1]"
        )
    rng = random.Random(seed + example)
    cities = [
        "Paris",
        "London",
        "Rome",
        "Berlin",
        "Boston",
        "Chicago",
        "Dallas",
        "Denver",
        "Seattle",
        "Austin",
        "Portland",
        "Miami",
        "Tokyo",
        "Madrid",
    ]
    count = length // (2 * block)
    ids = rng.sample(range(10000, 99999), count)
    routes = rng.sample(range(10000, 99999), count)
    # Draw target independently of corpus size.
    city = random.Random(seed + example).choice(cities)

    def pair(i):
        dest = city if i == 0 else rng.choice(cities)
        return (
            f"Dispatch note. Order O{ids[i]} has been assigned to route R{routes[i]}.\n",
            f"Route R{routes[i]} has final destination {dest}.\n",
        )

    link, answer = pair(0)
    records = [r for i in range(1, count) for r in pair(i)]
    rng.shuffle(records)
    pos = round(depth * (2 * count - 1))
    anchor = (pos + count) % (2 * count)
    for index, record in sorted([(pos, answer), (anchor, link)]):
        records.insert(index, record)
    pad = model.encode("\n")
    if len(pad) != 1:
        raise ValueError("Expected one newline token")
    blocks = []
    for record in records:
        tokens = model.encode(record)
        if len(tokens) > block:
            raise ValueError("Increase record block size")
        blocks.append(tokens + pad * (block - len(tokens)))
    subject = f"order O{ids[0]}" if hops == 2 else f"route R{routes[0]}"
    return Example(
        records,
        blocks,
        f"The final destination of {subject} is",
        " " + city,
        {pos, anchor} if hops == 2 else {pos},
    )

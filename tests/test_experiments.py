import pytest

from benchmarks.experiments import Grid, compare_devices
from benchmarks.retrieval import Index, corpus


class Encoder:
    def encode(self, text):
        return text.split() or ["\n"]


def test_graph_expansion():
    for size in (128, 2048, 131072):
        for depth in (0, 0.5, 1):
            case = corpus(Encoder(), size, 7, 2, depth)
            assert sum(map(len, case.blocks)) == size
            index = Index(case.records, graph=True)
            assert set(index.search(case.query, 2)) == case.evidence
            assert len(index.search(case.query, 1)) == 1
            assert index.search("unknown", 2) == []
            assert case.target in case.records[round(depth * (size // 32 - 1))]


def test_grid_deduplicates_baselines():
    grid = Grid(
        methods=("prompt", "bm25", "external"),
        keys=("bf16", "fp4"),
        candidates=(None, 8),
        lengths=(128,),
        hops=(2,),
    )
    assert grid.trials() == 6
    with pytest.raises(ValueError):
        Grid(lengths=(129,)).trials()


def test_paired_diagnostics():
    fields = "revision model weights slots query target example seed hops depth method key value k candidate scope gate threshold block chunk passages"
    a = dict.fromkeys(fields.split())
    a.update(
        device="cpu:0",
        kind="cpu",
        prediction=2,
        target_probability=0.25,
        first_layer=3,
        layer_topk=[[[2, 3]], [[4, 1]]],
    )
    b = {
        **a,
        "device": "cuda:0",
        "kind": "L4",
        "prediction": 1,
        "layer_topk": [[[3, 2]], [[4, -1]]],
    }
    (pair,) = compare_devices([a, b])
    assert pair["layer_jaccard"] == [1, 0.5]
    assert pair["first_changed_layer"] == 4
    assert not pair["same_top1"]
    assert not compare_devices([a, {**b, "seed": 2}])

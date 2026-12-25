"""Regression coverage for the no-settings notebook and linked block lookup."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.hybrid import BlockStore, HybridIndex
from benchmarks.presets import QWEN, SWEEPS
from engrax.bank import BankLayer


def test_fixed_sweeps():
    assert QWEN == "Qwen/Qwen2.5-3B-Instruct"
    assert [
        (
            s.name,
            s.lengths,
            s.weights,
            s.keys,
            s.top_k,
            s.candidates,
            s.examples,
            s.tokens,
        )
        for s in SWEEPS
    ] == [
        (
            "quality",
            (512, 2048),
            ("bf16",),
            ("bf16", "int8", "fp4"),
            (4,),
            (None, 16),
            40,
            4,
        ),
        (
            "scaling",
            (2048, 8192, 32768, 131072),
            ("bf16",),
            ("int8",),
            (4,),
            (None,),
            4,
            16,
        ),
        (
            "compression",
            (2048,),
            ("bf16", "int8"),
            ("int8", "fp4"),
            (4, 8),
            (None, 16),
            8,
            8,
        ),
    ]
    n = json.loads(Path("notebooks/qwen_retrieval.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(line for line in cell["source"] if not line.startswith("%"))
            assert "@param" not in code
            compile(code, "notebook", "exec")


class Toy:
    embedding = jnp.eye(4)
    calls = 0

    def encode(self, text):
        return [1]

    def prepare(self, batch, first, fmt, candidate_k):
        self.calls += 1
        ids, lengths = batch
        x = ids[None, :, None, :, None]
        valid = (jnp.arange(ids.shape[1]) < lengths[:, None])[None]
        return BankLayer(
            x,
            x,
            x,
            valid,
            positions=valid,
            document_ids=valid,
            originals=x if candidate_k else None,
        )


def test_vectors_and_graph():
    model = Toy()
    records = ["Ticket R1", "City R2", "City R1"]
    index = HybridIndex(model, records, [[1], [2], [3]])
    assert index.search("unseen", [1]) == [0, 2]
    assert index.search("unseen", [2], limit=1) == [1]
    assert index.search("ticket", [2]) == [0, 2]


def test_gather_is_reusable_and_ordered(tmp_path):
    model = Toy()
    store = BlockStore(
        model, [[1, 2], [3, 4], [5, 6]], "int8", tmp_path, True, batch_size=2
    )
    assert model.calls == 2
    bank = store.select([[2, 0], [1, 2]])
    np.testing.assert_array_equal(
        bank.values[0, :, 0, :, 0], [[5, 6, 1, 2], [3, 4, 5, 6]]
    )
    np.testing.assert_array_equal(bank.positions[0, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(bank.document_ids[0, 0], [2, 2, 0, 0])
    assert bank.originals is None
    assert store.select([[1, 0]], True).originals is not None
    assert model.calls == 2
    with pytest.raises(ValueError):
        store.select([[-1, 0]])


def test_padding_does_not_consume_positions(tmp_path):
    store = BlockStore(Toy(), [[4, 0], [3, 1]], "int8", tmp_path, lengths=[1, 2])
    bank = store.select([[0, 1]])
    np.testing.assert_array_equal(bank.valid_mask[0, 0], [True, False, True, True])
    np.testing.assert_array_equal(bank.positions[0, 0], [0, 0, 1, 2])

"""BM25 and checkpoint embedding retrieval over linked, independently encoded blocks."""

import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.retrieval import Index


@jax.jit
def _vectors(embedding, ids, lengths):
    mask = jnp.arange(ids.shape[1]) < lengths[:, None]
    x = jnp.where(mask[..., None], embedding[ids], 0).sum(1, dtype=jnp.float32)
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class HybridIndex:
    """Fuse normalized lexical scores and cosine similarity, then expand route edges."""

    def __init__(self, model, records, blocks):
        self.index = Index(records, graph=True)
        self.embedding = model.embedding
        lengths = self.lengths = [len(model.encode(r)) for r in records]
        self.vectors = jnp.concatenate(
            [
                _vectors(
                    self.embedding,
                    jnp.array(blocks[i : i + 128]),
                    jnp.array(lengths[i : i + 128]),
                )
                for i in range(0, len(records), 128)
            ]
        ).block_until_ready()

    def search(self, text, ids, limit=2):
        vector = _vectors(self.embedding, jnp.array([ids]), jnp.array([len(ids)]))[0]
        similarities = np.asarray(self.vectors @ vector)
        lexical = self.index.scores(text)
        scores = np.zeros(len(similarities), np.float32)
        for i, s in lexical.items():
            scores[i] = s
        scores /= max(float(scores.max()), 1e-8)
        fused = 0.65 * scores + 0.35 * similarities
        selected = {}
        for i in np.argsort(-fused, kind="stable").tolist():
            selected[i] = None
            for neighbor in self.index.neighbors.get(i, ()):
                selected[neighbor] = None
            if len(selected) >= limit:
                break
        return list(selected)[:limit]


class BlockStore:
    """Disk-backed corpus. Only the requested blocks are transferred into attention."""

    def __init__(
        self, model, blocks, fmt, folder, retain=False, batch_size=16, lengths=None
    ):
        count = len(blocks)
        if not count or batch_size < 1:
            raise ValueError("Expected records and positive batch size")
        self.block = len(blocks[0])
        if lengths is None:
            lengths = [self.block] * count
        if len(lengths) != count or any(n < 1 or n > self.block for n in lengths):
            raise ValueError("Invalid record lengths")
        self.size = 0
        self.count = count
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        for start in range(0, count, batch_size):
            batch = blocks[start : start + batch_size]
            ids = jnp.array(batch, jnp.int32)
            valid_lengths = jnp.array(lengths[start : start + len(batch)], jnp.int32)
            bank = model.prepare(
                (ids, valid_lengths), 0, fmt, candidate_k=16 if retain else None
            )
            # Store by record rather than by layer for contiguous, random record reads.
            if start == 0:
                self.size = (
                    sum(x.nbytes for x in jax.tree.leaves(bank)) * count // len(batch)
                )
                if shutil.disk_usage(self.folder).free < self.size + 128 * 1024**2:
                    raise OSError("Insufficient scratch disk for KV blocks")
                self.data = bank._replace(
                    **{
                        name: np.memmap(
                            self.folder / name,
                            mode="w+",
                            dtype=x.dtype,
                            shape=(count, x.shape[0], *x.shape[2:]),
                        )
                        for name, x in bank._asdict().items()
                        if x is not None
                    }
                )
            for dest, x in zip(
                jax.tree.leaves(self.data), jax.tree.leaves(bank), strict=True
            ):
                dest[start : start + len(batch)] = np.asarray(x).swapaxes(0, 1)
            del bank
            if count > 256 and start % (batch_size * 32) == 0:
                print("Indexed records", start + len(batch), "/", count, flush=True)
        for x in jax.tree.leaves(self.data):
            x.flush()

    def select(self, indices, rerank=False):
        """Gather [batch, passages] in ranking order, using a compact local timeline."""
        ids = np.asarray(indices, dtype=np.int32)
        if ids.ndim != 2 or not ids.size or ids.min() < 0 or ids.max() >= self.count:
            raise ValueError("Invalid block selection")
        if rerank and self.data.originals is None:
            raise ValueError("Store requires retained originals for reranking")
        view = self.data if rerank else self.data._replace(originals=None)

        def join(x):
            # [batch, passages, layers, (heads), tokens, (width)]
            y = x[ids]
            if y.ndim == 4:
                return jnp.asarray(
                    y.transpose(2, 0, 1, 3).reshape(y.shape[2], len(ids), -1)
                )
            return jnp.asarray(
                y.transpose(2, 0, 3, 1, 4, 5).reshape(
                    y.shape[2], len(ids), y.shape[3], -1, y.shape[-1]
                )
            )

        bank = jax.tree.map(join, view)
        shape = bank.valid_mask.shape
        return bank._replace(
            positions=jnp.cumsum(bank.valid_mask.astype(jnp.int32), axis=-1) - 1,
            document_ids=jnp.broadcast_to(
                jnp.repeat(jnp.array(ids), self.block, axis=1), shape
            ),
        )

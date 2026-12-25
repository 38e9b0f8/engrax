"""Full checkpoint next-token probes, paired controls and retrieval metrics."""

import argparse
import json
import math
import time

import jax
import jax.numpy as jnp

from benchmarks.cases import generate_cases, workplace_cases
from benchmarks.decoder import MODELS, load_model
from benchmarks.outputs import output_path


def start_layer(decoder, scope):
    depth = len(decoder.layers)
    if scope == "all":
        return 0
    if scope == "last_quarter":
        return 3 * depth // 4
    if scope == "last_half":
        return depth // 2
    raise ValueError("choose all, last_half or last_quarter")


def evaluate_checkpoint(
    model: str = MODELS[0],
    key_format: str = "int8",
    *,
    offline: bool = False,
    decoder=None,
    scope="last_quarter",
    gate=0.1,
    threshold=0.25,
    count=0,
    seed=42,
    batch_size=4,
    candidate_k=None,
    value_format="bf16",
    dataset="controlled",
) -> dict:
    """Compare final logits with dense attention, then optionally run paired cases."""
    if not 0 <= gate <= 1 or count < 0 or batch_size < 1:
        raise ValueError(
            "Gate must be in [0,1], count nonnegative and batch size positive"
        )
    if decoder is None:
        decoder = load_model(model, offline)
    document = "The secret color assigned to the town of Norvik is blue. The town of Selka uses red."
    prompt = "The secret color assigned to the town of Norvik is"
    target = " blue"
    first = start_layer(decoder, scope)
    batch = decoder.batch([prompt], len(decoder.encode(prompt)))
    banks = decoder.prepare(
        decoder.batch([document], max(32, candidate_k or 0)),
        0,
        key_format,
        candidate_k,
        value_format,
    )
    reference, _ = decoder.forward(batch)
    baseline, _ = decoder.forward(batch, banks, gate=0.0, candidate_k=candidate_k)
    delta = float(jnp.max(jnp.abs(reference - baseline)))
    if not math.isfinite(delta) or delta > 0.25:
        raise RuntimeError(
            f"Disabled memory differs from dense reference (max logit error {delta})"
        )
    extended, hits = decoder.forward(
        batch,
        jax.tree.map(lambda a: a[first:], banks),
        gate=gate,
        threshold=threshold,
        candidate_k=candidate_k,
    )
    if extended.devices() != {jax.device_put(0).device} or not bool(
        jnp.isfinite(extended).all()
    ):
        raise RuntimeError("Invalid checkpoint output")
    result = {
        "model": model,
        "revision": decoder.revision,
        "weights": "pretrained",
        "key_format": key_format,
        "value_format": value_format,
        "candidate_k": candidate_k,
        "layers": len(decoder.layers),
        "scope": scope,
        "memory_layers": list(range(first, len(decoder.layers))),
        "gate": gate,
        "threshold": threshold,
        "output_device": str(extended.device),
        "document": document,
        "prompt": prompt,
        "target": target,
        "accepted_final_slots": int((hits >= 0).sum()),
        "max_disabled_logit_error": delta,
    }
    for label, logits in (("empty_bank", baseline), ("with_memory", extended)):
        probs = jax.nn.softmax(logits[0])
        result[label] = {
            "top_token": decoder.tokenizer.decode([int(probs.argmax())]),
            "target_probability": float(probs[decoder.encode(target)[0]]),
        }
    if count:
        result["evaluation"] = evaluate_cases(
            decoder, count, seed, batch_size, first, gate, dataset, threshold
        )
    return result


def evaluate_cases(decoder, count, seed, batch_size, first, gate, dataset, threshold):
    """Evaluate the same prompts across conditions, excluding bank build and compilation from timings."""
    cases = {"workplace": workplace_cases, "controlled": generate_cases}[dataset](
        count, seed
    )
    metrics = {}
    records = []
    conditions = (
        "no_memory",
        "in_prompt",
        "full_prefix",
        "prefix_top4",
        "bf16",
        "int8",
        "fp4",
        "irrelevant",
        "conflicting",
    )
    prompt_width = max(len(decoder.encode(c.prompt)) for c in cases)
    doc_width = max(
        len(decoder.encode(s + "\n"))
        for c in cases
        for s in (c.document, c.irrelevant, c.conflicting)
    )
    for start in range(0, count, batch_size):
        group = cases[start : start + batch_size]
        prompts = decoder.batch([c.prompt for c in group], prompt_width)
        full = decoder.batch(
            [c.document + "\n" + c.prompt for c in group], doc_width + prompt_width + 4
        )
        target_ids = [decoder.encode(c.target) for c in group]
        if any(
            len(ids) != 1
            or decoder.encode(c.prompt + c.target) != decoder.encode(c.prompt) + ids
            for c, ids in zip(group, target_ids, strict=True)
        ):
            raise ValueError("The evaluation requires single-token continuations")
        targets = jnp.array(target_ids).ravel()
        offsets = jnp.array(
            [len(decoder.encode(c.document[: c.answer_offset])) for c in group]
        )
        for c, slot, answer in zip(group, offsets.tolist(), target_ids, strict=True):
            if decoder.encode(c.document)[slot] != answer[0]:
                raise ValueError("Incorrect answer offset")
        entries = [
            {
                "prompt": c.prompt,
                "document": c.document,
                "target": c.target,
                "irrelevant": c.irrelevant,
                "conflicting": c.conflicting,
            }
            for c in group
        ]
        prefix_banks = None
        for name in conditions:
            batch = full if name == "in_prompt" else prompts
            banks = None
            options = {"gate": gate, "threshold": threshold}
            if name == "full_prefix":
                docs = decoder.batch([c.document + "\n" for c in group], doc_width)
                prefix_banks = banks = decoder.prepare(docs, 0, "bf16")
                options = {"gate": 1.0, "threshold": -2.0, "top_k": doc_width}
            elif name == "prefix_top4":
                banks = prefix_banks
                options = {"gate": 1.0, "threshold": -2.0, "top_k": 4}
            elif name == "bf16":
                banks = jax.tree.map(lambda a: a[first:], prefix_banks)
                prefix_banks = None
            elif name not in ("no_memory", "in_prompt"):
                source = name if name in ("irrelevant", "conflicting") else "document"
                docs = decoder.batch(
                    [getattr(c, source) + "\n" for c in group], doc_width
                )
                banks = decoder.prepare(
                    docs, first, name if source == "document" else "int8"
                )
            jax.block_until_ready((batch, banks))
            if start == 0 or len(group) != batch_size:
                jax.block_until_ready(decoder.forward(batch, banks, **options))
            begin = time.perf_counter()
            logits, hits = jax.block_until_ready(
                decoder.forward(batch, banks, **options)
            )
            elapsed = (time.perf_counter() - begin) * 1000
            logp = jax.nn.log_softmax(logits)[jnp.arange(len(group)), targets]
            guesses = logits.argmax(-1)
            if not bool(jnp.isfinite(logp).all()):
                raise ValueError(f"Nonfinite target score for {name}")
            m = metrics.setdefault(
                name, {"correct": 0, "logp": 0.0, "p": 0.0, "ms": 0.0, "recall": []}
            )
            m["correct"] += int((guesses == targets).sum())
            m["logp"] += float(logp.sum())
            m["p"] += float(jnp.exp(logp).sum())
            m["ms"] += elapsed
            if name in ("bf16", "int8", "fp4", "prefix_top4"):
                found = (
                    (hits == offsets[:, None, None, None]).any(-1).mean((1, 2)).tolist()
                )
                m["recall"].extend(found)
            for i, entry in enumerate(entries):
                entry[name + "_prediction"] = {
                    "top": decoder.tokenizer.decode([int(guesses[i])]),
                    "probability": float(jnp.exp(logp[i])),
                }
        records.extend(entries)
    summary = {
        name: {
            "exact_match": m["correct"] / count,
            "target_probability": m["p"] / count,
            "target_perplexity": math.exp(-m["logp"] / count),
            "ms_per_example": m["ms"] / count,
            "answer_recall_at_4": sum(m["recall"]) / count if m["recall"] else None,
        }
        for name, m in metrics.items()
    }
    return {
        "count": count,
        "dataset": dataset,
        "seed": seed,
        "batch_size": batch_size,
        "summary": summary,
        "controls": {
            "full_prefix": "All layers, BF16, all slots, no cutoff, gate 1",
            "prefix_top4": "All layers, BF16, four slots, no cutoff, gate 1",
            "sparse": "BF16 values, four slots, no rerank, selected gate, scope and threshold",
            "negative": "INT8 keys, sparse controls",
        },
        "examples": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--scope", choices=["all", "last_half", "last_quarter"], default="last_quarter"
    )
    parser.add_argument("--gate", type=float, default=0.1)
    parser.add_argument(
        "--dataset", choices=["controlled", "workplace"], default="controlled"
    )
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    report = evaluate_checkpoint(
        args.model,
        scope=args.scope,
        gate=args.gate,
        threshold=args.threshold,
        count=args.count,
        batch_size=args.batch_size,
        dataset=args.dataset,
    )
    path = output_path(
        "benchmarks",
        f"quality_{args.model.split('/')[-1]}_{args.scope}_{args.gate}_{args.threshold}_{args.dataset}_{args.count}.json",
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(path, report.get("evaluation", {}).get("summary"))

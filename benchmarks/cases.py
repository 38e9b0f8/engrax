"""Seeded fictional records with explicit answer spans and matched controls."""

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    document: str
    prompt: str
    target: str
    irrelevant: str
    conflicting: str
    answer_offset: int


def generate_cases(count: int = 200, seed: int = 42) -> list[Case]:
    """Balance four tasks and randomize the order of the relevant record."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    colors = [
        "blue",
        "red",
        "green",
        "yellow",
        "black",
        "white",
        "silver",
        "orange",
        "purple",
        "gold",
    ]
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
    tasks = [
        ("Shipping log", "The destination for shipment", cities),
        ("Visitor access", "The badge color for team", colors),
        ("Service desk", "The office handling ticket", cities),
        ("Warehouse manifest", "The label color for container", colors),
    ]
    cases = []
    for i in range(count):
        title, field, answers = tasks[i % len(tasks)]
        a, b, c = rng.sample(answers, 3)
        number = 1000 + i
        prefix = f"{field} {number} is"
        other = f"{field} {number + count} is {b}."
        before, after = (other + " ", "") if rng.randrange(2) else ("", " " + other)
        start = f"{title}. {before}{prefix}"
        document = f"{start} {a}.{after}"
        cases.append(
            Case(
                document,
                prefix,
                " " + a,
                f"Maintenance report. Building {number + 2 * count} needs a replacement door. Inspection is scheduled for Friday.",
                f"{start} {c}.{after}",
                len(start),
            )
        )
    return cases


def workplace_cases(count: int, seed: int = 42) -> list[Case]:
    """Fictional, paraphrased handovers with irrelevant details and stale records."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    templates = [
        (
            "From: dispatch. Re: order {id}. The original delivery to {old} was cancelled. After checking the revised bill of lading, the freight team booked the replacement truck to",
            "Receiving closes at 16:00 local time. Please forward the paperwork to the depot.",
            "The final destination of order {id} is",
        ),
        (
            "Case {id} | customer support. The branch in {old} logged the initial report. A routing update came in after lunch. Effective immediately, ownership has moved to the team based in",
            "Do not reopen the original ticket. The next review is scheduled for Thursday.",
            "Which city now handles ticket {id}? The answer is",
        ),
        (
            "Travel desk, request {id}. The connection through {old} has been confirmed. Ignore the tentative itinerary from last week. The conference itself takes place in",
            "The hotel is within walking distance of the venue. Keep all receipts for reimbursement.",
            "The conference city for booking {id} is",
        ),
        (
            "Re: equipment return {id}. The service center in {old} no longer accepts this model. Use the prepaid shipping label addressed to our repair facility in",
            "Remove the batteries before shipping. Tracking should update within two days.",
            "For return {id}, send the equipment to",
        ),
    ]
    result = []
    for i in range(count):
        answer, old, wrong = rng.sample(
            [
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
            ],
            3,
        )
        intro, end, question = templates[i % len(templates)]
        start = intro.format(id=i + 5000, old=old)
        result.append(
            Case(
                f"{start} {answer}. {end}",
                question.format(id=i + 5000),
                " " + answer,
                f"Operations bulletin {i + 8000}. The front desk will close early on Friday for staff training. Outstanding requests will be processed on Monday.",
                f"{start} {wrong}. {end}",
                len(start),
            )
        )
    return result

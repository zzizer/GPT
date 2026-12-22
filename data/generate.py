"""Generate synthetic training text that you can check by eye.

    python data/generate.py --kind all --size 20000 --seed 1337

Writes data/raw/<kind>.txt. Every example is one "document" that ends with
a blank line, so the model also learns where an example stops.
"""
import argparse
import os
import random

NAMES = ["Amara", "Okello", "Nia", "Juma", "Lena", "Tomas", "Aisha", "Kofi"]
ANIMALS = ["cat", "dog", "goat", "hen", "cow", "duck"]
PLACES = ["market", "river", "school", "farm", "garden", "hill"]
THINGS = ["a red ball", "a blue cup", "some bread", "a small box", "a green hat"]
FEELINGS = ["happy", "tired", "hungry", "surprised", "calm"]

CAPITALS = {"Kenya": "Nairobi", "Uganda": "Kampala", "Tanzania": "Dodoma",
            "Rwanda": "Kigali", "Ghana": "Accra", "Nigeria": "Abuja",
            "France": "Paris", "Japan": "Tokyo", "Canada": "Ottawa", "Peru": "Lima"}
COLOURS = {"the sky": "blue", "grass": "green", "snow": "white",
           "coal": "black", "a banana": "yellow", "blood": "red"}


def arithmetic(rng, max_n=99):
    a, b = rng.randint(0, max_n), rng.randint(0, max_n)
    if rng.random() < 0.5:
        return f"{a}+{b}={a + b}"
    a, b = max(a, b), min(a, b)          # keep answers positive
    return f"{a}-{b}={a - b}"


def story(rng):
    name, animal, place = rng.choice(NAMES), rng.choice(ANIMALS), rng.choice(PLACES)
    thing, feeling = rng.choice(THINGS), rng.choice(FEELINGS)
    return (f"{name} took the {animal} to the {place}. "
            f"At the {place}, the {animal} found {thing}. "
            f"{name} was {feeling}, and they went home.")


def qa(rng):
    kind = rng.randint(0, 2)
    if kind == 0:
        country = rng.choice(list(CAPITALS))
        return f"Q: What is the capital of {country}?\nA: {CAPITALS[country]}"
    if kind == 1:
        thing = rng.choice(list(COLOURS))
        return f"Q: What colour is {thing}?\nA: {COLOURS[thing]}"
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    return f"Q: What is {a} plus {b}?\nA: {a + b}"


MAKERS = {"arithmetic": arithmetic, "stories": story, "qa": qa}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=[*MAKERS, "all"], default="all")
    p.add_argument("--size", type=int, default=20000, help="number of examples")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    rng = random.Random(args.seed)
    kinds = list(MAKERS) if args.kind == "all" else [args.kind]
    examples = [MAKERS[rng.choice(kinds)](rng) for _ in range(args.size)]

    os.makedirs("data/raw", exist_ok=True)
    path = f"data/raw/{args.kind}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(examples) + "\n\n")

    print(f"wrote {len(examples)} examples, {os.path.getsize(path):,} bytes to {path}")
    print("--- first three ---")
    print("\n\n".join(examples[:3]))


if __name__ == "__main__":
    main()

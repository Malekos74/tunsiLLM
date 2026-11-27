import json
from pathlib import Path

import pandas as pd

INPUT = Path("data/processed/dhiadev/train.csv")
OUTPUT = Path("data/processed/dhiadev/sft")

SYSTEM_PROMPT = """
You are a translator specializing in Tunisian Arabic.

Translate the user's English sentence into natural, conversational
Tunisian Arabic written in Latin characters (Tunisian Arabizi).

Rules:
- Use Tunisian dialect, not Modern Standard Arabic.
- Write in Arabizi using Latin characters and numbers such as 3, 5, 7, and 9.
- Prefer natural expressions used by Tunisian speakers.
- Do not use Arabic script.
- Preserve the original meaning and tone.
- Return only the translation.
""".strip()


def find_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    raise ValueError(f"Could not find any of these columns: {candidates}")


def main():
    df = pd.read_csv(INPUT)

    # If status is present, only use reviewed, accepted examples.
    if "status" in df.columns:
        df = df[df["status"].isin(["accepted", "corrected"])].copy()

    english_col = find_column(
        df, ["english", "english_corrected", "english_original"]
    )
    darija_col = find_column(
        df, ["darija", "darija_corrected", "darija_original"]
    )

    # Prefer corrected fields when available.
    if "english_corrected" in df.columns:
        df["source_english"] = df["english_corrected"].fillna(df[english_col])
    else:
        df["source_english"] = df[english_col]

    if "darija_corrected" in df.columns:
        df["target_darija"] = df["darija_corrected"].fillna(df[darija_col])
    else:
        df["target_darija"] = df[darija_col]

    df = df.dropna(subset=["source_english", "target_darija"])

    df["source_english"] = df["source_english"].astype(str).str.strip()
    df["target_darija"] = df["target_darija"].astype(str).str.strip()

    df = df[
        (df["source_english"] != "")
        & (df["target_darija"] != "")
    ]

    df = df.drop_duplicates(
        subset=["source_english", "target_darija"]
    ).reset_index(drop=True)

    examples = []

    for _, row in df.iterrows():
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["source_english"]},
                {"role": "assistant", "content": row["target_darija"]},
            ]
        })

    # Shuffle deterministically.
    import random
    random.seed(42)
    random.shuffle(examples)

    # Keep 10% of the training split for validation.
    validation_size = max(1, round(len(examples) * 0.10))

    validation = examples[:validation_size]
    training = examples[validation_size:]

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for filename, data in [
        ("train.jsonl", training),
        ("validation.jsonl", validation),
    ]:
        with open(OUTPUT / filename, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Total examples: {len(examples)}")
    print(f"Training:       {len(training)}")
    print(f"Validation:     {len(validation)}")
    print(f"Output:         {OUTPUT}")


if __name__ == "__main__":
    main()
  
# Prepares the validation and training set, creates jsonl files for SFT.
# uv run python -m src.finetuning.prepare_sft
import csv
import numpy as np

GLOVE_PATH = 'glove.6B.50d.txt'
INPUT_CSV  = 'attacks.csv'
OUTPUT_CSV = 'attacks_training_data.csv'

# --- Step 1: Load GloVe vocabulary (words only, no vectors needed yet) ---
print("Loading GloVe vocabulary...")
glove_vocab = set()
with open(GLOVE_PATH, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        word = line.split()[0]
        glove_vocab.add(word)
        if i % 100000 == 0 and i > 0:
            print(f"  {i} words loaded...")
print(f"Done. {len(glove_vocab)} words in GloVe vocabulary.\n")

# --- Step 2: Filter CSV ---
kept    = []
removed = []

with open(INPUT_CSV, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        words = row['attack_name'].lower().split()
        unknown = [w for w in words if w not in glove_vocab]
        if unknown:
            removed.append((row['attack_name'], unknown))
        else:
            kept.append(row)

# --- Step 3: Write filtered CSV ---
with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['attack_name', 'damage', 'energy'])
    writer.writeheader()
    writer.writerows(kept)

# --- Step 4: Report ---
print(f"Original examples:  {len(kept) + len(removed)}")
print(f"Kept:               {len(kept)}")
print(f"Removed:            {len(removed)}")
print(f"\nSaved to: {OUTPUT_CSV}")

if removed:
    print(f"\nRemoved examples (unknown words in brackets):")
    for name, unknown in removed:
        print(f"  '{name}'  ->  unknown: {unknown}")

from pathlib import Path
from PIL import Image
import csv

DATASET_DIR = Path("datasets/letters")
OUTPUT_CSV = "letters.csv"

letters = {chr(ord('a') + i): i for i in range(26)}

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)

    # Header
    header = ["label"] + [f"p{i}" for i in range(32 * 32)]
    writer.writerow(header)

    for letter, label in letters.items():
        folder = DATASET_DIR / letter

        if not folder.exists():
            print(f"folder: {letter} not found")
            continue

        for image_path in folder.glob("*"):
            img = Image.open(image_path).convert("L")

            if img.size != (32, 32):
                img = img.resize((32, 32))

            pixels = list(img.get_flattened_data())

            writer.writerow([label] + pixels)

print("Done!")
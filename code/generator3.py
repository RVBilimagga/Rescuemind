import os
import shutil
import random
import math

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "dataset"

paths = {
    "cyclone":    DATA_DIR/"train_set/Cyclone",
    "earthquake": DATA_DIR/"train_set/Earthquake",
    "flood":      DATA_DIR/"train_set/Flood",
    "normal":     DATA_DIR/"train_set/Normal",
    "wildfire":   DATA_DIR/"train_set/Wildfire",
}

# Image ranges inside each folder
ranges = {
    "cyclone":    (0,    233),
    "earthquake": (0,    1926),
    "flood":      (1927, 5989),
    "normal":     (5990, 9889),
    "wildfire":   (9890, 13398),
}

def get_filename(label, n):
    if label == "cyclone":
        return f"{n}.jpg"
    else:
        return f"image_{n}.png"

def get_random_img(label):
    lo, hi = ranges[label]
    n = random.randint(lo, hi)
    return os.path.join(paths[label], get_filename(label, n))

GRID = 30
out =  BASE_DIR/"data/matrix/grid5"
os.makedirs(out, exist_ok=True)

grid = [["normal"] * GRID for _ in range(GRID)]

def create_disaster(label, radius):
    cx = random.randint(0, GRID - 1)
    cy = random.randint(0, GRID - 1)
    for r in range(GRID):
        for c in range(GRID):
            d = math.sqrt((r - cx) ** 2 + (c - cy) ** 2)
            if d < radius:
                prob = 1 - (d / radius)
                if random.random() < prob:
                    grid[r][c] = label

create_disaster("wildfire",   0)
create_disaster("earthquake",  0)
create_disaster("cyclone",     20)
create_disaster("flood",       0)

print("Grid layout:\n")
for row in grid:
    print(row)

index = 0
for r in range(GRID):
    for c in range(GRID):
        label = grid[r][c]
        src = get_random_img(label)

        # retry if file doesn't exist
        attempts = 0
        while not os.path.exists(src) and attempts < 10:
            src = get_random_img(label)
            attempts += 1

        if not os.path.exists(src):
            print(f"Warning: could not find image for {label}, skipping ({r},{c})")
            continue

        ext = os.path.splitext(src)[1]
        dst = os.path.join(out, f"{index:03d}{ext}")
        shutil.copy(src, dst)
        index += 1

print(f"Done. {index} images saved in '{out}'")
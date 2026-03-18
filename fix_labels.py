"""
fix_labels.py

Your label files have all polygon data on ONE line like:
  6 0.513 1 0.604 0.995 0.752 ...

But YOLO expects ONE object per line:
  6 x1 y1 x2 y2 x3 y3 ...

This script scans all .txt files in your label folders and rewrites
any single-line files into the correct per-object-per-line format.

Run this ONCE before training. It creates backups of original files.
"""

import os
import shutil

LABEL_DIRS = [
    "Fruit Quality Classification/train/labels",
    "Fruit Quality Classification/valid/labels",
]

def fix_label_file(filepath):
    with open(filepath, "r") as f:
        content = f.read().strip()

    lines = [l.strip() for l in content.splitlines() if l.strip()]

    # check if already multi-line and each line starts with a valid class int
    already_correct = all(
        len(l.split()) > 1 and l.split()[0].isdigit()
        for l in lines
    )
    if already_correct and len(lines) > 1:
        return False  # nothing to fix

    # single line case: tokens are interleaved class_id + polygon coords
    # format: class_id x1 y1 x2 y2 ... class_id x1 y1 ...
    # but since each object's polygon length varies, we detect class IDs
    # by finding tokens that are integers (class IDs are always whole numbers,
    # coordinates are always floats with decimal points)
    tokens = content.split()

    objects = []
    current = []

    for token in tokens:
        if '.' not in token and token.lstrip('-').isdigit():
            # this is a class ID — start a new object
            if current:
                objects.append(current)
            current = [token]
        else:
            current.append(token)

    if current:
        objects.append(current)

    if not objects:
        return False

    # backup original
    shutil.copy(filepath, filepath + ".bak")

    # write fixed file
    with open(filepath, "w") as f:
        for obj in objects:
            f.write(" ".join(obj) + "\n")

    return True


total_fixed = 0

for label_dir in LABEL_DIRS:
    if not os.path.exists(label_dir):
        print(f"[SKIP] Directory not found: {label_dir}")
        continue

    files = [f for f in os.listdir(label_dir) if f.endswith(".txt")]
    fixed = 0

    for fname in files:
        fpath = os.path.join(label_dir, fname)
        if fix_label_file(fpath):
            fixed += 1

    print(f"{label_dir}: fixed {fixed}/{len(files)} files")
    total_fixed += fixed

print(f"\nDone. Total files fixed: {total_fixed}")
print("Originals backed up as .txt.bak — delete them once training works correctly.")
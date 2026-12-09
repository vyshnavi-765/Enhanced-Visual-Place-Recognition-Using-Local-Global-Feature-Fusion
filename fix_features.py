import numpy as np
import subprocess
import shutil
from pathlib import Path

# Load original image order from Git
original = subprocess.check_output(
    ["git", "show", "3925a08:features/database_images.txt"],
    text=True
).splitlines()

# Load current image list
current = Path("features/database_images.txt").read_text().splitlines()

# Load saved features
path = Path("features/database_features.npy")
features = np.load(path)

# Validate original mapping
assert len(original) == len(features), "Original count mismatch"
assert len(set(original)) == len(original), "Duplicate paths"
assert all(p in original for p in current), "Unknown image paths"

# Identify corresponding feature indices
indices = [original.index(p) for p in current]

# Preserve original features outside the repository
backup = Path.home() / "database_features_backup.npy"

if not backup.exists():
    shutil.copy2(path, backup)

# Align features with available images
updated_features = features[indices]
np.save(path, updated_features)

print("Database images:", len(current))
print("Database features:", updated_features.shape)
print("Feature mismatch fixed successfully!")
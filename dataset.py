
# Module 1: Dataset Preparation
# Project: Enhanced Visual Place Recognition
# Using Local-Global Feature Fusion

import os
from PIL import Image

# Dataset root directory (can be configured using an environment variable)
ROOT = os.environ.get(
    "VPR_DATASET_ROOT",
    r"C:\Users\ganga\Downloads\GardensPointWalking"
)

# Daytime images are used as reference/database images.
# Nighttime images are used as query images.
DATABASE_FOLDER = os.path.join(ROOT, "day_left")
QUERY_FOLDER = os.path.join(ROOT, "night_right")

# Supported image formats
SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png")


def get_images(folder):
    """Collect valid image paths in sorted order."""

    # Validate the dataset directory
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    images = []

    for file in sorted(os.listdir(folder)):
        path = os.path.join(folder, file)

        if os.path.isfile(path) and file.lower().endswith(SUPPORTED_FORMATS):
            images.append(path)

    # Ensure the dataset is not empty
    if not images:
        raise ValueError(f"No valid images found in: {folder}")

    return images


# Prepare database and query image lists
database_images = get_images(DATABASE_FOLDER)
query_images = get_images(QUERY_FOLDER)

print("Database images:", len(database_images))
print("Query images:", len(query_images))

# Display sample database image paths
print("\nDatabase samples:")
for path in database_images[:5]:
    print(path)

# Display sample query image paths
print("\nQuery samples:")
for path in query_images[:5]:
    print(path)


def load_image(path):
    """Load an image, convert it to RGB and resize to 224 x 224."""

    with Image.open(path) as source:
        image = source.convert("RGB")
        image = image.resize((224, 224))

    return image


# Validate sample images from both dataset categories
for name, path in [
    ("Database", database_images[0]),
    ("Query", query_images[0])
]:
    image = load_image(path)

    if image.size != (224, 224) or image.mode != "RGB":
        raise ValueError(f"Invalid preprocessed image: {path}")

    print(f"\n{name} image loading successful!")
    print("Image size:", image.size)
    print("Image mode:", image.mode)


# Create the output directory for image lists
FEATURE_FOLDER = "features"
os.makedirs(FEATURE_FOLDER, exist_ok=True)

# Save database image paths for feature extraction
with open(os.path.join(FEATURE_FOLDER, "database_images.txt"),
          "w", encoding="utf-8") as f:
    for path in database_images:
        f.write(path + "\n")

# Save query image paths for feature extraction
with open(os.path.join(FEATURE_FOLDER, "query_images.txt"),
          "w", encoding="utf-8") as f:
    for path in query_images:
        f.write(path + "\n")

print("\nImage lists saved successfully!")
print("Module 1 sample validation completed successfully!")

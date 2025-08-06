from bing_image_downloader import downloader
import os
import shutil
import random

# --- Configuration ---
PARENT_DIR = "data_real"
CLASSES_TO_DOWNLOAD = [
    "apartment building exterior",
    "suburban house exterior",
    "modern office building"
]
NUM_IMAGES_PER_CLASS = 60  # Requesting 60, might get slightly fewer

# --- New Configuration for Splitting ---
TRAIN_SPLIT_RATIO = 0.8  # 80% for training, 20% for testing
TEST_DIR = "data_test"
TRAIN_DIR = "data_train"

# --- Main script ---
print("Downloading real image dataset...")

# 1. Download images (your existing code)
for query in CLASSES_TO_DOWNLOAD:
    print(f"\nDownloading images for query: '{query}'...")
    downloader.download(
        query,
        limit=NUM_IMAGES_PER_CLASS,
        output_dir=PARENT_DIR,
        adult_filter_off=True,
        force_replace=False,
        timeout=60,
        verbose=True
    )

print("\nImage download process complete!")
print(f"Dataset downloaded to: '{PARENT_DIR}'")
print("\nIMPORTANT: Please manually review the downloaded images.")
print("Some images may be irrelevant, low-quality, or corrupted. It's good practice to clean the dataset before splitting.")

# 2. Create train and test directories
print("\nCreating train and test directories...")

# Clean up previous train/test splits if they exist
if os.path.exists(TRAIN_DIR):
    shutil.rmtree(TRAIN_DIR)
if os.path.exists(TEST_DIR):
    shutil.rmtree(TEST_DIR)

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

for class_name in CLASSES_TO_DOWNLOAD:
    source_dir = os.path.join(PARENT_DIR, class_name)

    # Create class-specific directories in train and test
    train_class_dir = os.path.join(TRAIN_DIR, class_name)
    test_class_dir = os.path.join(TEST_DIR, class_name)
    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(test_class_dir, exist_ok=True)

    if not os.path.exists(source_dir):
        print(f"Warning: Source directory '{source_dir}' not found. Skipping class '{class_name}'.")
        continue

    # Get all image files in the source directory
    image_files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    random.shuffle(image_files) # Shuffle for random splitting

    # Calculate the number of images for the test set
    num_test_images = int(len(image_files) * (1 - TRAIN_SPLIT_RATIO))
    num_train_images = len(image_files) - num_test_images

    # Split the files
    test_files = image_files[:num_test_images]
    train_files = image_files[num_test_images:]

    print(f"\nClass: '{class_name}'")
    print(f"  Total images: {len(image_files)}")
    print(f"  Moving {len(train_files)} to '{TRAIN_DIR}/{class_name}'")
    print(f"  Moving {len(test_files)} to '{TEST_DIR}/{class_name}'")

    # Move images to their respective directories
    for img_file in train_files:
        shutil.move(os.path.join(source_dir, img_file), os.path.join(train_class_dir, img_file))

    for img_file in test_files:
        shutil.move(os.path.join(source_dir, img_file), os.path.join(test_class_dir, img_file))

print("\nTrain/Test split complete!")
print(f"Training data saved to: '{TRAIN_DIR}'")
print(f"Testing data saved to: '{TEST_DIR}'")

# Optional: You can now remove the original PARENT_DIR if you want to clean up
print(f"\nRemoving original downloaded directory: '{PARENT_DIR}'")
shutil.rmtree(PARENT_DIR)
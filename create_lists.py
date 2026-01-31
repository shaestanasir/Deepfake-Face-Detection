# I created this script to balance train and val lists for my project

import random
from pathlib import Path

# Finds all the face images for real and fake
print("finding all the face images...")

real_path = Path("FF++/extracted_real")
fake_path = Path("FF++/extracted_fake")

# Gets all the images (PNG & JPG) from the extracted_real and extracted_fake folder
real_images = [p for p in real_path.rglob("*.png")] + [p for p in real_path.rglob("*.jpg")]
fake_images = [p for p in fake_path.rglob("*.png")] + [p for p in fake_path.rglob("*.jpg")]

print(f"found {len(real_images)} real and {len(fake_images)} fake")

# makes both classes same size/balanced - Because unbalanced datasets were dropping accuracy
num = min(len(real_images), len(fake_images))
real_images = random.sample(real_images, num)
fake_images = random.sample(fake_images, num)

# makes list of (path, label) format - Real is 0, fake is 1
all_data = []
for p in real_images:
    all_data.append((str(p.relative_to("FF++")), 0))
for p in fake_images:
    all_data.append((str(p.relative_to("FF++")), 1))

# Shuffling the list
random.seed(42)
random.shuffle(all_data)

# Splitting data into 85% train, 15% val
split = int(0.85 * len(all_data))
train = all_data[:split]
val = all_data[split:]

# Writing the train data to train.txt
with open("train.txt", "w") as f:
    for path, label in train:
        f.write(f"{path} {label}\n")

# validation data to val.txt
with open("val.txt", "w") as f:
    for path, label in val:
        f.write(f"{path} {label}\n")

print(f"Done! train: {len(train)} images, val: {len(val)} images")
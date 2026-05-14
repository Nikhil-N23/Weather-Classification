import os
import shutil
import random

source_base = "Multi-class Weather Dataset"
target_base = "dataset"

classes = ['Cloudy', 'Rain', 'Shine', 'Sunrise']
target_classes = ['cloudy', 'rain', 'shine', 'sunrise']

train_dir = os.path.join(target_base, "train")
test_dir = os.path.join(target_base, "test")

# Re-create empty target dirs
if os.path.exists(target_base):
    shutil.rmtree(target_base)
    
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

for src_cls, tgt_cls in zip(classes, target_classes):
    os.makedirs(os.path.join(train_dir, tgt_cls), exist_ok=True)
    os.makedirs(os.path.join(test_dir, tgt_cls), exist_ok=True)
    
    src_folder = os.path.join(source_base, src_cls)
    if not os.path.exists(src_folder):
        print(f"Skipping {src_folder}, not found.")
        continue
        
    files = [f for f in os.listdir(src_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(files)
    
    split_idx = int(len(files) * 0.8)
    train_files = files[:split_idx]
    test_files = files[split_idx:]
    
    for f in train_files:
        shutil.copy(os.path.join(src_folder, f), os.path.join(train_dir, tgt_cls, f))
    for f in test_files:
        shutil.copy(os.path.join(src_folder, f), os.path.join(test_dir, tgt_cls, f))
        
    print(f"Processed {tgt_cls}: {len(train_files)} train, {len(test_files)} test")

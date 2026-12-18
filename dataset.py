import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

# Global variable accessible by train.py and gui.py
CLASSES = ['Bike', 'BUS', 'CNG', 'Easy-Bike', 'Hatchback', 'MPV', 'Pickup', 'Sedan', 'SUV', 'Truck']

# 1. PATHS 
TRAIN_IMG_DIR = r"D:\2026 spring sem\Computer vision\Final Vehicle task\archive\Car-Classification-Data-with-Labels-iHasib\Train"
CSV_LABEL_PATH = r"D:\2026 spring sem\Computer vision\Final Vehicle task\archive\Car-Classification-Data-with-Labels-iHasib\type-labels.csv"
TEST_DIR = r"D:\2026 spring sem\Computer vision\Final Vehicle task\archive\Vehicle Test Data"

class KaggleVehicleDataset(Dataset):
    def __init__(self, data_dir, csv_file=None, is_test=False, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.is_test = is_test
        
        # Reference global CLASSES variable
        self.classes = CLASSES
        self.class_to_idx = {cls_name.lower(): i for i, cls_name in enumerate(self.classes)}
        
        self.image_paths = []
        self.labels = []
        
        if not self.is_test:
            print(f"Loading Train Metadata from: {csv_file}")
            df = pd.read_csv(csv_file)
            
            for _, row in df.iterrows():
                raw_id = str(row.iloc[0]).strip()
                img_name = f"{raw_id}.jpg"
                
                label_str = str(row.iloc[1]).strip().lower()
                
                img_path = os.path.join(self.data_dir, img_name)
                if os.path.exists(img_path) and label_str in self.class_to_idx:
                    self.image_paths.append(img_path)
                    self.labels.append(self.class_to_idx[label_str])
        else:
            print(f"Loading Test Folders from: {data_dir}")
            for cls_name in self.classes:
                cls_dir = os.path.join(self.data_dir, cls_name)
                if os.path.isdir(cls_dir):
                    for img_name in os.listdir(cls_dir):
                        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                            self.image_paths.append(os.path.join(cls_dir, img_name))
                            self.labels.append(self.class_to_idx[cls_name.lower()])

        print(f"--> Found {len(self.image_paths)} matching images for {'Test' if self.is_test else 'Train'}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# 2. TRANSFORM PIPELINES (224x224 Resizing)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_data_loaders(batch_size=32):
    full_train_dataset = KaggleVehicleDataset(TRAIN_IMG_DIR, csv_file=CSV_LABEL_PATH, is_test=False, transform=train_transform)
    
    # Required Train/Validation split (80/20)
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
    val_dataset.dataset.transform = test_transform

    test_dataset = KaggleVehicleDataset(TEST_DIR, is_test=True, transform=test_transform)

    # ACCELERATED DATA LOADERS (4 workers + pinned memory)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    t_loader, v_loader, test_loader = get_data_loaders()
import sys
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Exact class mappings from the project architecture
CLASSES = ['Bike', 'BUS', 'CNG', 'Easy-Bike', 'Hatchback', 'MPV', 'Pickup', 'Sedan', 'SUV', 'Truck']
MODEL_PATH = "best_vehicle_model.pth"

def main():
    if len(sys.argv) < 2:
        print("\n[ERROR] Missing target image path.")
        print("Usage: python predict.py <path_to_vehicle_image.jpg>")
        sys.exit(1)
        
    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"\n[ERROR] Target file path not found: '{image_path}'")
        sys.exit(1)

    # 1. Initialize Device Environment
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Reconstruct Mandatory Image Transform Pipeline
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Load Target Asset
    try:
        img = Image.open(image_path).convert('RGB')
        tensor_img = preprocess(img).unsqueeze(0).to(device)
    except Exception as e:
        print(f"[ERROR] Asset pipeline failure: {e}")
        sys.exit(1)

    # 4. Instantiate Baseline Architecture & Remap Classification Head
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

    # 5. Load State Dictionary Checked Weights
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Weight model mapping file missing: '{MODEL_PATH}'")
        sys.exit(1)
        
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    # 6. Execute Strictly Non-Mutating Forward Pass
    with torch.no_grad():
        logits = model(tensor_img)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, predicted_idx = torch.max(probabilities, 0)

    # 7. Deliver Clean Standard Console Output Mapping
    print("\n" + "="*50)
    print("      YUNNAN UNIVERSITY - CV INFERENCE ENGINE")
    print("="*50)
    print(f"Target Image Asset:  {os.path.basename(image_path)}")
    print(f"Predicted Class:     {CLASSES[predicted_idx.item()]}")
    print(f"Confidence Level:    {confidence.item() * 100:.2f}%")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
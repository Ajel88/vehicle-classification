import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import matplotlib.pyplot as plt
from tqdm import tqdm

# Load custom dataset pipeline
from dataset import get_data_loaders, CLASSES

def train_model():
    # Set hardware (Use NVIDIA GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # OPTIMIZATION: Tunes internal CUDA kernel algorithms for RTX 4060 hardware profile
    torch.backends.cudnn.benchmark = True

    # Load the train, validation, and test images (Batch size 32)
    train_loader, val_loader, test_loader = get_data_loaders(batch_size=32)

    # Load blank ResNet50 architecture (25M parameters)
    import torchvision.models as models
    model = models.resnet50(weights=None)
    
    # Change final layer output to match your 10 vehicle classes
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASSES))
    model = model.to(device)

    # Set loss function and optimization settings
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-2)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    # Set training length and prepare metric trackers
    num_epochs = 12
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    # Start the overall training timer
    total_start_time = time.time()

    # Loop through each epoch 
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
        epoch_start_time = time.time()

        # Run training phase first, then validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Allow model to update weights
                loader = train_loader
            else:
                model.eval()   # Freeze weights for testing
                loader = val_loader

            running_loss = 0.0
            running_corrects = 0

            # Start live terminal loop 
            pbar = tqdm(
                loader, 
                desc=f"[{phase.upper()}]", 
                unit="batch", 
                leave=True,
                bar_format="{desc} Progress: {percentage:3.0f}% | Batch: {n_fmt}/{total_fmt} | Time Elapsed: {elapsed} | Time Left: {remaining} | Speed: {rate_noinv_fmt}es/sec{postfix}"
            )
            for inputs, labels in pbar:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                
                # Forward pass: pass images through model and calculate loss
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward pass: optimize weights (only during training)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Accumulate batch metrics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            # Decay learning rate every 3 epochs
            if phase == 'train':
                scheduler.step()

            # Calculate overall loss and accuracy averages for this epoch
            epoch_loss = running_loss / len(loader.dataset)
            epoch_acc = running_corrects.double() / len(loader.dataset)
            
            # Store metrics for the final graph
            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())

            print(f"{phase.upper()} Summary -> Final Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc*100:.2f}%")

            # Save the model if it scores a new highest validation accuracy
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), "best_vehicle_model.pth")

        # Calculate and print current epoch duration
        epoch_elapsed = time.time() - epoch_start_time
        print(f"Epoch Duration: {int(epoch_elapsed // 60)}m {int(epoch_elapsed % 60)}s")

    # Print total completion time metrics
    total_elapsed = time.time() - total_start_time
    print(f"\n==========================================")
    print(f"Total Training Time: {int(total_elapsed // 60)}m {int(total_elapsed % 60)}s")
    print(f"Best Validation Accuracy: {best_acc*100:.2f}%")
    print(f"==========================================")

    # Generate and save performance curves graph (training_metrics.png)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs + 1), history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(range(1, num_epochs + 1), history['val_loss'], label='Val Loss', linestyle='--', linewidth=2)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs + 1), [a * 100 for a in history['train_acc']], label='Train Acc', linewidth=2)
    plt.plot(range(1, num_epochs + 1), [a * 100 for a in history['val_acc']], label='Val Acc', linestyle='--', linewidth=2)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("training_metrics.png", dpi=300)

if __name__ == "__main__":
    train_model()
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

def fine_tune_model(data_dir, num_epochs=10, batch_size=16, lr=0.001):
    print(f"--- Starting Fine-Tuning on {data_dir} ---")
    
    # 1. Data Augmentation and Normalization
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 2. Load Datasets (Assuming child folders are classes)
    # Using a simple split for demonstration; in prod use 70/15/15
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                      for x in ['train', 'val']}
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True)
                   for x in ['train', 'val']}
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    print(f"Classes: {class_names}")

    # 3. Load Pre-trained EfficientNet-B0
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    
    # Freeze early layers
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace classification head
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 4. Loss and Optimizer
    criterion = nn.CrossEntropyLoss() # Use Weighting if imbalanced
    optimizer = optim.Adam(model.classifier[1].parameters(), lr=lr)

    # 5. Training Loop (Condensed)
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

    # 6. Save Model
    os.makedirs('models/finetuned', exist_ok=True)
    torch.save(model.state_dict(), 'models/finetuned/oral_disease_b0.pth')
    print("Fine-tuning complete. Model saved.")

if __name__ == "__main__":
    DATA_PATH = "datasets/oral_diseases" # Needs 'train' and 'val' subdirs
    # For demo, the path exists but lacks splits
    # fine_tune_model(DATA_PATH)
    print("Fine-tuning script ready. Proceed after dataset splitting.")

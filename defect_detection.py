import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Minimal Preprocessing Pipeline
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Custom Lightweight Dataset
class DefectDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        # Dynamically detect classes from folder names
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        
        for label in self.classes:
            class_path = self.root_dir / label
            for img_path in class_path.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.samples.append((img_path, self.class_to_idx[label]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        # Read with OpenCV
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Resize only to fit the lightweight CNN
        image = cv2.resize(image, (64, 64)) 
        
        if self.transform:
            image = self.transform(image)
        return image, label

# 3. Lightweight CNN Model
class LightweightDefectNet(nn.Module):
    def __init__(self, num_classes):
        super(LightweightDefectNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 4. Training Loop
def train_model(train_dir, epochs=15, batch_size=32):
    device = torch.device("cpu")
    train_dataset = DefectDataset(train_dir, transform=transform)
   
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0) 
    num_classes = len(train_dataset.classes)
    
    model = LightweightDefectNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f" Training on {len(train_dataset)} images across {num_classes} classes: {train_dataset.classes}")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        acc = 100. * correct / total
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f} - Acc: {acc:.2f}%")
        
    model_path = "lightweight_defect_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}!")
    return model, train_dataset.classes

# 5. Inference and OpenCV Visualization
def predict_and_visualize(model_path, classes, image_path):
    device = torch.device("cpu")
    num_classes = len(classes)
    
    model = LightweightDefectNet(num_classes=num_classes)

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        print(f"Error: Could not load image at {image_path}. Check the path.")
        return
        
    rgb_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(rgb_img, (64, 64))
    img_tensor = transform(img_resized).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        confidence, predicted = probs.max(0)
        
    pred_class = classes[predicted.item()]
    conf_pct = confidence.item() * 100
    
    text = f"Defect: {pred_class} ({conf_pct:.1f}%)"

    color = (0, 255, 0) if conf_pct > 80.0 else (0, 165, 255) 
    
    cv2.putText(orig_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.rectangle(orig_img, (5, 5), (orig_img.shape[1]-5, orig_img.shape[0]-5), color, 3)
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
    plt.title("Manufacturing Defect Detection (CPU Inference)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    
    print(f"Prediction: {pred_class} with {conf_pct:.2f}% confidence")

# MAIN EXECUTION BLOCK
if __name__ == "__main__":
    TRAIN_DIR = "defect_data/train"
    MODEL_PATH = "lightweight_defect_model.pth"
    

    TEST_IMAGE_PATH = "defect_data/test/testing12.jpg" 
    
    if not os.path.exists(TRAIN_DIR):
        print("Error: 'defect_data/train' folder not found. Run organize_data.py first.")
    else:
        temp_dataset = DefectDataset(TRAIN_DIR)
        classes = temp_dataset.classes
        
        # STEP A: TRAIN THE MODEL
        # Uncomment the line below to train the model. Comment it out once trained.
        #model, classes = train_model(TRAIN_DIR, epochs=15)
        
        # STEP B: TEST INFERENCE
        if os.path.exists(MODEL_PATH):
            if "your_image_name.jpg" in TEST_IMAGE_PATH:
                print("Please update TEST_IMAGE_PATH in the code to an actual image in your test folder.")
            else:
                predict_and_visualize(MODEL_PATH, classes, TEST_IMAGE_PATH)
        else:
            print(f"Model not found at {MODEL_PATH}. Please train the model first by uncommenting the train_model line.")
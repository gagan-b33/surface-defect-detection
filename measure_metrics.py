import time
import torch
from torch.utils.data import DataLoader
from defect_detection import LightweightDefectNet, DefectDataset, transform

def measure_performance():
    device = torch.device("cpu")
    
    # 1. Load the trained model
    model = LightweightDefectNet(num_classes=6)
    model.load_state_dict(torch.load("lightweight_defect_model.pth", weights_only=True))
    model.eval()
    
    
    # 2. Measure CPU Inference Speed
    dummy_input = torch.randn(1, 3, 64, 64)
    times = []
    with torch.no_grad():
        # Warm up
        for _ in range(10):
            _ = model(dummy_input)
        # Benchmark
        for _ in range(100):
            start = time.time()
            _ = model(dummy_input)
            end = time.time()
            times.append(end - start)
            
    avg_time_ms = (sum(times) / len(times)) * 1000
    print(f"Average CPU Inference Time: {avg_time_ms:.2f} ms per image")
    
    # 3. Measure Test Accuracy
    test_dataset = DefectDataset("defect_data/test", transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    accuracy = 100. * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    measure_performance()
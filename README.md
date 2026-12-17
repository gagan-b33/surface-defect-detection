# Lightweight Manufacturing Defect Detection System

An end-to-end computer vision pipeline designed to classify surface anomalies in manufacturing. The system is optimized for CPU-based inference making it highly suitable for edge-deployment in industrial environments.

## Key Features
- **Lightweight Custom CNN:** Designed a compact neural network architecture that achieves high classification accuracy without heavy GPU dependencies.
- **Minimal Preprocessing:** Utilizes OpenCV for efficient image handling and resizing while preserving critical defect features.
- **Automated Data Pipeline:** Includes a script to automatically parse XML annotations, extract class labels and split data into training and testing sets.
- **Real-time Visualization:** Draws bounding boxes and confidence scores directly onto images using OpenCV for easy visual inspection.

## Tech Stack
Python, PyTorch, OpenCV, Matplotlib

## Folder Structure
- `defect_detection.py`: Contains the dataset loader, lightweight CNN model, training loop and OpenCV inference logic.
- `organize_data.py`: Automates the parsing of XML annotations and sorts images into class-specific folders.
- `defect_data/`: Contains the organized training and testing images (excluded from git due to size).
- `NEU-DET/`: The raw downloaded dataset from Kaggle (excluded from git due to size).

## How to Run
1. Download the NEU Surface Defect Database from Kaggle and place it in the `NEU-DET` folder.
2. Run `python organize_data.py` to structure the data.
3. Open `defect_detection.py`, uncomment the training block and run `python defect_detection.py`.
4. Once trained, uncomment the inference block in `defect_detection.py` to visualize predictions.

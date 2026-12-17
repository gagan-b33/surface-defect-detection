import os
import shutil
import xml.etree.ElementTree as ET
import random

# 1. Define Paths (Updated to match your actual folder name)
base_dir = '.'
neu_data_dir = os.path.join(base_dir, 'NEU-DET')  # Changed from 'NEU-DATA'
images_dir = os.path.join(neu_data_dir, 'images')
annotations_dir = os.path.join(neu_data_dir, 'annotations')
output_dir = os.path.join(base_dir, 'defect_data')

# 2. Define the 6 NEU Defect Classes
classes = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

# 3. Create the target folder structure
print("Creating folder structure...")
for split in ['train', 'test']:
    for cls in classes:
        os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

# 4. Gather all XML annotation files
xml_files = [f for f in os.listdir(annotations_dir) if f.endswith('.xml')]

# 5. Shuffle and split into 80% Train and 20% Test
random.seed(42)
random.shuffle(xml_files)
split_idx = int(len(xml_files) * 0.8)
train_files = xml_files[:split_idx]
test_files = xml_files[split_idx:]

# 6. Function to parse XML and copy images
def process_files(file_list, split_name):
    for xml_file in file_list:
        xml_path = os.path.join(annotations_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Extract the defect class from the XML
        class_name = None
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            break
            
        if class_name and class_name in classes:
            # Match XML to Image
            base_name = os.path.splitext(xml_file)[0]
            img_path = None
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                potential_path = os.path.join(images_dir, base_name + ext)
                if os.path.exists(potential_path):
                    img_path = potential_path
                    break
            
            # Copy image to the correct class folder
            if img_path:
                dest_dir = os.path.join(output_dir, split_name, class_name)
                shutil.copy(img_path, os.path.join(dest_dir, os.path.basename(img_path)))

# 7. Execute the process
print(f"Processing {len(train_files)} images for training...")
process_files(train_files, 'train')

print(f"Processing {len(test_files)} images for testing...")
process_files(test_files, 'test')

print("\nData organization complete! Check the 'defect_data' folder.")
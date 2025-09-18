# convert_dataset.py
import os
import json
from tqdm import tqdm
import shutil
from pathlib import Path

IDD_ROOT = "IDD_Segmentation"
YOLO_DATASET_DIR = "master_yolo_dataset"

# Master class list derived from your target CSV file
CLASS_MAPPING = {
    'animal': 0, 'autorickshaw': 1, 'bicycle': 2, 'bridge': 3, 'building': 4,
    'bus': 5, 'car': 6, 'caravan': 7, 'fence': 8, 'motorcycle': 9,
    'parking': 10, 'person': 11, 'pole': 12, 'rider': 13, 'road': 14,
    'sidewalk': 15, 'sky': 16, 'traffic light': 17, 'traffic sign': 18,
    'train': 19, 'trailer': 20, 'truck': 21, 'vehicle fallback': 22, 'vegetation': 23
}
CLASS_NAMES = [name for name, _ in sorted(CLASS_MAPPING.items(), key=lambda item: item[1])]


def create_yolo_structure():
    for split in ['train', 'val']:
        Path(YOLO_DATASET_DIR, 'images', split).mkdir(parents=True, exist_ok=True)
        Path(YOLO_DATASET_DIR, 'labels', split).mkdir(parents=True, exist_ok=True)
    print("YOLO dataset directory structure created.")

def convert_idd_json_to_yolo(split):
    print(f"\nProcessing '{split}' split...")
    json_dir = Path(IDD_ROOT, 'gtFine', split)
    image_dir = Path(IDD_ROOT, 'leftImg8bit', split)
    cities = [d for d in json_dir.iterdir() if d.is_dir()]

    for city in tqdm(cities, desc=f"Cities in {split}"):
        for json_path in city.glob('*_gtFine_polygons.json'):
            base_name = json_path.name.replace('_gtFine_polygons.json', '')
            image_filename = base_name + '_leftImg8bit.png'
            image_path = city.parent.parent.parent / 'leftImg8bit' / split / city.name / image_filename

            shutil.copy(image_path, Path(YOLO_DATASET_DIR, 'images', split, image_filename))

            label_path = Path(YOLO_DATASET_DIR, 'labels', split, image_filename).with_suffix('.txt')
            with open(json_path, 'r') as f_json, open(label_path, 'w') as f_label:
                data = json.load(f_json)
                img_h, img_w = data['imgHeight'], data['imgWidth']

                for obj in data['objects']:
                    label = obj['label']
                    if label in CLASS_MAPPING:
                        class_id = CLASS_MAPPING[label]
                        polygon = obj['polygon']
                        norm_points = [f"{coord / (img_w if i % 2 == 0 else img_h):.6f}" for i, coord in enumerate(sum(polygon, []))]
                        points_str = " ".join(norm_points)
                        f_label.write(f"{class_id} {points_str}\n")

if __name__ == "__main__":
    create_yolo_structure()
    convert_idd_json_to_yolo('train')
    convert_idd_json_to_yolo('val')

    yaml_path = Path(YOLO_DATASET_DIR, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(f"path: {Path(YOLO_DATASET_DIR).resolve()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n\n")
        f.write(f"nc: {len(CLASS_NAMES)}\n")
        f.write(f"names: {CLASS_NAMES}\n")

    print(f"\nConversion complete! YAML created at '{yaml_path}'")
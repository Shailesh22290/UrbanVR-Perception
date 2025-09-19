
# UrbanVR-Perception

This project provides a complete end-to-end pipeline for training a custom YOLOv8 model for VR safety perception and using it to extract rich features from video frames. The pipeline addresses the limitations of pre-trained models by fine-tuning on the **India Driving Dataset (IDD)** to accurately segment environmental elements like roads, buildings, and vegetation, which are crucial for immersive VR experiences.

The trained model is then used to perform detailed inference, extracting features like object detection, tracking, depth estimation, and speed calculation.

```text
[ IDD Dataset ] -> [ convert_dataset.py ] -> [ master_yolo_dataset ] -> [ train.py ] -> [ best.pt model ] -> [ features_gen.py ] -> [ CSV Features & Visuals ]
````

# Key Features

  * **Data Preparation**: Converts the IDD segmentation dataset from its native JSON format to the YOLOv8-segmentation format.
  * **Custom Model Training**: Fine-tunes a `YOLOv8x-seg` model on the custom dataset, optimized for identifying objects and terrain relevant to driving and VR safety (residential, coastal, highway).
  * **Rich Feature Extraction**:
      * **Object Detection & Tracking**: Identifies and tracks objects like cars, people, and traffic signs with unique IDs.
      * **Depth Estimation**: Uses the Depth-Anything-V2 model to calculate the proximity of each detected object.
      * **Speed Calculation**: Estimates the speed of moving objects in pixels/frame, m/s, and km/h.
      * **Semantic Segmentation**: Calculates the percentage of the frame covered by different classes (e.g., road, sky, vegetation).
  * **Optimized Performance**: The feature extraction pipeline is heavily optimized with batch processing, memory pooling, and vectorized operations for high throughput.

# Project Workflow

The pipeline is divided into three main stages:

### Stage 1: Data Conversion (convert\_dataset.py)

  * **Input**: The raw IDD Segmentation dataset (`IDD_Segmentation` directory).
  * **Process**: Reads JSON polygon annotations and corresponding images from the IDD dataset, converting polygons into the normalized format required by YOLO for segmentation tasks.
  * **Output**: A `master_yolo_dataset` directory containing training and validation images, labels, and a `data.yaml` file.

### Stage 2: Model Training (train.py)

  * **Input**: The `master_yolo_dataset` generated in the previous stage.
  * **Process**: Uses the Ultralytics library to train a YOLOv8 segmentation model (`yolov8x-seg.pt` by default) with VR-specific optimizations for GPU usage and data augmentation.
  * **Output**: A trained model, with the best weights saved as `best.pt` inside a `runs/segment/<run_name>/` directory.

### Stage 3: Feature Extraction (features\_gen.py)

  * **Input**: The trained `best.pt` model weights and a directory of video frames to be analyzed (`Frames_Dataset`).
  * **Process**: Runs the custom model on each frame to detect, segment, and track objects, followed by depth estimation and speed calculations.
  * **Output**: Two detailed CSV files (`frame_summary.csv` and `object_details.csv`) and optional visual overlays of the processed frames.

# Setup and Installation

### Prerequisites

  * Python 3.8 or higher
  * Git
  * NVIDIA GPU with CUDA support (recommended for training and inference)

### 1\. Project Structure

Clone this repository and organize your project directory as follows to ensure the scripts run correctly:

```
UrbanVR-Perception/
├── IDD_Segmentation/        # Place the raw IDD dataset here
│   ├── gtFine/
│   └── leftImg8bit/
├── Frames/          # Place your video frames for inference here
│   ├── frame_001.png
│   ├── frame_002.png
│   └── ...
├── convert_dataset.py
├── train.py
├── features_gen.py
├── distance.py
└── requirements.txt
```

### 2\. Dependencies

It is highly recommended to use a virtual environment to manage dependencies.

```bash
# Create a virtual environment
python -m venv venv

# Activate it (Windows)
.\venv\Scripts\activate

# Activate it (macOS/Linux)
source venv/bin/activate

# Install the required libraries from the provided file
pip install -r requirements.txt
```

# Usage Instructions

Follow these steps sequentially to run the full pipeline.

### Step 1: Convert the IDD Dataset

Run the conversion script from the root of your project directory to create the `master_yolo_dataset` folder.

```bash
python convert_dataset.py
```

### Step 2: Train the YOLOv8 Model

Start the training process using the newly created dataset. Customize training parameters like epochs and batch size as needed.

```bash
python train.py --model yolov8x-seg.pt --data master_yolo_dataset/data.yaml --epochs 100 --batch 2 --name vr_safety_training
```

  * `--model`: The base YOLOv8 model to start with.
  * `--data`: Path to the `data.yaml` file created in Step 1.
  * `--name`: A name for your training run. Results will be saved in `runs/segment/vr_safety_training/`.

### Step 3: Extract Features from Frames

Use the best weights from training to run inference on your dataset of VR frames.

```bash
# IMPORTANT: Update the --weights path to match your training run name
python features_gen.py \
    --input-dir ./Frames_Dataset/ \
    --weights ./runs/segment/vr_safety_training/weights/best.pt \
    --output-dir ./Final_Data_Output \
    --fps 30 \
    --save-visuals True
```

  * `--input-dir`: Path to the directory containing your video frames.
  * `--weights`: Path to the `best.pt` file generated in Step 2.
  * `--output-dir`: Where to save the final CSV files and visuals.

# Output Description

The feature extraction script produces the following outputs in the specified directory:

  * **`frame_summary.csv`**: Contains one row for each processed frame, detailing object counts and the percentage of the frame covered by each class (e.g., road, sky, vegetation).
  * **`object_details.csv`**: Contains one row for each object detected in each frame, including its `track_id`, `class_name`, `confidence`, estimated `proximity_depth`, and calculated speeds.
  * **`visuals/` (Optional)**: If `--save-visuals` is `True`, this directory contains output images with detection boxes, segmentation masks, and tracking IDs overlaid on the original frames.

# Troubleshooting

  * **CUDA Out of Memory**: Reduce the `--batch` size (e.g., `--batch 1`) or the image size with `--imgsz 416`. Alternatively, switch to a smaller model like `yolov8l-seg.pt`.
  * **Slow Inference**: Ensure you are using a CUDA-enabled GPU. Increase the `--batch-size` argument in `features_gen.py` if your GPU has sufficient VRAM.
  * **No Objects Detected**: Verify the `--weights` path in `features_gen.py` is correct. Check the training logs (`results.csv` in the run directory) to ensure the model trained properly and achieved a reasonable mAP score.

# Acknowledgments

  * This work uses the [India Driving Dataset (IDD)](http://idd.insaan.iiit.ac.in/), provided by IIIT Hyderabad. We thank them for making this valuable resource available to the research community.
  * Object detection and segmentation capabilities are powered by the [YOLOv8](https://github.com/ultralytics/ultralytics) model from Ultralytics.
  * Depth estimation is performed using the [Depth-Anything-V2](https://github.com/LiheYoung/Depth-Anything) model.


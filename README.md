# Lightweight Road Damage Detection in Indonesia: Training Custom CNNs from Scratch and Optimizing Models for Embedded Systems

Team Member:
- Johanes Cedrick W. (2702213801)
- Villyan Sutanto ()2702291311
- Marco Linardi (2702223046)

## 1. Introduction

Road damage such as cracks and potholes may reduce comfort and safety for road drivers. In Indonesia, road condition monitoring still relies mostly on manual visual surveys and public reports, which are slow, costly, and inconsistent between observators.

This project builds a lightweight road damage detector that can run on low-cost embedded hardware, such as vehicle-mounted camera. The project follows three constraints:
- No pretrained weights
- Uses custom CNN feature extractor
- Model predicts boxes, class, and scores

This project covers data preprocessing, detection modeling, optimization, performance evaluation, and model compression for embedded system.

## 2. About the Dataset

The dataset used in this project is RDDC2024-ID, a crowdsourced road damage detection for DNN object detection from Endurance Challenge Indonesia. Dataset is released under the MIT license, that can be check here: https://github.com/endurancechallengeindonesia/RDDC2024-ID. The images are video frames of Indonesian roads recorded by many contributors, the label uses YOLO format (`class x_center y_center width height`) that are normalized to 0-1.

| id | Class | Boxes | Images |
|---|---|---|---|
| 0 | Longitudinal Crack | 5,127 | 3,278 |
| 1 | Lateral Crack | 3,432 | 2,019 |
| 2 | Alligator Crack | 3,675 | 2,234 |
| 3 | Pothole | 6,249 | 2,917 |
| 4 | Other | 1,728 | 1,282 |
| | **Total** | **20,211** | **7,101** |

Based on data audit findings:
- 9.048 images, of which 1.947 have no label file. These images were dropped, because most of them show undamages roads, but some contain minor damage, so to reduce any missclassification, these images cannot safely be used as background images
- There are 0 unreadable images, 0 invalid label lines, 3 pairs of duplicates, 37 very small boxes

Full dataset is not reuploaded to this repository. Download the link in original repository and place on `Data/RDDC 2024_image/` and `Data/RDDC 2024_label`

## 3. Methods

### 3.1. Preprocessing
Data Preprocessing: Data auditing including pairing, readability, duplicates, label validity, box checking and Exploratory Data Analysis (EDA) including class distritbution, box size, aspect ratio, and sample images analysis.

Data Splitting: Because images are video frames, near-identical images are grouped with perceptual hashing. The data is then split into 80/10/10 (%) group, so similar frames never appear in both train and test. Test set is locked and is not used for any tuning during training

Augmentation: Horizontal flip, small rotation, scale and shift, brightness, blur, noise, and JPEG compression.

### 3.2. Modeling
HOG, LBP, and gradient-orientation features with linear SVM and Random Forest on image patches. This shows the limit of hand-crafted features compared with CNN.

**Custom CNN Model** <br>
Backbone: 4 stages of depthwise-separable residual blocks, with outputs stride 4, 8, 16, 32<br>
Neck: Top-down feature fusion into single stride feature map<br>
Head: Anchor-free, following CenterNet. Predicts class heatmap, box size, and sub-pixel offset, and decodes detections with max-pooling<br>
Training: Focal loss for the heatmap and L1 loss for size and offset, AdamW with 
warmup, cosine decay, mixed precision, gradient clipping, and EMA weights.

| ID | Experiment |
|---|---|
| E1 | Random split vs grouped split (data leakage) |
| E2 | RGB vs RGB + edge channel |
| E3 | Without vs with SE |
| E4 | Width multiplier 0.5 vs 1.0 |
| E5 | Input size 512 vs 640 |
| E6 | Light vs full augmentation |

Model will be compressed by channel pruning, ONNX export, INT8 quantization, measured on the target embedded device

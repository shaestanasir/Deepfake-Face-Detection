# Deepfake-Face-Detection
Deepfake face detection pipeline using EfficientNet-B3 fine-tuning on FaceForensics++ dataset, achieving 93.95% validation accuracy with MTCNN localization, PyTorch training, augmentation, and balancing.

# DeepFake Detection using transfer Learning

# 1. Project Overview
My project implements binary deepfake detection system using "EfficientNet-B3" with end-to end fine-tuning on the FaceForensics++ Dataset (c23 compression level). A complete pipeline was built from raw videos -> frame extraction -> face cropping with MTCNN -> Real and Fake  class-balanced dataset (Because the raw crops were very imbalanced) -> Training with strong augumentation and hyper-parameter tuning. After trying different learning rates, batch sizes and augumentation settings then after, I reached 93.95% validation accuracy.

# The code extends the open-source repository:  
https://github.com/github.com/nii-yamagishilab/ssl_vits_df  

# Dataset used (Kaggle version):  
https://www.kaggle.com/datasets/hungle3401/faceforensics

# 2. Main Requirements
- Python 3.10  
- torch ≥ 2.0  
- torchvision  
- timm ≥ 0.9.12  
- opencv-python  
- mtcnn  
- tqdm  
- scikit-learn  
- numpy

# To comply with file size constraints, this repository contains only a minimal subset of extracted face images (five real and five fake). The full training process was conducted on the complete set of extracted frames derived from the FaceForensics++ dataset.


# 3. Key Features
- Full fine-tuning of EfficientNet-B3 (ImageNet pretrained)
- 93.95% validation accuracy on balanced FaceForensics++ (c23) face crops
- Custom reproducible dataset generation (`create_lists.py`, seed=42)
- Perfect 1:1 class balancing via random under-sampling
- Strong training augmentation pipeline
- Comprehensive hyper-parameter search
- Confusion matrix + training curves included
- Dataset provided (`extracted_real` + `extracted_fake`)
- Optional Vision Transformer baseline experiment included

# 4. Folder Contents
|-README.md
|-create_lists.py                   # Class-balancing script
|-train.txt  
|-val.txt                           # Lists before final converison
|-train_final.txt
|-val_final.txt                     # Final balanced lists
|
|-FF++                              # Dataset 
|  |-extracted_real/                # real face crops
|  |-extracted_fake/                # fake face crops
|
|-EfficientNet_B3/
   |-TrainTrain_EfficientNet_B3.py  # Training script
   |-best_effnet.pth                # Best model weights
   |-result_effnet.png              # Confusion matrix
   |-effnet_training_curves.png     # Loss & accuracy curves


# 5. How to Run EfficientNet-B3 
 1. Face crops are already in extracted_real/ and extracted_fake/

 2. Create balanced lists
python create_lists.py

 3. Train the model
python "EfficientNet_B3/Train_EfficientNet_B3.py"
# (use python3 on Mac/Linux)

# 6. Results
Model: EfficientNet-B3 (full fine-tuning)
Validation Accuracy: 93.95%
Confusion matrix: EfficientNet_B3/result_effnet.png
Training curves: EfficientNet_B3/effnet_training_curves.png



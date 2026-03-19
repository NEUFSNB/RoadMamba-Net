# RoadMamba-Net

The goal of this project is to accurately segment haul roads and access roads from aerial/ drone imagery in open-pit mines. The model is a [U-Net / DeepLabV3+ / SegFormer] based architecture, trained on over 1,300 manually annotated images. It achieves 73.55% mIoU on the test set.

The dataset used for training is Open-Pit Iron Mine Road Segmentation Dataset (available on Mendeley Data). Due to ongoing research and site confidentiality, the full dataset is not publicly downloadable.

To request access:

Send an email to fan1504@foxmail.com with:

Your name, affiliation, and position.

A brief description of your intended research and how you plan to use the data.

Agreement to cite this repository and the dataset in any publications.

Upon approval, you will receive a download link or a data package.

The dataset contains:

1,300+ high-resolution images (RGB, 224x224).

Pixel-level segmentation masks in PNG.

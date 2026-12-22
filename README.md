# Deepfake detection with ConvNeXt-Tiny and EfficientNetV2-S

**ConvNeXt-Tiny made 692 fewer mistakes on 10,905 test images.** Almost the entire difference came from false alarms. It flagged 690 real images as fake, compared with 1,365 for EfficientNetV2-S. Both models detected more than 98% of the fake images.

[Training notebook](notebooks/deepfake_detection.ipynb) · [Test matrices](results/test.json) · [Training history](results/history.csv) · [Verify results](evaluate.py)

## What the comparison revealed

EfficientNetV2-S had the higher peak validation F1 (0.9875 vs. 0.9868), but ConvNeXt-Tiny achieved higher F1 on the test set. We selected each model's checkpoint by validation F1 for the fake class. The test results below compare those two checkpoints.

| Test metric | ConvNeXt-Tiny | EfficientNetV2-S |
|---|---:|---:|
| Accuracy | **92.94%** | 86.59% |
| Precision for fake images | 88.69% | 79.81% |
| Recall for fake images | 98.54% | 98.23% |
| F1 for fake images | 0.9336 | 0.8807 |
| Real images flagged as fake | 690 / 5,413 | 1,365 / 5,413 |
| Fake images missed | 80 / 5,492 | 97 / 5,492 |

![Validation F1 over eight epochs and false positives and negatives for each model](results/comparison.png)

The **6.35 percentage-point accuracy gap** consists of 675 fewer false alarms and 17 fewer missed fakes. Even the stronger model flagged 12.75% of real images incorrectly. A prediction alone cannot establish that an image is manipulated.

## Verify the numbers in seconds

Run these commands from the repository root with Python 3.10 or newer. They use the standard library and require no GPU, network, images or model weights.

```bash
python3 evaluate.py
python3 -m unittest discover -s tests -v
```

The script recomputes metrics from the saved confusion matrices and compares them with the original notebook's four-decimal output. Rows are true labels, columns are predictions, and both use the order **Fake, Real**. The positive class is Fake (index 0). To regenerate the chart, install Matplotlib 3.7 or newer and run `python3 plot.py`.

## Experiment design

```mermaid
flowchart TD
    A["Predefined image splits"] --> B["Training images with augmentation"]
    B --> C["ConvNeXt-Tiny"]
    B --> D["EfficientNetV2-S"]
    C --> E["Choose each checkpoint by validation F1"]
    D --> E
    E --> F["Compare on the same test images"]
    F --> G["Inspect ConvNeXt errors with Grad-CAM"]
```

The [Deepfake and Real Images dataset](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) contained **190,335 facial images** across the following splits.

| Split | Fake | Real | Total |
|---|---:|---:|---:|
| Training | 70,001 | 70,001 | 140,002 |
| Validation | 19,641 | 19,787 | 39,428 |
| Test | 5,492 | 5,413 | 10,905 |

1. Resize images to 224 × 224 and apply ImageNet normalization. Only training images receive random flips, rotation and color jitter.
2. Replace each pretrained classifier with a two-class output. Train the classifier for two epochs at a learning rate of 0.001, then fine-tune all layers for six epochs starting at 0.0001.
3. Use AdamW, cross-entropy with 0.05 label smoothing, batch size 32 and a validation-loss scheduler. The highest validation F1 occurred at epoch 7 for ConvNeXt and epoch 5 for EfficientNet.
4. Inspect correct predictions and both types of errors with Grad-CAM on the final ConvNeXt stage. The heatmaps show regions associated with predictions. They cannot prove where an image was altered.

## Run the training notebook

The original experiment used Google Colab, Python 3.12.13, PyTorch 2.11.0 with CUDA 12.8, a Tesla T4 and seed 42. The dependency list gives suggested versions. Exact results can vary with hardware, software and random sampling.

1. Obtain the dataset under its applicable terms and extract it outside the tracked files. Set the environment variable below to the directory containing **Train**, **Validation** and **Test**. Each must contain **Fake** and **Real** subdirectories.
2. From the repository root, use a fresh Python environment with a compatible PyTorch and torchvision installation. On macOS or Linux run the following commands, replacing the dataset path.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export DEEPFAKE_DATA="/absolute/path/to/Dataset"
jupyter lab notebooks/deepfake_detection.ipynb
```

3. Run the notebook in order. Pretrained weights download on first use. Use a GPU for full training. Each setup run creates a fresh directory under `runs/` relative to the kernel working directory. Keep the checkpoint files, images and executed notebook private.

The portfolio notebook replaces the original Drive search and archive export with explicit local paths. It checks the class mapping across splits and trains both models before test evaluation. The recorded results and chart come from the original saved outputs. CI checks code, notebook structure and aggregate results without retraining.

## Scope and credits

This experiment covers binary classification of still face images on one dataset. The saved results do not establish performance on unseen generators, videos or different populations. Identity overlap and near-duplicate images across splits were not independently audited. The original run provides no estimate of variation across seeds.

**University of Michigan–Dearborn · CIS 579 Artificial Intelligence · 2026**

Team project by **Nabonita Das, Ali Hamza and Akash Patel**. The team report is titled *Explainable Deep Learning for Real and AI-Generated Image Detection with Model Comparison*. Dataset files, face samples, model weights and private course materials are excluded from this repository.

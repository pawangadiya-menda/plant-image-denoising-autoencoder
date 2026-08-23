# 🌿 Plant Image Denoising Using Autoencoders

> **Open the project in Google Colab:**
>
> [▶ Open in Google Colab](https://colab.research.google.com/drive/1wfYTikvn0lWaC52j9ZmCaTWymRPXfg70#scrollTo=zsNMGmDn-t2G)

A deep learning project that uses a **Convolutional Autoencoder** to remove noise from plant leaf images.

The model is trained using **paired images**:

- **Input:** Noisy plant image
- **Target:** Corresponding pure/clean plant image

The objective is to train the autoencoder to learn how to reconstruct a clean image from a noisy version.

## 🎯 Problem Statement

Image quality can significantly impact computer vision applications such as plant disease detection. This project learns the transformation:

```text
Noisy Image → Denoising Autoencoder → Clean / Reconstructed Image
```

The training objective is:

```text
Loss = MSE(Decoder Output, Actual Pure Image)
```

## 📂 Dataset Design

The project uses two separate datasets:

```text
Noisy_Dataset/Train_Data/<class>/<image>
                ↕ matched by class + filename
Pure_Dataset/Train_Data/<class>/<image>
```

Each training item is a pair:

```text
(Noisy Image, Corresponding Pure Image)
```

The images are **paired for training but are not merged**.

## ⚙️ Stage 1 — Data Preparation

A custom `PairedPlantDataset` matches corresponding images:

```python
dataset = PairedPlantDataset(
    noisy_dir=noisy_path,
    pure_dir=pure_path,
    transform=transform
)
```

The matched pairs are split into:

- **80% training**
- **20% testing**

The noisy image and its pure target always remain in the same split.

## 🧠 Stage 2 — Autoencoder Architecture

```text
Noisy Image
     ↓
Encoder
     ↓
Latent / Compressed Representation
     ↓
Decoder
     ↓
Denoised Output Image
```

- **Encoder:** learns a compact representation of the noisy input.
- **Decoder:** reconstructs an output image from that learned representation.

## 🔄 Stage 3 — Model Training

Each batch contains separate noisy inputs and pure targets:

```python
for noisy_images, pure_images in trainloader:
    outputs = model(noisy_images)
    loss = criterion(outputs, pure_images)
```

The flow is:

```text
Noisy Image
     ↓
Autoencoder
     ↓
Decoder Output ───────┐
                      │ Compare
Pure Image ───────────┘
                      ↓
                    Loss
                      ↓
             Backpropagation
                      ↓
              Update Weights
```

The pure image does **not** pass through the model. It is the ground-truth target used to teach the model what the reconstructed output should resemble.

## 📊 Stage 4 — Testing & Evaluation

The held-out test pairs are used to evaluate the trained model:

```text
Test Noisy Image
       ↓
Trained Autoencoder
       ↓
Denoised Output
       ↓
Compare with Corresponding Pure Image
```

A useful qualitative evaluation is:

```text
Noisy Input → Model Output → Pure Target
```

## 🛠️ Technologies

- Python
- PyTorch
- Torchvision
- Google Colab
- PIL / Pillow
- Matplotlib

## 📓 Implementation

The current implementation is hosted in the linked **Google Colab notebook**. The repository contains the project documentation, dependency information and Git configuration.

## 🔍 Product / AI Lens

This project demonstrates a supervised image-reconstruction pattern that can be relevant when downstream systems depend on input quality. The key question is not only whether the reconstructed image looks cleaner, but whether denoising improves the performance of the downstream task, such as plant disease classification.

## 🚀 Future Improvements

- Add a dedicated validation split
- Compare more epochs and architectures
- Experiment with skip connections or U-Net-style models
- Evaluate reconstruction quality using PSNR and SSIM
- Compare reconstruction losses
- Measure whether denoising improves downstream classification

## 🔗 Related Projects

- [🖼️ Image Classification with CNNs](https://github.com/pawangadiya-menda/Image-Classification)
- [📚 India District Literacy Prediction](https://github.com/pawangadiya-menda/india-district-literacy-prediction)
- [🤖 AI Agents](https://github.com/pawangadiya-menda/Agents)

## 👤 Author

**Pawan Kumar Gadiya**

[GitHub](https://github.com/pawangadiya-menda) · [LinkedIn](https://www.linkedin.com/in/pawangadiya/)

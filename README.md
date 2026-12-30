# 🎨 Anime Face Generation using DCGAN

A Deep Convolutional Generative Adversarial Network (DCGAN) built with TensorFlow and Keras. It learns from 5,000 anime faces and generates new ones. After every epoch it also reports how many fake images **fooled** the Discriminator, how many were **caught**, and the accuracy on real and fake images.

## 📌 How It Works

Two neural networks compete with each other:

- **Generator:** turns 100 random numbers (noise) into a fake 64×64 anime face.
- **Discriminator:** looks at an image and gives a score from 0 (fake) to 1 (real).

```
Random noise → Generator → Fake image ─┐
                                       ├→ Discriminator → Real or fake?
Dataset ─────────────────→ Real image ─┘
```

For every batch:

1. The Discriminator learns to call real images real and fake images fake.
2. The Generator learns to make images that the Discriminator calls real.

## 📂 Dataset

- **Source:** [Anime Faces](https://www.kaggle.com/datasets/soumikrakshit/anime-faces) on Kaggle (21,551 images)
- **Used for training:** 5,000 randomly selected images
- **Image size:** 64×64 RGB
- **Preprocessing:** pixels normalized from 0–255 to -1–1

The notebook downloads the dataset with `kagglehub`.

## ⚙️ Settings

| Setting | Value |
|---|---|
| Training images | 5,000 |
| Image size | 64 × 64 × 3 |
| Noise size | 100 |
| Batch size | 32 |
| Epochs | 50 |
| Generator learning rate | 0.0003 |
| Discriminator learning rate | 0.0001 |
| Optimizer | Adam (beta_1 = 0.5) |
| Loss | Binary Cross Entropy |

## 🏗️ Model Architecture

**Generator** (6,065,603 parameters)

`Noise (100) → Dense → 8×8×512 → 16×16×256 → 32×32×128 → 64×64×64 → 64×64×3 image`

Uses `Conv2DTranspose` and `ReLU`, with `tanh` at the output.

**Discriminator** (406,081 parameters)

`64×64×3 image → 32×32×64 → 16×16×128 → 8×8×128 → Flatten → Dropout → 1 score`

Uses `Conv2D`, `BatchNormalization` and `LeakyReLU`, with `sigmoid` at the output.

## 📏 Evaluation

| Metric | Meaning |
|---|---|
| Fooled % | Fake images the Discriminator called real (score ≥ 0.5) |
| Caught % | Fake images the Discriminator called fake (score < 0.5), same as fake image accuracy |
| Real accuracy | Real images correctly called real |
| Overall accuracy | Correct answers on real and fake images together |

An overall accuracy near 50% means the Discriminator is close to guessing. Loss does not have to fall steadily in a GAN, so the generated images should also be checked.

## 📊 Results

| Metric | First epoch | Last epoch |
|---|---|---|
| Fooled % | ADD | ADD |
| Caught % | ADD | ADD |
| Real accuracy % | ADD | ADD |
| Overall accuracy % | ADD | ADD |
| Discriminator loss | ADD | ADD |
| Generator loss | ADD | ADD |

## 📝 Notebook Steps

1. Import the libraries
2. Download the dataset and select 5,000 images
3. Display sample images
4. Load, reshape and normalize the images
5. Build the Generator
6. Build the Discriminator
7. Define the DCGAN training step and metrics
8. Train the model and show results after every epoch
9. Display the results table and graphs
10. Generate a new anime face

## 🚀 How to Run

1. Open the notebook in [Google Colab](https://colab.research.google.com).
2. Select **Runtime → Change runtime type → GPU**.
3. Click **Runtime → Run all**.
4. The trained Generator is saved as `generator.h5`.

## 🔮 Future Improvements

- Train on the full dataset
- Train for more epochs
- Generate higher resolution images

## 🛠️ Tools Used

Python, TensorFlow, Keras, NumPy, Matplotlib, KaggleHub, Google Colab

## 🙏 Credits

Based on the [Anime Face Generation DCGAN tutorial](https://github.com/aswintechguy/Deep-Learning-Projects) by aswintechguy. This version adds a Google Colab dataset download, a 5,000 image subset, fooled and caught percentages, accuracy tracking, a per-epoch comparison, and result graphs.

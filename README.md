# MNIST Classification - MLP vs CNN vs ResNet

Comparison of three neural network architectures on the
[MNIST handwritten digits dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)
(60,000 training / 10,000 test images, 28×28 grayscale).

## Project structure

```
.
├── data.ipynb        # Dataset download, raw .idx loader, MNISTDataset class,
│                       data exploration (sample images, class distribution, stats)
├── models.ipynb      # Three architectures: MLP, CNN, ResNet_MNIST
├── tune.ipynb        # Grid search over lr × batch_size × optimizer on a
│                       held-out val split + 4 result plots
├── train.ipynb       # Trains all three models, saves weights to ./models/
├── evaluate.ipynb    # Loads trained weights, computes accuracy / precision /
│                       recall / F1, plots confusion matrices, comparison chart
├── main.py
├── pyproject.toml
└── model_weights/   # Created at runtime — holds *_weights.pth + plots + comparison.csv
├── Figures          # Shows all the output plots from traning and evaluations 
```

The notebooks import from each other (`from data import ...`, `from models import ...`)
via the [`import-ipynb`](https://pypi.org/project/import-ipynb/) package, so you don't
have to convert anything to `.py`.

## How to run

1. Install dependencies (one of):
   ```
   uv sync
   # or
   pip install -e .
   ```

2. Open and run **`data.ipynb`** end-to-end. This downloads MNIST via `kagglehub`
   and shows the exploration plots.

3. *(Optional)* Run **`tune.ipynb`** to grid-search over learning rate, batch size,
   and optimizer for one model. It uses a 90/10 train/val split and produces 4 plots: heatmap, ranked bar, top-N curves, and
   marginal effects. Apply the printed best config to the next step.

4. Run **`train.ipynb`**. It loops through `MLP`, `CNN`, `ResNet_MNIST` and saves
   `mlp_weights.pth`, `cnn_weights.pth`, `resnet_mnist_weights.pth` into `./model_weights/`.
   With 10 epochs and batch size 128 this takes a few minutes per model on CPU.

5. Run **`evaluate.ipynb`**. It loads each set of weights, runs the test set,
   and prints / saves the comparison.

## Models

| Model          | Notes |
|----------------|-------|
| `MLP`          | 2 hidden layers (512, 256) + Dropout(0.2). Treats the image as a 784-vector. |
| `CNN`          | 3 conv blocks (32→64→128 channels) with maxpool, then 256-d FC + Dropout(0.5). |
| `ResNet_MNIST` | Small ResNet adapted for 28×28 inputs (3 stages of residual blocks, 64→128→256). |

## What evaluate.ipynb reports

- Per-model: accuracy, weighted precision / recall / F1
- Per-model: confusion matrix (PNG saved to `./Figures/`)
- Per-model: a few misclassified examples (PNG saved to `./Figures/`)
- Comparison table → `./model_weights/model_comparison.csv`
- Comparison bar chart → `./Figures/model_comparison_bar.png`

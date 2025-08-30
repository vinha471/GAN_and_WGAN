# GAN and WGAN Implementation

This project implements and trains both traditional **Generative Adversarial Networks (GANs)** and **Wasserstein GANs (WGANs)** on the MNIST dataset for handwritten digit generation. The project serves as a comprehensive exploration of generative models and their training dynamics.

## Table of Contents

-   [Overview](#overview)
-   [File Structure](#file-structure)
-   [Installation](#installation)
-   [Quick Start](#quick-start)
-   [Implementation Details](#implementation-details)
-   [Usage](#usage)
-   [Examples](#examples)
-   [API Reference](#api-reference)
-   [Requirements](#requirements)
-   [Results](#results)
-   [Learning Objectives](#learning-objectives)
-   [Technical Details](#technical-details)
-   [Contributing](#contributing)
-   [License](#license)
-   [References](#references)
-   [Future Work](#future-work)

## Overview

This project demonstrates the implementation and training of generative adversarial networks, starting with traditional GANs and extending to Wasserstein GANs. The project is structured in two main parts:

1. **Traditional GAN**: Implements the original GAN architecture with generator and discriminator networks
2. **Wasserstein GAN (WGAN)**: Implements WGAN with gradient penalty for more stable training

Both implementations are trained on the MNIST dataset to generate realistic handwritten digits, providing hands-on experience with generative model training and the challenges associated with GAN convergence.

## File Structure

```
GAN_and_WGAN/
├── README.md                    # This file
├── GAN_Experiements.ipynb      # Main Jupyter notebook with implementation
├── requirements.txt             # Python dependencies
├── data/                       # Dataset storage (auto-created)
    └── MNIST/                 # MNIST dataset files
        ├── raw/               # Raw dataset files
        └── processed/         # Processed dataset files
```

## Installation

### Prerequisites

-   Python 3.7 or higher
-   pip package manager
-   CUDA-capable GPU (recommended for faster training)
-   Jupyter Notebook or JupyterLab

### Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd GAN_and_WGAN
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook:

```bash
jupyter notebook GAN_Experiements.ipynb
```

## Quick Start

1. **Load the MNIST dataset**:

```python
from GAN_Experiements import load_mnist

train_loader, val_loader, test_loader = load_mnist(batch_size=64)
```

2. **Train a traditional GAN**:

```python
from GAN_Experiements import Generator, Discriminator, train_gan

generator = Generator()
discriminator = Discriminator()

train_gan(generator, discriminator, train_loader, num_epochs=50)
```

3. **Train a Wasserstein GAN**:

```python
from GAN_Experiements import Generator, Critic, train_wgan_wp

generator = Generator()
critic = Critic()

train_wgan_wp(generator, critic, train_loader, num_epochs=50)
```

## Implementation Details

### Traditional GAN Architecture

The traditional GAN implementation follows the original paper "Generative Adversarial Networks" (Goodfellow et al., 2014):

-   **Generator**: Transforms random noise into realistic images
    -   Input: Random noise vector (100-dimensional)
    -   Architecture: Fully connected layers with ReLU activation
    -   Output: 28×28 grayscale images
-   **Discriminator**: Distinguishes between real and generated images
    -   Input: 28×28 grayscale images
    -   Architecture: Fully connected layers with LeakyReLU activation
    -   Output: Probability of image being real (0-1)

### Wasserstein GAN (WGAN) Architecture

The WGAN implementation addresses training stability issues:

-   **Generator**: Similar architecture to traditional GAN
-   **Critic**: Modified discriminator that outputs unbounded scalar values
    -   Uses Wasserstein distance instead of Jensen-Shannon divergence
    -   Implements gradient penalty for Lipschitz constraint
    -   More stable training dynamics

### Key Components

-   **Data Loading**: MNIST dataset with train/validation/test splits
-   **Network Architectures**: Customizable generator and discriminator/critic networks
-   **Training Functions**: Separate training loops for GAN and WGAN
-   **Evaluation Metrics**: Loss tracking and generated image visualization
-   **Checkpointing**: Model saving and loading for training continuation

## Features

-   **Dual Implementation**: Both traditional GAN and WGAN architectures
-   **Modular Design**: Clean separation between generator, discriminator, and training logic
-   **Visualization Tools**: Built-in plotting for training progress and generated samples
-   **Checkpoint System**: Save and resume training from any point
-   **GPU Support**: CUDA acceleration for faster training
-   **Reproducibility**: Fixed random seeds for consistent results

## Usage

The notebook is structured in logical sections:

1. **Setup and Helper Functions**: Data loading, visualization, and utility functions
2. **Traditional GAN Implementation**: Generator and discriminator architectures
3. **GAN Training**: Training loop with loss tracking and sample generation
4. **WGAN Implementation**: Critic network and gradient penalty
5. **WGAN Training**: Wasserstein distance-based training
6. **Results and Comparison**: Performance analysis and generated samples

### Training Parameters

-   **Learning Rate**: 0.0002 (default for both generator and discriminator)
-   **Batch Size**: 64 (configurable)
-   **Epochs**: 50 (configurable)
-   **Optimizer**: Adam with β₁=0.5, β₂=0.999
-   **Loss Functions**: Binary Cross Entropy (GAN), Wasserstein (WGAN)

## Examples

### Basic GAN Training

```python
# Initialize networks
generator = Generator()
discriminator = Discriminator()

# Train the GAN
train_gan(
    generator,
    discriminator,
    train_loader,
    num_epochs=50,
    lr_g=0.0002,
    lr_d=0.0002
)
```

### WGAN Training with Gradient Penalty

```python
# Initialize networks
generator = Generator()
critic = Critic()

# Train the WGAN
train_wgan_wp(
    generator,
    critic,
    train_loader,
    num_epochs=50,
    lr_g=0.0002,
    lr_d=0.0002,
    beta1=0.5
)
```

### Generate New Images

```python
# Generate samples from trained generator
with torch.no_grad():
    noise = torch.randn(16, 100).to(device)
    fake_images = generator(noise)

# Visualize generated images
show_images(fake_images, title="Generated Digits")
```

## API Reference

### Core Classes

#### `Generator`

Generates images from random noise vectors.

**Methods:**

-   `__init__()`: Initialize the generator architecture
-   `forward(x)`: Generate images from noise input

**Architecture:**

-   Input: 100-dimensional noise vector
-   Hidden layers: Fully connected with ReLU activation
-   Output: 28×28 grayscale images

#### `Discriminator`

Traditional discriminator that outputs probabilities.

**Methods:**

-   `__init__()`: Initialize the discriminator architecture
-   `forward(x)`: Classify images as real or fake

**Architecture:**

-   Input: 28×28 grayscale images
-   Hidden layers: Fully connected with LeakyReLU activation
-   Output: Single probability value

#### `Critic`

WGAN critic that outputs unbounded scalar values.

**Methods:**

-   `__init__()`: Initialize the critic architecture
-   `forward(x)`: Output critic score for input images

**Architecture:**

-   Similar to discriminator but outputs unbounded values
-   Used for Wasserstein distance calculation

### Training Functions

#### `train_gan(generator, discriminator, train_loader, num_epochs=10, lr_g=0.0002, lr_d=0.0002, beta1=0.5)`

Trains a traditional GAN.

**Parameters:**

-   `generator`: Generator network instance
-   `discriminator`: Discriminator network instance
-   `train_loader`: Training data loader
-   `num_epochs`: Number of training epochs
-   `lr_g`: Learning rate for generator
-   `lr_d`: Learning rate for discriminator
-   `beta1`: Beta1 parameter for Adam optimizer

#### `train_wgan_wp(generator, critic, train_loader, num_epochs=10, lr_g=0.0002, lr_d=0.0002, beta1=0.5)`

Trains a Wasserstein GAN with gradient penalty.

**Parameters:**

-   `generator`: Generator network instance
-   `critic`: Critic network instance
-   `train_loader`: Training data loader
-   `num_epochs`: Number of training epochs
-   `lr_g`: Learning rate for generator
-   `lr_d`: Learning rate for critic
-   `beta1`: Beta1 parameter for Adam optimizer

### Utility Functions

#### `load_mnist(batch_size=64, val_split=0.1)`

Loads MNIST dataset with train/validation/test splits.

**Parameters:**

-   `batch_size`: Size of training batches
-   `val_split`: Fraction of training data for validation

**Returns:**

-   `train_loader`: Training data loader
-   `val_loader`: Validation data loader
-   `test_loader`: Test data loader

#### `save_checkpoint(model, optimizer, epoch, loss, save_path='checkpoints')`

Saves model checkpoint for training continuation.

#### `show_images(images, title="Images")`

Visualizes a grid of images.

## Requirements

-   Python 3.7+
-   PyTorch 1.9+
-   torchvision 0.10+
-   matplotlib 3.3+
-   numpy 1.19+
-   tqdm 4.60+
-   Jupyter Notebook

## Results

### Training Performance

-   **Traditional GAN**:
    -   Generator Loss: Varies during training
    -   Discriminator Loss: Varies during training
    -   Training Stability: Can be unstable, requires careful tuning
-   **WGAN**:
    -   Generator Loss: More stable progression
    -   Critic Loss: Consistent decrease
    -   Training Stability: Significantly more stable than traditional GAN

### Generated Image Quality

-   **Early Training**: Blurry, unrecognizable patterns
-   **Mid Training**: Recognizable digit shapes but low quality
-   **Late Training**: Clear, realistic handwritten digits
-   **WGAN Advantage**: Generally produces higher quality images with fewer artifacts

## Learning Objectives

This project demonstrates:

1. **GAN Fundamentals**: Generator-discriminator adversarial training
2. **Training Challenges**: Mode collapse, vanishing gradients, training instability
3. **WGAN Benefits**: Wasserstein distance, gradient penalty, improved stability
4. **PyTorch Implementation**: Custom network architectures, training loops, loss functions
5. **Generative Models**: Image generation from random noise
6. **Evaluation Metrics**: Loss tracking, visual quality assessment

## Technical Details

### Network Architectures

#### Generator

```
Input (100) → FC(256) → ReLU → FC(512) → ReLU → FC(1024) → ReLU → FC(784) → Tanh
```

#### Discriminator/Critic

```
Input (784) → FC(1024) → LeakyReLU → FC(512) → LeakyReLU → FC(256) → LeakyReLU → FC(1) → Sigmoid/Linear
```

### Training Dynamics

-   **Adversarial Training**: Generator and discriminator/critic compete
-   **Loss Functions**: Binary Cross Entropy (GAN), Wasserstein (WGAN)
-   **Optimization**: Adam optimizer with different learning rates
-   **Regularization**: Gradient penalty in WGAN for Lipschitz constraint

### Data Preprocessing

-   Images normalized to range [-1, 1]
-   Random noise vectors sampled from normal distribution
-   Batch processing with configurable batch sizes
-   Train/validation/test splits for evaluation

## Contributing

We welcome contributions! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Setup

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Potential Improvements

-   Additional GAN variants (DCGAN, StyleGAN, etc.)
-   Better evaluation metrics (FID, IS scores)
-   Conditional generation capabilities
-   Hyperparameter optimization
-   Multi-GPU training support

## License

This project is for educational purposes. Please refer to the original MNIST dataset license for data usage terms.

## References

-   Goodfellow, I., et al. (2014). Generative Adversarial Networks. NeurIPS.
-   Arjovsky, M., et al. (2017). Wasserstein GAN. ICML.
-   Gulrajani, I., et al. (2017). Improved Training of Wasserstein GANs. NeurIPS.
-   LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition. IEEE.

## Future Work

Potential extensions include:

-   **Advanced Architectures**: DCGAN, StyleGAN, BigGAN implementations
-   **Conditional Generation**: Class-conditional image generation
-   **Higher Resolution**: Generation of larger, more detailed images
-   **Domain Transfer**: Style transfer and image-to-image translation
-   **Evaluation Metrics**: Quantitative assessment of generated image quality
-   **Real-time Generation**: Interactive image generation applications

---

**Note**: This project is part of CS378: Generative Vision and Computing coursework. For questions or issues, please refer to the course materials or contact the course instructor.

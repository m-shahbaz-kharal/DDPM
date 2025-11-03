# My Denoising Diffusion Model Implementation
I knew the concept of denoising diffusion probabilistic models (DDPMs) since my early PhD days, however, I never implemented them myself. These days, after my PhD and during my Post-Doc days, I found some free time so my goal is to implement toy examples of all major generative models and making them general and clean enough to be used again, by me or someone looking for simple implementations that are easy to adapt to bigger projects.

This implmenetation is of a simple DDPM trained on [102 Category Flower Dataset](https://www.kaggle.com/datasets/nunenuh/pytorch-challange-flower-dataset) to generate flowers (unconditionally).

## Installation
Start by cloning this repo:
```
git clone https://github.com/m-shahbaz-kharal/DDPM
cd DDPM
```
Then install dependencies:
```
uv sync
```

## Run
* Download dataset by running `util\download-oxford-102-flower-dataset.py`.
* Open `main.ipynb`, this contains all the code for dataloader, noising schedules, embedding, network, training, and image generation.
* I suggest that you explore and execute cell by cell to both understand and seeing it all in action.

Note: The implementatio is tested on `CUDA-12.4` on `Windows 11`.

## To-Do
* Add `config.yaml` and `OmegaConf` to make it configurable.
* Use `Lightning` to make it scalable.
* Make it usable by: `uv run ddpm.py <data args, model args, training/inference args>`
### Pre-Trained Inference
### Custom Training

Thank you,
Muhammad Shahbaz

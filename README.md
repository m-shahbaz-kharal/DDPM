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
(Optional) Download 102 Category Flower Dataset dataset:
```
uv run util\download-oxford-102-flower-dataset.py
```

## Notebook
Note: The implementatio is tested on `CUDA-12.4` on `Windows 11`.
* Open `main.ipynb`, this contains all the code for dataloader, noising schedules, embedding, network, training, and image generation.
* I suggest that you explore and execute cell by cell to both understand and seeing it all in action.

## Run
Note: The implementatio is tested on `CUDA-12.4` on `Windows 11`.
This trains it on all available GPUs using `lightning`.
```
uv run ddpm.py # it takes default configuration from configs\default.yaml
```
Or
```
uv run ddpm.py --config <customized configs\default.yaml> --overrides <e.g. optim.lr=1e-5>
```

(Optional) Use Tensorboard to see training logs.
```
tensorboard --logdir=lightning_logs
```


## To-Do
### Pre-Trained Inference
### Custom Training

Thank you,
Muhammad Shahbaz

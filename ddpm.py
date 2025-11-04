# ------------------------------------------------------------------------------
# argument parsing to load configuration
import argparse
from omegaconf import OmegaConf

def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--overrides", nargs="*", help="YAML config overrides; e.g. optim.lr=1e-5")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if args.overrides:
        override_conf = OmegaConf.from_dotlist(args.overrides)
        cfg = OmegaConf.merge(cfg, override_conf)

    return cfg
# ------------------------------------------------------------------------------
# data module
from pathlib import Path

import lightning as L
from torchvision.datasets import ImageFolder

from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class ImageDataModule(L.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.root = Path(cfg.data.root)
        self.train = self.root / cfg.data.train
        self.valid = self.root / cfg.data.valid
        self.test = self.root / cfg.data.test
        self.transform = transforms.Compose(
            [
                transforms.Resize(cfg.data.img_reshape[:2]),
                transforms.ToTensor(),
                transforms.Normalize(cfg.data.norm.mean, cfg.data.norm.std)
            ]
        )

        self.batch_size = cfg.data.batch_size    
        self.num_workers = cfg.data.num_workers
        self.predict_batch_size = cfg.predictor.num_images

    def setup(self, stage: str):
        if stage == "fit":
            self.train_dataset = ImageFolder(root=self.train, transform=self.transform)
            self.valid_dataset = ImageFolder(root=self.valid, transform=self.transform)
        elif stage == "test":
            self.test_dataset = ImageFolder(root=self.test, transform=self.transform)    

    def train_dataloader(self):
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=True
        )
    
    def val_dataloader(self):
        return DataLoader(
            dataset=self.valid_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=True
        )
    
    def test_dataloader(self):
        return DataLoader(
            dataset=self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=True
        )
# ------------------------------------------------------------------------------
# model module
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import make_grid

from copy import deepcopy

class SinusoidalEmbedding(nn.Module):
    def __init__(self, cfg):
        super(SinusoidalEmbedding, self).__init__()
        assert cfg.model.noise_embedding.d_modal % 2 == 0, "d_modal must be divisible by 2"
        freqs = torch.exp(
            torch.linspace(
                torch.log(torch.tensor(cfg.model.noise_embedding.freq[0])),
                torch.log(torch.tensor(cfg.model.noise_embedding.freq[1])),
                cfg.model.noise_embedding.d_modal // 2
            )
        )
        angular_speeds = 2.0 * torch.pi * freqs
        self.register_buffer('angular_speeds', angular_speeds)
    
    def forward(self, x):
        return torch.concatenate([
            torch.sin(self.angular_speeds.to(x.device) * x), 
            torch.cos(self.angular_speeds.to(x.device) * x)
        ], dim=-1)

class ResidualBlock(nn.Module):
    def __init__(self, num_features=64):
        super(ResidualBlock, self).__init__()
        self.num_features = num_features
        self.bn = nn.BatchNorm2d(num_features=self.num_features, affine=False)
        self.conv_1 = nn.Conv2d(num_features, self.num_features, kernel_size=3, padding="same")
        self.swish = nn.SiLU()
        self.conv_2 = nn.Conv2d(num_features, self.num_features, kernel_size=3, padding="same")
    
    def forward(self, x):
        b, c, h, w = x.shape
        if c == self.num_features: pass
        elif hasattr(self, "shape_conv"): x = self.shape_conv(x)
        else:
            self.shape_conv = nn.Conv2d(c, self.num_features, kernel_size=1).to(x.device)
            x = self.shape_conv(x)
        residual = x
        x = self.bn(x)
        x = self.conv_1(x)
        x = self.swish(x)
        x = self.conv_2(x)
        return x + residual

class DownBlock(nn.Module):
    def __init__(self, block_depth=2, num_features=64):
        super(DownBlock, self).__init__()
        self.block_depth = block_depth
        self.residual_blocks = nn.ModuleList()
        for _ in range(self.block_depth):
            self.residual_blocks.append(ResidualBlock(num_features=num_features))
        self.avg_pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x):
        x, skips = x
        for i in range(self.block_depth):
            x = self.residual_blocks[i](x)
            skips.append(x)
        x = self.avg_pool(x)
        return x

class UpBlock(nn.Module):
    def __init__(self, block_depth=2, num_features=64):
        super(UpBlock, self).__init__()
        self.block_depth = block_depth
        self.residual_blocks = nn.ModuleList()
        for _ in range(self.block_depth):
            self.residual_blocks.append(ResidualBlock(num_features=num_features))
        self.up_sample = nn.UpsamplingBilinear2d(scale_factor=2)
        

    def forward(self, x):
        x, skips = x
        x = self.up_sample(x)
        for i in range(self.block_depth):
            x = torch.concatenate((x, skips.pop()), dim=1)
            x = self.residual_blocks[i](x)
        return x

class UNet(nn.Module):
    def __init__(self, cfg):
        super(UNet, self).__init__()
        self.d_modal = cfg.model.noise_embedding.d_modal

        # input
        self.noise_var_emb = SinusoidalEmbedding(cfg)
        self.input_img = nn.Conv2d(in_channels=3, out_channels=self.d_modal, kernel_size=1)
        # down
        self.downs = nn.ModuleList()
        for block_depth, num_features in zip(cfg.model.unet.downs.block_depths, cfg.model.unet.downs.num_features):
            self.downs.append(DownBlock(block_depth=block_depth, num_features=num_features))
        # residual
        self.flats = nn.ModuleList()
        for num_features in cfg.model.unet.flats:
            self.flats.append(ResidualBlock(num_features=num_features))
        # up
        self.ups = nn.ModuleList()
        for block_depth, num_features in zip(cfg.model.unet.ups.block_depths, cfg.model.unet.ups.num_features):
            self.ups.append(UpBlock(block_depth=block_depth, num_features=num_features))
        # output
        self.output = nn.Conv2d(self.d_modal, 3, kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, noise_var, img):
        bs, c, h, w = img.shape

        # input: img + noise_var
        x = self.input_img(img) # bs, d_modal, h, w
        noise_var_emb = self.noise_var_emb(noise_var).reshape(bs, self.d_modal, 1, 1) # bs, d_modal
        noise_var_emb = noise_var_emb.expand_as(x)
        x = torch.concatenate((x, noise_var_emb.to(x.device)), dim=1)
        # down
        skips = []
        for down in self.downs: x = down([x, skips])
        # flats
        for flat in self.flats: x = flat(x)
        # up
        for up in self.ups: x = up([x, skips])
        # output
        x = self.output(x)

        return x

class UNetDDPM(L.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self.network = UNet(self.cfg)
        self.diffusion_schedule = getattr(self, self.cfg.model.diff_schedule)
        self.loss = nn.L1Loss()

    def offset_cosine_diffusion_schedule(self, times):
        min_signal_rate = torch.tensor(0.02)
        max_signal_rate = torch.tensor(0.95)
        start_angle = torch.acos(max_signal_rate)
        end_angle = torch.acos(min_signal_rate)
        diff_angles = start_angle + times * (end_angle - start_angle)
        signal_rates = torch.cos(diff_angles)
        noise_rates = torch.sin(diff_angles)
        return signal_rates, noise_rates

    def denormalize_output(self, tensor, mean, std):
        mean = torch.tensor(mean).view(-1, 1, 1).to(tensor.device)
        std = torch.tensor(std).view(-1, 1, 1).to(tensor.device)
        return torch.clamp(tensor * std + mean, 0.0, 1.0)

    def forward(self, noisy_images, signal_rates, noise_rates, training):
        if training: network = self.network
        else: network = self.ema_network
        pred_noises = network(noise_rates ** 2, noisy_images)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_noises, pred_images

    def training_step(self, batch, batch_idx):
        images, _ = batch
        b, c, h, w = images.shape
        noises = torch.normal(0.0, 1.0, (b, c, h, w))
        diffusion_times = torch.rand((b, 1, 1, 1))
        signal_rates, noise_rates = self.diffusion_schedule(diffusion_times)
        noisy_images = signal_rates.type_as(images) * images + noise_rates.type_as(images) * noises.type_as(images)
        pred_noises, pred_images = self(noisy_images, signal_rates.to(noisy_images.device), noise_rates.to(noisy_images.device), training=True)
        if not hasattr(self, "ema_network"): self.ema_network = deepcopy(self.network) # happen once
        loss = self.loss(noises.to(pred_noises.device), pred_noises)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, _ = batch
        b, c, h, w = images.shape
        noises = torch.normal(0.0, 1.0, (b, c, h, w))
        diffusion_times = torch.rand((b, 1, 1, 1))
        signal_rates, noise_rates = self.diffusion_schedule(diffusion_times)
        noisy_images = signal_rates.type_as(images) * images + noise_rates.type_as(images) * noises.type_as(images)
        pred_noises, pred_images = self(noisy_images, signal_rates.to(noisy_images.device), noise_rates.to(noisy_images.device), training=False)
        loss = self.loss(noises.to(pred_noises.device), pred_noises)
        self.log('valid_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        _, gen_imgs_at_step_t = self.generate_imgs(images.device)
        gridable_imgs = [[] for _ in range(self.cfg.predictor.num_images)]
        for gen_batch in gen_imgs_at_step_t:
            for i, gen_img in enumerate(gen_batch):
                gridable_imgs[i].append(gen_img[0])
        flat_grid = [item for sublist in gridable_imgs for item in sublist]
        grid = make_grid(flat_grid, nrow=len(gen_imgs_at_step_t))
        self.logger.experiment.add_image("stages_of_generation", grid, self.global_step)
        
    def generate_imgs(self, device):
        initial_noise = torch.randn((self.cfg.predictor.num_images, 3, 64, 64)).to(device)
        diffusion_steps = self.cfg.predictor.diffusion_steps
        step_size = 1.0 / diffusion_steps

        images_at_step_t = [initial_noise]
        for step in range(diffusion_steps):
            diffusion_times = torch.ones((self.cfg.predictor.num_images, 1, 1, 1)).to(device) - step * step_size
            signal_rates, noise_rates = self.diffusion_schedule(diffusion_times)
            pred_noises, pred_images = self(initial_noise, signal_rates, noise_rates, training=False)
            next_diffusion_times = diffusion_times - step_size
            next_signal_rates, next_noise_rates = self.diffusion_schedule(next_diffusion_times)
            initial_noise = (next_signal_rates * pred_images + next_noise_rates * pred_noises)
            images_at_step_t.append(pred_images)
        
        final_gen_imgs = [
            self.denormalize_output(gen_img, self.cfg.data.norm.mean, self.cfg.data.norm.std)
            for gen_img in pred_images
        ]
        gen_imgs_at_step_t = []
        for imgs in images_at_step_t:
            gen_imgs_at_step_t.append(
                [self.denormalize_output(gen_img, self.cfg.data.norm.mean, self.cfg.data.norm.std)]
                for gen_img in imgs
            )
        
        return final_gen_imgs, gen_imgs_at_step_t
        
    def on_after_optimizer_step(self, optimizer, optimizer_idx):
        with torch.no_grad():
            for ema_network_params, network_params in zip(self.ema_network.parameters(), self.network.parameters()):
                ema_network_params.data.copy_(0.999 * ema_network_params.data + (1 - 0.999) * network_params.data)
            for ema_buffer, network_buffer in zip(self.ema_network.buffers(), self.network.buffers()):
                ema_buffer.data.copy_(0.999 * ema_buffer.data + (1-0.999) * network_buffer.data)

    def configure_optimizers(self):
        return optim.AdamW(params=self.network.parameters(), lr=self.cfg.optim.lr, weight_decay=self.cfg.optim.w_decay)

# ------------------------------------------------------------------------------
# trainer
if __name__ == "__main__":
    cfg = get_config()
    model = UNetDDPM(cfg)
    data = ImageDataModule(cfg)

    from lightning.pytorch import loggers
    logger = loggers.TensorBoardLogger(save_dir=cfg.experiment.log_dir, name=cfg.experiment.name)

    torch.set_float32_matmul_precision('medium')

    trainer = L.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        num_sanity_val_steps=0,
    )

    trainer.fit(model=model, datamodule=data)
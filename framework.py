import torch
import torch.nn as nn

from adamp import AdamP
from config import config


class MyFrame:
    def __init__(self, net, loss, lr=None, evalmode=False):
        self.device = config.training.device
        self.net = net().to(self.device)

        if torch.cuda.device_count() > 1:
            self.net = torch.nn.DataParallel(self.net)

        self.optimizer = AdamP(
            params=self.net.parameters(),
            lr=config.optimizer.params.lr,
            betas=config.optimizer.params.betas,
            weight_decay=config.optimizer.params.weight_decay
        )
        self.loss = loss()
        self.use_amp = config.training.mixed_precision and self.device.startswith('cuda')
        self.scaler = torch.amp.GradScaler(self.device, enabled=self.use_amp)
        self.accum_steps = config.training.gradient_accumulation_steps
        self.step_count = 0

        base_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.scheduler.params.T_max,
            eta_min=config.scheduler.params.eta_min
        )

        if config.scheduler.warmup_scheduler:
            warmup = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0 / config.scheduler.warmup_multiplier,
                end_factor=1.0,
                total_iters=config.scheduler.warmup_epochs
            )
            self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                self.optimizer,
                schedulers=[warmup, base_scheduler],
                milestones=[config.scheduler.warmup_epochs]
            )
        else:
            self.scheduler = base_scheduler

        if evalmode:
            for layer in self.net.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()

        self.optimizer.zero_grad()

    def set_input(self, img_batch, mask_batch=None, img_id=None):
        self.img = img_batch.to(self.device)
        self.mask = mask_batch.to(self.device) if mask_batch is not None else None
        self.img_id = img_id

    def optimize(self):
        with torch.amp.autocast(self.device, enabled=self.use_amp):
            pred = self.net(self.img)
            loss = self.loss(self.mask, pred)

        self.scaler.scale(loss / self.accum_steps).backward()
        self.step_count += 1

        if self.step_count % self.accum_steps == 0:
            if config.training.clip_value:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.net.parameters(), config.training.clip_value
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()

        return loss.item()

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        state_dict = torch.load(path, map_location=self.device)
        if not isinstance(self.net, torch.nn.DataParallel):
            state_dict = {
                key.replace('module.', '', 1): value
                for key, value in state_dict.items()
            }
        self.net.load_state_dict(state_dict)

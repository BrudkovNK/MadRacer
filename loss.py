import torch
import torch.nn as nn
import torch.nn.functional as F
from config import config

def soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)

def soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))

def soft_open(img):
    return soft_dilate(soft_erode(img))

def soft_skel(img, iter_=10):
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel

class dice_bce_loss(nn.Module):
    def __init__(self, batch=True):
        super().__init__()
        self.batch = batch

    def soft_cldice_coeff(self, y_true, y_pred):
        skelet_true = soft_skel(y_true)
        skelet_pred = soft_skel(y_pred)
        t_sens = (skelet_true * y_pred).sum(dim=(1, 2, 3))/(skelet_true.sum(dim=(1, 2, 3))+ config.loss.params.smooth)
        t_prec = (y_true * skelet_pred).sum(dim=(1, 2, 3))/(skelet_pred.sum(dim=(1, 2, 3))+ config.loss.params.smooth)
        score = (2.0 * t_sens*t_prec + config.loss.params.smooth) / (t_sens+t_prec + config.loss.params.smooth)
        return score.mean()

    def soft_cldice_loss(self, y_true, y_pred):
        return 1.0 - self.soft_cldice_coeff(y_true, y_pred)

    def focal(self, y_true, y_pred, alpha=config.loss.params.focal_alpha, gamma=config.loss.params.focal_gamma, eps=config.loss.params.eps):
        p = torch.clamp(y_pred, eps, 1.0 - eps)
        pos_loss = -alpha * y_true * ((1 - p) ** gamma) * torch.log(p)
        neg_loss = -(1 - alpha) * (1 - y_true) * (p ** gamma) * torch.log(1 - p)
        return (pos_loss + neg_loss).mean()

    def soft_tversky_coeff(self, y_true, y_pred, alpha=config.loss.params.tversky_alpha, beta=config.loss.params.tversky_beta):
        tp = (y_true*y_pred).sum(dim=(1, 2, 3))
        fn = (y_true*(1-y_pred)).sum(dim=(1, 2, 3))
        fp = ((1-y_true)*y_pred).sum(dim=(1, 2, 3))
        score = (tp+config.loss.params.smooth)/(tp+alpha*fp+beta*fn+config.loss.params.smooth)
        return score.mean()

    def soft_tversky_loss(self, y_true, y_pred):
        return 1.0 - self.soft_tversky_coeff(y_true, y_pred)

    def forward(self, y_true, y_pred):
        y_true = y_true.float()
        y_pred = y_pred.float()
        a = self.focal(y_true, y_pred)
        b = self.soft_cldice_loss(y_true, y_pred)
        c = self.soft_tversky_loss(y_true, y_pred)
        return a + 0.4*b + c

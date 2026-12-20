import os
import time

import cv2
import numpy as np
import torch
import torch.utils.data as data

from config import config
from data import ImageFolder
from loss import dice_bce_loss
from networks.dinknet import DinkNet34


def load_model(device):
    net = DinkNet34().to(device)
    state_dict = torch.load(config.paths.path_to_weights, map_location=device)
    state_dict = {
        key.replace('module.', '', 1): value
        for key, value in state_dict.items()
    }
    net.load_state_dict(state_dict)
    net.eval()
    return net


def test(net=None):
    os.makedirs(config.paths.path_to_sumbits, exist_ok=True)
    device = torch.device(config.training.device)
    if net is None:
        net = load_model(device)
    net.eval()

    image_files = [
        name for name in os.listdir(config.paths.path_to_test)
        if name.endswith('_sat.jpg')
    ]
    testlist = [name[:-8] for name in image_files]
    dataset = ImageFolder(testlist, config.paths.path_to_test)

    if config.training.debug:
        dataset = dataset[:config.training.number_of_val_debug_samples]

    data_loader = data.DataLoader(
        dataset,
        batch_size=config.dataloader_params.batch_size,
        shuffle=False,
        num_workers=config.dataloader_params.num_workers
    )

    criterion = dice_bce_loss()
    total_loss = 0.0
    total_iou = 0.0
    img_counter = 15606

    with torch.no_grad():
        for images, targets in data_loader:
            images = images.to(device)
            targets = targets.to(device)
            predictions = net(images)

            total_loss += criterion(targets, predictions).item()
            pred_np = predictions.cpu().numpy()
            target_np = targets.cpu().numpy()
            binary_pred = pred_np > config.training.threshold

            intersection = np.logical_and(binary_pred, target_np).sum(axis=(1, 2, 3))
            union = np.logical_or(binary_pred, target_np).sum(axis=(1, 2, 3))
            batch_iou = (intersection + config.loss.params.smooth) / (
                union + config.loss.params.smooth
            )
            total_iou += float(batch_iou.mean())

            for index in range(len(pred_np)):
                img_counter += 1
                mask = (
                    pred_np[index, 0] > config.training.threshold
                ).astype(np.uint8) * 255
                image = images[index].cpu().numpy().transpose(1, 2, 0)
                image = ((image + 1.6) / 3.2 * 255).clip(0, 255).astype(np.uint8)

                cv2.imwrite(
                    os.path.join(config.paths.path_to_sumbits, f'{img_counter}_mask.png'),
                    mask
                )
                cv2.imwrite(
                    os.path.join(config.paths.path_to_sumbits, f'{img_counter}_sat.png'),
                    image
                )

    average_loss = total_loss / max(len(data_loader), 1)
    average_iou = total_iou / max(len(data_loader), 1)
    print(
        f'test_loss: {average_loss:.6f}\n'
        f'Local time: {time.strftime("%d.%m.%Y %H:%M:%S")}'
    )
    print(f'Average test loss: {average_loss:.6f}')
    print(f'IoU: {average_iou:.6f}')
    print('Finish!')
    return average_loss, average_iou


if __name__ == '__main__':
    test()

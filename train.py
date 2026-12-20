import os
import time
from contextlib import contextmanager

import torch.utils.data as data
from tensorboard import program
from torch.utils.tensorboard import SummaryWriter

from config import config
from data import ImageFolder
from framework import MyFrame
from loss import dice_bce_loss
from networks.dinknet import DinkNet34
from test import test


class DummyWriter:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@contextmanager
def tensorboard_session(enabled=True, port=6006):
    if enabled:
        tensorboard = program.TensorBoard()
        tensorboard.configure(argv=[
            None, '--logdir', config.paths.path_to_log,
            '--port', str(port)
        ])
        print(f'TensorBoard запущен: {tensorboard.launch()}')
        writer_train = SummaryWriter(log_dir=config.paths.path_to_log_train)
        writer_val = SummaryWriter(log_dir=config.paths.path_to_log_val)
    else:
        writer_train = DummyWriter()
        writer_val = DummyWriter()

    try:
        yield writer_train, writer_val
    finally:
        writer_train.close()
        writer_val.close()


def main(writer_train, writer_val):
    os.makedirs('weights', exist_ok=True)

    image_files = [
        name for name in os.listdir(config.paths.path_to_train)
        if name.endswith('_sat.jpg')
    ]
    trainlist = [name[:-8] for name in image_files]

    solver = MyFrame(DinkNet34, dice_bce_loss, config.training.lr)
    if os.path.exists(config.paths.path_to_weights):
        solver.load(config.paths.path_to_weights)
        print(f'Loaded weights from {config.paths.path_to_weights}')

    dataset = ImageFolder(trainlist, config.paths.path_to_train)
    if config.training.debug:
        dataset = dataset[:config.training.number_of_train_debug_samples]

    data_loader = data.DataLoader(
        dataset,
        batch_size=config.dataloader_params.batch_size,
        shuffle=config.dataloader_params.shuffle,
        num_workers=config.dataloader_params.num_workers,
        pin_memory=config.dataloader_params.pin_memory,
        persistent_workers=(
            config.dataloader_params.persistent_workers and
            config.dataloader_params.num_workers > 0
        ),
        drop_last=config.dataloader_params.drop_last
    )

    start_time = time.time()
    no_optim = 0
    best_loss = float('inf')

    for epoch in range(1, config.training.num_epochs + 1):
        solver.net.train()
        train_epoch_loss = 0.0

        for image, mask in data_loader:
            solver.set_input(image, mask)
            train_epoch_loss += solver.optimize()

        val_loss, val_iou = test(solver.net)
        train_epoch_loss /= max(len(data_loader), 1)
        solver.scheduler.step()

        if config.logging.prints:
            print(solver.optimizer.param_groups[0]['lr'])
            print(
                f'********\n'
                f'epoch: {epoch}    time: {int(time.time() - start_time)}\n'
                f'train_loss: {train_epoch_loss:.6f}\n'
                f'val_loss: {val_loss:.6f}\n'
                f'SHAPE: {config.model.shape}\n'
                f'Local time: {time.strftime("%d.%m.%Y %H:%M:%S")}'
            )

        writer_train.add_scalar('Loss', train_epoch_loss, epoch)
        writer_val.add_scalar('Loss', val_loss, epoch)
        writer_val.add_scalar('Metrics/IoU', val_iou, epoch)

        if val_loss >= best_loss:
            no_optim += 1
        else:
            no_optim = 0
            best_loss = val_loss
            if config.training.save_best:
                solver.save(f'weights/{config.general.name}.th')

        if config.training.save_last:
            solver.save(f'weights/{config.general.last_name}.th')

        if no_optim > config.training.early_stopping_epochs:
            print(f'early stop at {epoch} epoch')
            break

    print('Finish!')


if __name__ == '__main__':
    with tensorboard_session(enabled=config.logging.tensor_board) as writers:
        main(*writers)

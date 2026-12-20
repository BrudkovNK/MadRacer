import argparse
from pathlib import Path

import torch

from config import config
from networks.dinknet import DinkNet34


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default=config.paths.path_to_weights)
    parser.add_argument('--output', default='weights/dinknet34.onnx')
    parser.add_argument('--size', type=int, default=512)
    args = parser.parse_args()

    device = torch.device('cpu')
    model = DinkNet34().to(device)
    state_dict = torch.load(args.weights, map_location=device)
    state_dict = {
        key.replace('module.', '', 1): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict)
    model.eval()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, args.size, args.size)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=['image'],
        output_names=['probability'],
        opset_version=17,
        dynamic_axes={
            'image': {0: 'batch'},
            'probability': {0: 'batch'}
        }
    )


if __name__ == '__main__':
    main()

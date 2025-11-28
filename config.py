import argparse

def get_config():
    parser = argparse.ArgumentParser(description="Train SqueezeNet for classification")

    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to dataset with train/ and val/ folders")

    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--save_path", type=str, default="squeezenet_best.pth")

    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()
    return args

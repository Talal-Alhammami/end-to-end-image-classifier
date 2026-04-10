import argparse
import json
import torch

from utils import load_checkpoint, predict, plot_prediction


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict flower name images"
    )

    parser.add_argument("image_path", type=str)
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument(
        "--category_names",
        type=str,
        default="cat_to_name.json",
    )
    parser.add_argument("--gpu", action="store_true")
    
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display image with top-K prediction bar chart"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device(
        "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
    )

    with open(args.category_names, "r") as f:
        cat_to_name = json.load(f)

    model = load_checkpoint(args.checkpoint, device)

    probs, classes = predict(
        args.image_path, model, device, topk=args.top_k
    )

    names = [cat_to_name[c] for c in classes]

    for i in range(len(probs)):
        print(f"{i + 1}: {names[i]} ({probs[i]:.3f})")

    
    if args.plot:
        plot_prediction(args.image_path, probs, names)

if __name__ == "__main__":
    main()
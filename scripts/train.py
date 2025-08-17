import yaml

from model.train import train_main

if __name__ == "__main__":
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    train_main(cfg)

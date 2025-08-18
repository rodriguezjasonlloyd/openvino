from argparse import ArgumentParser

from model.explain import explain

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    explain(args.image)

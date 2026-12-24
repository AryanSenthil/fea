"""``python -m fea.verify.cases`` writes ``verify/targets.yaml`` again from the case modules."""

from . import write_targets_yaml

if __name__ == "__main__":
    write_targets_yaml()

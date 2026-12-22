from pathlib import Path
import yaml


def load_config():

    project_root = Path(__file__).resolve().parent.parent

    config_file = (
        project_root
        / "Config"
        / "config.yaml"
    )

    with open(config_file, "r") as f:
        return yaml.safe_load(f)
"""Install only layer-two holding resources in isolated test projects."""
from shutil import copyfile
from mygi.config import load_settings


def install_holding_resources(project):
    source=load_settings().project
    for name in ('config/holding-surfaces.toml','data/reference/holding-model.json'):
        target=project/name
        target.parent.mkdir(parents=True,exist_ok=True)
        copyfile(source/name,target)

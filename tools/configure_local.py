"""Resolve training paths for this checkout and install saved inference metadata.

Run from the project root before preprocessing. Model/data/adapter files are local.
"""
import argparse
import json
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = '/data/vlm/jlk/Homework/2026_2027/AI/'
PATH_KEYS = ('adapter_name_or_path', 'dataset_dir', 'tokenized_path', 'output_dir')


def local_path(value):
    if value.startswith(LEGACY_ROOT):
        value = value[len(LEGACY_ROOT):]
    p = Path(value).expanduser()
    return str((ROOT / p).resolve()) if not p.is_absolute() else str(p.resolve())


def configure(model):
    paths = []
    for path in sorted((ROOT / 'configs/sft').glob('*.yaml')):
        config = yaml.safe_load(path.read_text())
        previous_model = config['model_name_or_path']
        config['model_name_or_path'] = (local_path('models/Qwen3-VL-8B-Instruct')
            if 'Qwen3-VL-8B-Instruct' in previous_model else str(model))
        for key in PATH_KEYS:
            if config.get(key):
                config[key] = local_path(config[key])
        path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        paths.append(str(path.relative_to(ROOT)))
    installed = []
    for artifact in sorted((ROOT / 'artifacts/inference').glob('*.json')):
        record = json.loads(artifact.read_text())
        destination = (ROOT / record['destination']).resolve()
        if not destination.is_relative_to(ROOT / 'outputs'):
            raise ValueError('Inference configuration must stay inside outputs/')
        expected = record['config']
        if destination.exists():
            actual = json.loads(destination.read_text())
            if any(actual.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Existing inference configuration differs: {destination}')
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(expected, ensure_ascii=False, indent=2) + '\n')
        installed.append(record['destination'])
    print(json.dumps({'model':str(model),'configured_yaml':paths,
                      'inference_metadata':installed}, ensure_ascii=False, indent=2))
    print('For inference in this shell, export OMNI_MODEL_PATH to the model directory above.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=os.environ.get('OMNI_MODEL_PATH', 'models/Qwen2.5-Omni-7B'))
    a = p.parse_args()
    configure(Path(local_path(a.model)))


if __name__ == '__main__':
    main()

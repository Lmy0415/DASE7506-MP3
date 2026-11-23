"""Run the exported agent on a clean Linux host with local model files."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    args = parser.parse_args()
    release = Path(__file__).resolve().parent
    package = args.package.resolve()
    output = args.output.resolve()
    if output == release / 'outputs':
        parser.error('Choose a fresh directory for reproduced results.')
    output.mkdir(parents=True, exist_ok=False)
    assert (package / 'mp3_sql/predict.py').is_file()
    adapter = args.adapter.resolve()
    assert {file.name for file in adapter.iterdir()} == {'adapter_model.safetensors', 'adapter_config.json'}
    import json
    expected = json.loads((release / 'identity.json').read_text())['adapter_sha256']
    with (adapter / 'adapter_model.safetensors').open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected
    source = release / 'submission'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (package, source))),
               MP3_BASE_MODEL=str(args.base.resolve()), MP3_ADAPTER_DIR=str(adapter),
               MP3_DEVICE='cpu', MP3_DYNAMIC_INT8='0', MP3_MODEL_FLAVOR='',
               HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
               MP3_MODEL_LOG=str(output / 'generations.jsonl'),
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    prediction = output / (args.split + '.json')
    common = ['--split', args.split, '--workers', '1']
    subprocess.run([sys.executable, '-m', 'mp3_sql.predict', *common, '--method',
                    str(source / 'submission.py'), '--checkpoint', str(release / 'config.json'),
                    '--output', str(prediction)], cwd=package, env=env, check=True, timeout=7200)
    subprocess.run([sys.executable, '-m', 'mp3_sql.score', *common, '--predictions', str(prediction),
                    '--output', str(output / (args.split + '-score.json'))],
                   cwd=package, env=env, check=True, timeout=180)


if __name__ == '__main__':
    main()

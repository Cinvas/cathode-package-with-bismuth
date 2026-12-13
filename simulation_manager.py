"""Run one original hollow-cathode model and archive one iteration."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def find_models():
    return {p.name.split('__')[0]: p for parent in (BASE, BASE / 'models')
            if parent.is_dir() for p in sorted(parent.iterdir())
            if p.is_dir() and (p / 'run.py').is_file() and (p / 'inputs.py').is_file()}


def run_iteration(name, model, case):
    if not case or Path(case).name != case or case in ('.', '..'):
        raise ValueError('Case must be a single folder name.')
    archive = BASE / 'results' / name / case
    archive.mkdir(parents=True, exist_ok=True)
    i = 1
    while True:
        dst = archive / f'iteration_{i:03d}'
        try:
            dst.mkdir()
            break
        except FileExistsError:
            i += 1
    shutil.copy2(model / 'inputs.py', dst / 'inputs.py')
    status = {'model': name, 'case': case, 'iteration': i, 'status': 'running'}
    save_json(dst / 'status.json', status)
    try:
        # Isolate output: original run.py always writes into its own results folder.
        with tempfile.TemporaryDirectory(prefix='cathode_') as temp:
            work = Path(temp) / 'model'
            shutil.copytree(model, work, ignore=shutil.ignore_patterns('results', '__pycache__', '.venv', '.git'))
            with (dst / 'run.log').open('w', encoding='utf-8') as log:
                proc = subprocess.run([sys.executable, 'run.py'], cwd=work,
                                      stdout=log, stderr=subprocess.STDOUT)
            if (work / 'results').is_dir():
                shutil.copytree(work / 'results', dst, dirs_exist_ok=True)
            status['returncode'] = proc.returncode
        print((dst / 'run.log').read_text(encoding='utf-8'))
        data = json.loads((dst / 'results.json').read_text(encoding='utf-8'))
        save_json(dst / 'inputs_0d.json', data['requested_inputs'])
        save_json(dst / 'resolved_inputs_0d.json', data['inputs'])
        if proc.returncode != 0 or not data.get('converged') or len(data.get('roots', [])) != 1:
            raise RuntimeError('No unique converged solution; thermal inputs not generated.')
        surfaces = {s['surface']: s for s in data['roots'][0]['surfaces']}
        mapping = {'emitter_bombardment_P': 'insert',
                   'orifice_plate_bombardment_P': 'plate',
                   'orifice_lateral_bombardment_P': 'orifice'}
        powers = {key: surfaces[s]['gross_kinetic_W'] for key, s in mapping.items()}
        if not all(math.isfinite(v) and v >= 0 for v in powers.values()):
            raise ValueError('Invalid surface power.')
        save_json(dst / 'inputs_2d.json', {'model': name, 'iteration': i,
                   'unit': 'W', 'heat_mode': 'gross_kinetic_not_validated_net_heat',
                   **powers})
        status['status'] = 'awaiting_thermal_results'
    except Exception as exc:
        status.update(status='failed', error=str(exc))
        raise
    finally:
        save_json(dst / 'status.json', status)
        print(f'Archived: {dst}')


def main():
    models = find_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=sorted(models))
    parser.add_argument('--case', default='case_001')
    args = parser.parse_args()
    if not models:
        parser.error('No model folders containing run.py and inputs.py found.')
    name = args.model
    if name is None:
        names = sorted(models)
        for i, n in enumerate(names, 1):
            print(f'{i}. {n}')
        try:
            idx = int(input('Select model: '))
            if not 1 <= idx <= len(names):
                raise ValueError()
            name = names[idx - 1]
        except ValueError:
            parser.error('Invalid model selection.')
    run_iteration(name, models[name], args.case)


if __name__ == '__main__':
    main()

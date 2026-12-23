"""Reproduce paired observation-omission sensitivity from the frozen score cache."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile

R = Path(__file__).resolve().parents[1]
DATA = R / 'validation/NPJ_PAIRED_LOCO_VALIDATION'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', type=Path, help='Full paired LOCO reproducibility ZIP')
    parser.add_argument('--check-only', action='store_true', help='Verify inputs without calculating outputs')
    parser.add_argument('--baseline-only', action='store_true', help='Verify the original benchmark only')
    args = parser.parse_args()
    manifest = json.loads((R / 'configs/paired_loco_inputs.json').read_text())
    if args.install:
        with zipfile.ZipFile(args.install) as archive:
            for row in manifest['files']:
                payload = archive.read(manifest['archive_prefix'] + '/' + row['path'])
                if hashlib.sha256(payload).hexdigest() != row['sha256']:
                    raise SystemExit('Archive input checksum mismatch: ' + row['path'])
                destination = (DATA / row['path']).resolve()
                if not destination.is_relative_to(DATA.resolve()):
                    raise SystemExit('Input path lies outside the validation directory')
                if destination.exists():
                    if hashlib.sha256(destination.read_bytes()).hexdigest() != row['sha256']:
                        raise SystemExit('Existing input differs; preserved without replacement: ' + row['path'])
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(payload)
    missing = []
    for row in manifest['files']:
        path = DATA / row['path']
        if not path.is_file():
            missing.append(row['path'])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise SystemExit('Input checksum mismatch: ' + row['path'])
    if missing:
        raise SystemExit('Missing paired LOCO inputs. Use --install with the full reproducibility ZIP.\n' + '\n'.join(missing))
    import numpy as np
    scores = np.load(DATA / '01_input_inventory/frozen_measured_priorities.npz')
    assert scores['scores'].shape == (5000, 20, 9)
    assert np.array_equal(scores['draw_ids'], np.arange(5000))
    assert np.array_equal(scores['sampling_seed'], np.repeat([11, 23, 42, 71, 101], 1000))
    assert len(set(scores['record_ids'].tolist())) == 9
    print('Verified 21 frozen input files, 5000 paired draws, 20 methods and nine unique compositions.', flush=True)
    if args.check_only:
        return
    for folder in [
        '00_audit', '02_baseline_reproduction', '03_primary_nine_compositions',
        '04_y_free_sensitivity', '05_new_experimental_series', '06_paired_comparisons',
        '07_rank_stability', '08_correlation_sensitivity', '09_source_sensitivity',
        '10_figures', '11_tables', '12_overleaf', '14_reports', '15_tests',
    ]:
        (DATA / folder).mkdir(exist_ok=True)
    names = ['verify_baseline.py', 'verify_manuscript_table.py']
    if not args.baseline_only:
        names += [
            'run_analysis.py', 'summarize_results.py', 'additional_diagnostics.py',
            'validate_results.py', 'make_tables_figures.py', 'verify_bundled_references.py',
        ]
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for name in names:
        subprocess.run([sys.executable, str(DATA / '13_scripts' / name)], cwd=DATA, env=env, check=True)
    print('Paired LOCO outputs: validation/NPJ_PAIRED_LOCO_VALIDATION/', flush=True)


if __name__ == '__main__':
    main()

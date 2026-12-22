"""Check GPU availability once and launch the configured training at most once."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
BOOT_ID = Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def save(path, value):
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def process_identity(pid):
    try:
        # Fields after the parenthesized command begin at field 3; starttime is 22.
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'pid': pid, 'start_ticks': fields[19], 'boot_id': BOOT_ID}
    except FileNotFoundError:
        return None


def is_alive(identity):
    current = process_identity(identity['pid'])
    return current is not None and all(current[k] == identity[k] for k in current)


def gpu_snapshot(config):
    def query(arguments):
        return subprocess.check_output(['nvidia-smi', *arguments], text=True, timeout=15)

    row, = csv.reader(query([
        '--id=' + config['gpu_uuid'],
        '--query-gpu=uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ]).splitlines())
    processes = []
    for process in csv.reader(query([
        '--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
        '--format=csv,noheader,nounits',
    ]).splitlines()):
        if process and process[0].strip() == config['gpu_uuid']:
            processes.append({'pid': int(process[1]), 'name': process[2].strip(),
                              'memory_mib': process[3].strip()})
    snapshot = {'uuid': row[0].strip(), 'memory_mib': int(row[1]),
                'utilization_percent': int(row[2]), 'compute_processes': processes}
    blocker = config.get('wait_for_process')
    snapshot['existing_queue_alive'] = bool(blocker and is_alive(blocker))
    snapshot['idle'] = (not processes and not snapshot['existing_queue_alive']
                        and snapshot['memory_mib'] <= config['max_idle_memory_mib']
                        and snapshot['utilization_percent'] <= config['max_idle_utilization_percent'])
    return snapshot


def training_command(config):
    command = [config['python'], '-u', '-m', 'ihc_yolo.train',
               '--data', str(project_path(config['data'])),
               '--output', str(project_path(config['output'])),
               '--weights', str(project_path(config['weights']))]
    for key in ('epochs', 'train_limit', 'val_limit', 'test_limit', 'image_size',
                'workers', 'max_det', 'mask_ratio', 'memory_fraction', 'seed'):
        command.extend(['--' + key.replace('_', '-'), str(config[key])])
    if config['precision'] != 'fp32':
        raise ValueError('This run requires FP32 because the pilot overflowed in FP16')
    return command + ['--no-amp']


def preflight(config):
    output = project_path(config['output'])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to reuse nonempty training output: {output}')
    for path in (Path(config['python']), project_path(config['weights'])):
        if not path.is_file():
            raise FileNotFoundError(path)
    with (project_path(config['data']) / 'metadata/cell_manifest.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    counts = dict(Counter(row['split'] for row in rows))
    if counts != config['expected_samples']:
        raise ValueError(f'Dataset size changed: {counts}')
    groups = {split: {r['group_id'] for r in rows if r['split'] == split} for split in counts}
    if any(groups[a] & groups[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise ValueError('Dataset groups cross train/val/test splits')


def check(config, config_path, queue):
    status_path = queue / 'status.json'
    state = json.loads(status_path.read_text()) if status_path.exists() else {
        'name': config['name'], 'status': 'waiting', 'created_at': timestamp(),
        'config': str(config_path), 'command': training_command(config),
        'expected_samples': config['expected_samples'],
    }
    # Failed or interrupted runs require review instead of automatically overwriting them.
    if state['status'] in ('completed', 'failed', 'interrupted', 'cancelled'):
        return state
    if state['status'] in ('launching', 'running'):
        identity = state.get('runner')
        if identity and not is_alive(identity):
            state.update(status='interrupted', error='Training supervisor exited; inspect train.log',
                         updated_at=timestamp())
            save(status_path, state)
        return state
    try:
        snapshot = gpu_snapshot(config)
    except Exception as exc:
        state.update(status='waiting', idle_since=None, last_check_error=str(exc), updated_at=timestamp())
        save(status_path, state)
        return state
    state.pop('last_check_error', None)
    now = time.time()
    previous_check = state.get('checked_at_unix', 0)
    # Allow the configured schedule interval before treating observations as stale.
    max_check_gap = max(300, config.get('check_interval_seconds', 120) * 1.5)
    if not snapshot['idle'] or now - previous_check > max_check_gap or state.get('idle_boot_id') != BOOT_ID:
        state['idle_since'] = None
    if snapshot['idle'] and state.get('idle_since') is None:
        state['idle_since'] = now
    state.update(gpu=snapshot, checked_at_unix=now, idle_boot_id=BOOT_ID, updated_at=timestamp())
    confirmed = snapshot['idle'] and now - state['idle_since'] >= config['idle_confirmation_seconds']
    if not confirmed:
        save(status_path, state)
        return state
    try:
        preflight(config)
        # Record the exact configuration independently of later edits.
        snapshot_path = queue / 'launch_config.json'
        save(snapshot_path, config)
        state.update(status='launching', launched_at=timestamp())
        with (queue / 'supervisor.log').open('a') as log:
            runner = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                       '--config', str(snapshot_path), '--worker'],
                                      cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        state['runner'] = process_identity(runner.pid)
    except Exception:
        state.update(status='failed', error=traceback.format_exc())
    save(status_path, state)
    return state


def worker(config, queue):
    status_path = queue / 'status.json'
    with (queue / 'check.lock').open('a') as lock:
        # The launch check holds this lock until its runner PID has been saved.
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(status_path.read_text())
        if state['status'] != 'launching' or state.get('runner') != process_identity(os.getpid()):
            raise RuntimeError('Unexpected supervisor; refusing duplicate launch')
        try:
            snapshot = gpu_snapshot(config)
            state['gpu'] = snapshot
            if not snapshot['idle']:
                state.update(status='waiting', idle_since=None, updated_at=timestamp())
                save(status_path, state)
                return
            preflight(config)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=config['gpu_uuid'],
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
            env['PYTHONPATH'] = str(PROJECT) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            with (queue / 'train.log').open('a') as log:
                training = subprocess.Popen(training_command(config), cwd=PROJECT, env=env,
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            state.update(status='running', training=process_identity(training.pid),
                         started_at=timestamp(), updated_at=timestamp())
            save(status_path, state)
        except Exception:
            state.update(status='failed', error=traceback.format_exc(), updated_at=timestamp())
            save(status_path, state)
            raise
    return_code = training.wait()
    result_path = project_path(config['output']) / 'result.json'
    state.update(status='completed' if return_code == 0 and result_path.is_file() else 'failed',
                 return_code=return_code, finished_at=timestamp(), updated_at=timestamp())
    if state['status'] == 'failed':
        state['error'] = 'Training or evaluation did not complete; inspect train.log before restarting'
    save(status_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    queue = project_path(config['queue_dir'])
    queue.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(config, queue)
        return
    with (queue / 'check.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = check(config, config_path, queue)
    print(json.dumps(state, ensure_ascii=False))


if __name__ == '__main__':
    main()

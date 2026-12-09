#!/usr/bin/env python3
"""Offline build, correctness, crash recovery and wait4 performance evidence."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable or shutil.which('python3') or str(Path(sys.base_prefix) / 'bin' / 'python3')
SEED = 742109
CLI = [PYTHON, '-B', '-m', 'indexed_color_profiles']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False) + '\n')


def subprocess_record(command, cwd, log, timeout=30):
    try:
        proc = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              input=b'', timeout=timeout)
    except subprocess.TimeoutExpired as error:
        log.append({'command': command, 'exit': 'timeout', 'stdout': (error.stdout or b'').decode(errors='replace'),
                    'stderr': (error.stderr or b'').decode(errors='replace')})
        raise
    log.append({'command': command, 'exit': proc.returncode, 'stdout': proc.stdout.decode(errors='replace'),
                'stderr': proc.stderr.decode(errors='replace')})
    if proc.returncode:
        raise RuntimeError(f'command failed: {command}')
    return proc.stdout.decode()


def kill_tests(base, log):
    from test_profiles import GOLD, TAGS
    from oracle import raw, le, evaluate, read_pack

    folder = base / 'crash'
    folder.mkdir()
    rawfile, packfile, samplefile = [folder / name for name in ('raw', 'pack', 'sample')]
    rgb = (1, 0, 65535)
    rawfile.write_bytes(raw(TAGS))
    packfile.write_bytes(GOLD)
    samplefile.write_bytes(b''.join(le(x, 2) for x in rgb))
    for mode, args, expected in (
        ('encode', [rawfile], GOLD), ('decode', [packfile], raw(TAGS)),
        ('apply', [packfile, 'p', samplefile], b''.join(le(x, 2) for x in evaluate(TAGS, 'p', rgb))),
    ):
        dest = folder / f'{mode}.out'
        old = b'untouched\x00previous\xff' + mode.encode()
        dest.write_bytes(old)
        command = CLI + [mode, *map(str, args), '-o', str(dest)]
        ready_r, ready_w = os.pipe()
        go_r, go_w = os.pipe()
        contender = None
        try:
            env = {**os.environ, 'ICP_TEST_BARRIER': f'{ready_w},{go_r}'}
            with subprocess.Popen(command, cwd=base, env=env, pass_fds=(ready_w, go_r),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as writer:
                try:
                    if not select.select([ready_r], [], [], 6)[0] or os.read(ready_r, 1) != b'!':
                        raise RuntimeError(f'{mode} did not reach publication barrier')
                    contender = subprocess.run(command, cwd=base, input=b'', capture_output=True, timeout=3)
                    log.append({'command': command, 'case': 'contender', 'exit': contender.returncode,
                                'stdout': contender.stdout.decode(), 'stderr': contender.stderr.decode()})
                    assert contender.returncode == 1 and contender.stderr == b'target-busy output\n'
                    assert dest.read_bytes() == old
                finally:
                    writer.kill()
                    stdout, stderr = writer.communicate(timeout=5)
                    log.append({'command': command, 'case': 'pre-replace SIGKILL', 'pid': writer.pid,
                                'exit': writer.returncode, 'stdout': stdout.decode(), 'stderr': stderr.decode()})
                assert writer.returncode == -signal.SIGKILL and dest.read_bytes() == old
            subprocess_record(command, base, log)
            assert dest.read_bytes() == expected
            if mode == 'encode':
                assert read_pack(dest.read_bytes()) == TAGS
            assert not list(folder.glob('*.part'))
        finally:
            for fd in (ready_r, ready_w, go_r, go_w):
                os.close(fd)


def scenario(worker, case):
    from oracle import raw, le

    rng = random.Random(SEED + 1009 * worker + 53 * case)
    matrix = (65536, -16384, 8192, 16384, 49152, 0, 0, 8192, 57344)
    points = [(0, 0)]
    x = y = 0
    for i in range(1, 257):
        x = 65535 if i == 256 else x + (256 if case == 0 else rng.randrange(64, 350))
        y += 173 if case == 0 else (0 if i % 3 == 0 else rng.randrange(1, 230))
        points.append((x, y))
    curves = (2, 'c', 'c', 'c')
    tags = {'c': (2, tuple(points)), 'm': (1, matrix)}
    tags.update({f'unused-{i:02}': (1, matrix) for i in range(16)})
    operations = ((1, 'm'), curves) if case == 0 else (curves,)
    if case == 2:
        tags.update(mid=(3, ((3, 'leaf'), (1, 'm'))), leaf=(3, (curves,)))
        operations = ((3, 'mid'), (3, 'leaf'), (3, 'mid'), (1, 'm'))
    tags['root'] = 3, operations
    samples = [(0, 0, 0), (65535, 65535, 65535), (0, 65535, 1), (65535, 1, 0)]
    samples.extend(tuple(rng.randrange(65536) for _ in range(3)) for _ in range(2048 - len(samples)))
    return raw(tags), b''.join(le(x, 2) for rgb in samples for x in rgb), tags, samples


def workload_round(folder):
    from oracle import evaluate, le, read_pack
    from indexed_color_profiles.cli import execute, parser

    deadline = time.monotonic() + 90
    prepared = []
    inputs = []
    for worker in range(2):
        cases = []
        for case in range(3):
            path = folder / f'w{worker}' / str(case)
            path.mkdir(parents=True)
            source, samples, tags, values = scenario(worker, case)
            (path / 'raw').write_bytes(source)
            (path / 'samples').write_bytes(samples)
            expected = b''.join(le(x, 2) for value in values for x in evaluate(tags, 'root', value))
            inputs.append({'worker': worker, 'case': case, 'raw_sha256': digest(source),
                           'sample_sha256': digest(samples), 'raw_bytes': len(source), 'sample_bytes': len(samples)})
            cli_parser = parser()
            rawfile, packfile, samplefile, result = map(str, (path / 'raw', path / 'pack', path / 'samples', path / 'result'))
            commands = [cli_parser.parse_args(args) for args in (
                ['encode', rawfile, '-o', packfile], ['tag', packfile, 'root'],
                ['apply', packfile, 'root', samplefile, '-o', result])]
            cases.append((path, commands, tags, expected))
        prepared.append(cases)

    gate_r, gate_w = os.pipe()
    ready_r, ready_w = os.pipe()
    pids = {}
    try:
        for worker, cases in enumerate(prepared):
            pid = os.fork()
            if pid == 0:
                os.close(gate_w)
                os.close(ready_r)
                out = folder / f'worker-{worker}.json'
                try:
                    os.write(ready_w, b'!')
                    os.close(ready_w)
                    if os.read(gate_r, 1) != b'+':
                        raise RuntimeError('missing workload release')
                    os.close(gate_r)
                    results = [[execute(command) for command in commands] for _, commands, _, _ in cases]
                    finished = time.monotonic_ns()
                    dump(out, {'finished': finished, 'results': results})
                except BaseException:
                    dump(out, {'stderr': traceback.format_exc()})
                    os._exit(1)
                os._exit(0)
            pids[pid] = worker
        released = 0
        while released < 2:
            if not select.select([ready_r], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError('worker readiness')
            released += len(os.read(ready_r, 2 - released))
        start = time.monotonic_ns()
        os.write(gate_w, b'++')
        collected = []
        while pids:
            if time.monotonic() > deadline:
                raise TimeoutError('workload round')
            for child in list(pids):
                pid, status, usage = os.wait4(child, os.WNOHANG)
                if not pid:
                    continue
                worker = pids.pop(pid)
                result = json.loads((folder / f'worker-{worker}.json').read_text())
                if os.waitstatus_to_exitcode(status) != 0:
                    raise RuntimeError(result)
                system = platform.system()
                if system not in ('Linux', 'Darwin'):
                    raise RuntimeError('unknown wait4 RSS units')
                rss = usage.ru_maxrss / (1024 if system == 'Darwin' else 1)
                if not math.isfinite(rss) or rss <= 0:
                    raise RuntimeError('missing wait4 RSS')
                collected.append({'pid': pid, 'worker': worker, 'rss_kib': rss, 'exit': 0, **result})
            if pids:
                time.sleep(0.005)
    finally:
        for fd in (gate_r, gate_w, ready_r, ready_w):
            os.close(fd)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in pids:
            os.wait4(pid, 0)

    if time.monotonic() >= deadline:
        raise TimeoutError('workload round')
    elapsed = (max(x['finished'] for x in collected) - start) / 1e9
    if elapsed <= 0:
        raise RuntimeError('invalid duration')
    for worker in collected:
        for (path, _, tags, expected), (encoded, selected, applied) in zip(prepared[worker['worker']], worker['results']):
            assert read_pack((path / 'pack').read_bytes()) == tags
            assert encoded['scope'] == 'full' and encoded['tags'] == len(tags)
            assert selected['name'] == 'root' and selected['scope'] == 'closure' and selected['tags'] < len(tags)
            assert (selected['type'], tuple(tuple(op) for op in selected['data'])) == tags['root']
            assert applied['samples'] == 2048 and applied['sha256'] == digest(expected)
            assert (path / 'result').read_bytes() == expected
    if time.monotonic() >= deadline:
        raise TimeoutError('round acceptance')
    return {'duration_seconds': elapsed, 'throughput': 6 / elapsed, 'workers': collected}, inputs


def environment():
    limits = {}
    for key, path in [('cpu', 'cpu.max'), ('memory', 'memory.max'), ('pids', 'pids.max')]:
        file = Path('/sys/fs/cgroup') / path
        limits[key] = file.read_text().strip() if file.is_file() else 'unknown'
    return {'machine': platform.node(), 'architecture': platform.machine(), 'execution_platform': platform.platform(),
            'host_platform': os.environ.get('ICP_HOST_PLATFORM', 'unknown'), 'python': platform.python_version(),
            'image': os.environ.get('ICP_IMAGE', 'unknown'), 'image_digest': os.environ.get('ICP_IMAGE_DIGEST', 'unknown'),
            'network_disabled': os.environ.get('CODEX_SANDBOX_NETWORK_DISABLED', 'unknown'), 'cgroup': limits}


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--report-dir', type=Path)
    options = args.parse_args()
    artifact_dir = options.report_dir or Path(tempfile.mkdtemp(prefix='icp-baseline-report-'))
    artifact_dir = artifact_dir.resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log, rounds = [], []
    evidence = {'command': ['python3', '-B', 'tools/verify_baseline.py'], 'argv': sys.argv,
                'environment': environment(), 'logs': log, 'rounds': rounds}
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('600-second baseline deadline')))
    signal.alarm(600)
    try:
        if not __debug__:
            raise RuntimeError('baseline requires enabled assertions')
        imported = subprocess_record([PYTHON, '-B', '-c', 'import indexed_color_profiles as p; print(p.__file__)'], ROOT, log)
        assert Path(imported.strip()).resolve().is_relative_to(ROOT)
        with tempfile.TemporaryDirectory(prefix='icp-baseline-') as temp:
            base = Path(temp) / 'workspace'
            base.mkdir()
            for name in ('indexed_color_profiles', 'tests', 'tools'):
                shutil.copytree(ROOT / name, base / name, ignore=shutil.ignore_patterns('__pycache__'))
            script = ('import compileall,sys; sys.exit(not compileall.compile_dir("indexed_color_profiles",quiet=1) '
                      'or not compileall.compile_dir("tests",quiet=1) or not compileall.compile_dir("tools",quiet=1))')
            subprocess_record([PYTHON, '-B', '-c', script], base, log)
            subprocess_record([PYTHON, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'], base, log)
            os.chdir(base)
            sys.path[:0] = [str(base), str(base / 'tests')]
            sys.dont_write_bytecode = True
            import indexed_color_profiles
            assert Path(indexed_color_profiles.__file__).resolve().is_relative_to(base)
            kill_tests(base, log)
            frozen = None
            for index in range(4):
                measured, inputs = workload_round(Path(temp) / f'round-{index}')
                if frozen is None:
                    frozen = inputs
                assert inputs == frozen
                rounds.append({'warmup': index == 0, **measured})
            os.chdir(ROOT)
        measurements = [
            {'name': 'throughput', 'value': statistics.median(x['throughput'] for x in rounds[1:]), 'unit': 'packs/s'},
            {'name': 'peak_rss', 'value': max(y['rss_kib'] for x in rounds[1:] for y in x['workers']), 'unit': 'KiB'},
        ]
        assert all(math.isfinite(x['value']) and x['value'] > 0 for x in measurements)
        report = {**evidence, 'kind': 'systems-baseline-v1', 'exit': 0,
                  'workload': {'records': 6, 'concurrency': 2, 'warmup': 1, 'repetitions': 3, 'seed': SEED,
                               'samples_per_pack': 2048, 'inputs': frozen,
                               'input_sha256': digest(json.dumps(frozen, sort_keys=True).encode())},
                  'checks': [{'name': name, 'passed': True} for name in (
                      'isolated standard library build and full unit suite',
                      'two concurrent production workers with independent packet and sample verification',
                      'malformed input rejection and session reset',
                      'SIGKILL before publication preserves existing output for encode decode and apply',
                      'fresh processes recover and publish independently checked bytes')],
                  'measurements': measurements,
                  'rss_scope': 'wait4 ru_maxrss maximum of six measured workload PIDs, KiB, excludes warmup and controller'}
        dump(artifact_dir / 'baseline.json', report)
        (artifact_dir / 'baseline.sha256').write_text(digest((artifact_dir / 'baseline.json').read_bytes()) + '\n')
        print(json.dumps(report, ensure_ascii=True, sort_keys=True, allow_nan=False))
        return 0
    except Exception:
        evidence.update(exit=1, stderr=traceback.format_exc())
        dump(artifact_dir / 'failure.json', evidence)
        print(json.dumps(evidence, ensure_ascii=True), file=sys.stderr)
        return 1
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    raise SystemExit(main())

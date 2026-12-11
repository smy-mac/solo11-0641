import io
import json
import os
import pathlib
import random
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest

from indexed_color_profiles import IndexedProfile, ProfileError, Session, Tag, run_session
from indexed_color_profiles.core import evaluate
from indexed_color_profiles.update import (build_pack, compress_points, load_pack, merge_tags,
                                           publish_update)
from oracle import container, raw, read_pack

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYTHON = sys.executable or shutil.which('python3') or os.path.join(sys.base_prefix, 'bin', 'python3')
CLI = [PYTHON, '-B', '-m', 'indexed_color_profiles']
STAGING_LIMIT = 2468
FIXED = [(0, 32768, 65535), (32768, 32768, 32768), (65407, 65408, 65409)]


def fixture_points(step):
    return tuple((64 * i if i < 1023 else 65535, step * i) for i in range(1024))


def service_tags(config):
    tags = {}
    for index in range(64):
        step = 0 if config == 2 and index == 0 else (1 if index <= 1 else index)
        tags[f'c{index:02}'] = (2, fixture_points(step))
    tags['h'] = (3, ((2, 'c00', 'c01', 'c02'),))
    tags['h0'] = (3, tuple((2, f'c{3 * k:02}', f'c{3 * k + 1:02}', f'c{3 * k + 2:02}')
                           for k in range(11)))
    tags['h1'] = (3, tuple((2, f'c{33 + 3 * k:02}', f'c{34 + 3 * k:02}', f'c{35 + 3 * k:02}')
                           for k in range(10)) + ((2, 'c63', 'c63', 'c63'),))
    tags['keep'] = (3, ((3, 'h'), (3, 'h0'), (3, 'h1')))
    tags['update'] = (3, ((3, 'h'),))
    return tags


def donor_tags():
    return {'c00': (2, fixture_points(64)),
            'h': (3, ((2, 'c00', 'c00', 'c00'),)),
            'update': (3, ((3, 'h'),))}


def encode(tags, width=7):
    output = io.BytesIO()
    session = Session('encode', write=output.write)
    data = raw(tags)
    for offset in range(0, len(data), width):
        session.feed(data[offset:offset + width])
    session.finish()
    return output.getvalue()


def make_samples():
    rng = random.Random(742109)
    values = list(FIXED)
    values.extend(tuple(rng.randrange(65536) for _ in range(3)) for _ in range(4096))
    return values


SAMPLES = make_samples()


def sample_stream(values):
    return b''.join(channel.to_bytes(2, 'little') for rgb in values for channel in rgb)


def cli(*args, cwd=None, env_extra=None):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    if env_extra:
        env.update(env_extra)
    return subprocess.run(CLI + list(args), capture_output=True, timeout=60, cwd=cwd, env=env)


def curve_value(points, x):
    return evaluate([(2, ['c', 'c', 'c'])], {'c': Tag(2, tuple(points), 0)}, (x, x, x))[0]


class CompressTests(unittest.TestCase):
    def assert_identical(self, points):
        points = tuple(points)
        compressed = compress_points(points)
        self.assertEqual(compress_points(compressed), compressed)
        for x in range(65536):
            self.assertEqual(curve_value(points, x), curve_value(compressed, x))

    def test_fixture_curves(self):
        for step in (0, 1, 2, 31, 63, 64):
            with self.subTest(step=step):
                self.assert_identical(fixture_points(step))

    def test_flat_and_rounding_critical(self):
        cases = [((0, 0), (100, 0), (200, 1), (300, 1), (400, 2), (65535, 2)),
                 ((0, 5), (100, 5), (200, 5), (65535, 7)),
                 ((0, 0), (2, 1), (4, 2), (65535, 65535)),
                 ((0, 0), (6, 3), (65535, 65535)),
                 ((0, 0), (32768, 0), (65535, 65535)),
                 ((0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (65535, 2)),
                 ((0, 0), (64, 1), (192, 3), (256, 4), (65535, 4)),
                 ((0, 1), (65535, 1))]
        for points in cases:
            with self.subTest(points=points):
                self.assert_identical(points)


class MergeTests(unittest.TestCase):
    def load(self, data):
        tags, _ = load_pack(io.BytesIO(data), 'pack')
        return tags

    def test_fixture_merge_structure(self):
        for config, c00 in ((1, ((0, 0), (65408, 1022), (65535, 1023))),
                            (2, ((0, 0), (65535, 0)))):
            with self.subTest(config=config):
                merged = merge_tags(self.load(encode(service_tags(config))),
                                    self.load(encode(donor_tags())), 'update')
                self.assertEqual(set(merged), {'a', 'h', 'h0', 'h1', 'keep', 'update'} |
                                 {f'c{i:02}' for i in range(64)})
                self.assertEqual(merged['update'], (3, ((2, 'a', 'a', 'a'),)))
                self.assertEqual(merged['a'], (2, ((0, 0), (65408, 65408), (65535, 65472))))
                self.assertEqual(merged['c00'], (2, c00))
                self.assertEqual(merged['c17'], (2, ((0, 0), (65408, 17 * 1022), (65535, 17 * 1023))))
                self.assertEqual(merged['keep'], (3, ((3, 'h'), (3, 'h0'), (3, 'h1'))))
                read_pack(build_pack(merged))

    def test_caller_of_selected_keeps_old_pipeline(self):
        service = {'c': (2, ((0, 0), (65535, 1))),
                   'update': (3, ((2, 'c', 'c', 'c'),)),
                   'keep2': (3, ((3, 'update'), (3, 'update')))}
        donor = {'d': (2, ((0, 0), (65535, 65535))),
                 'update': (3, ((2, 'd', 'd', 'd'),))}
        merged = merge_tags(self.load(encode(service)), self.load(encode(donor)), 'update')
        self.assertEqual(set(merged), {'a', 'c', 'd', 'keep2', 'update'})
        self.assertEqual(merged['update'], (3, ((2, 'd', 'd', 'd'),)))
        self.assertEqual(merged['a'], (3, ((2, 'c', 'c', 'c'),)))
        self.assertEqual(merged['keep2'], (3, ((3, 'a'), (3, 'a'))))
        profile = IndexedProfile(io.BytesIO(build_pack(merged)))
        # Old curve maps 40000 -> 1 -> 0 across the two calls; donor curve is identity.
        self.assertEqual(profile.evaluate('keep2', (40000, 40000, 40000)), (0, 0, 0))
        self.assertEqual(profile.evaluate('update', (40000, 1, 2)), (40000, 1, 2))

    def test_donor_leaf_dedup_against_service(self):
        curve = ((0, 0), (65535, 7))
        service = {'c': (2, curve), 'update': (3, ())}
        donor = {'c': (2, curve), 'update': (3, ((2, 'c', 'c', 'c'),))}
        merged = merge_tags(self.load(encode(service)), self.load(encode(donor)), 'update')
        self.assertEqual(set(merged), {'c', 'update'})
        self.assertEqual(merged['update'], (3, ((2, 'c', 'c', 'c'),)))

    def test_name_collision_gets_fresh_short_names(self):
        service = {'a': (2, ((0, 0), (65535, 1))), 'b': (2, ((0, 0), (65535, 2))),
                   'update': (3, ())}
        donor = {'a': (2, ((0, 0), (65535, 3))), 'b': (2, ((0, 0), (65535, 4))),
                 'update': (3, ((2, 'a', 'a', 'a'), (2, 'b', 'b', 'b')))}
        merged = merge_tags(self.load(encode(service)), self.load(encode(donor)), 'update')
        self.assertEqual(set(merged), {'a', 'b', 'c', 'd', 'update'})
        self.assertEqual(merged['update'], (3, ((2, 'c', 'c', 'c'), (2, 'd', 'd', 'd'))))

    def test_structural_import_over_32_operations(self):
        donor = {'c': (2, ((0, 0), (65535, 65535))),
                 'd': (2, ((0, 0), (65535, 1))),
                 'sub': (3, ((2, 'c', 'c', 'c'), (2, 'd', 'd', 'd'))),
                 'update': (3, ((3, 'sub'),) * 32)}
        service = {'update': (3, ()), 'z': (2, ((0, 1), (65535, 2)))}
        merged = merge_tags(self.load(encode(service)), self.load(encode(donor)), 'update')
        self.assertEqual(set(merged), {'c', 'd', 'sub', 'update', 'z'})
        self.assertEqual(merged['update'], (3, ((3, 'sub'),) * 32))
        self.assertEqual(merged['sub'], (3, ((2, 'c', 'c', 'c'), (2, 'd', 'd', 'd'))))
        reference = IndexedProfile(io.BytesIO(encode(donor)))
        profile = IndexedProfile(io.BytesIO(build_pack(merged)))
        for rgb in ((1, 2, 3), (65535, 0, 32768), (40000, 40000, 40000)):
            self.assertEqual(profile.evaluate('update', rgb), reference.evaluate('update', rgb))

    def test_selected_name_errors(self):
        service = self.load(encode(service_tags(1)))
        donor = self.load(encode(donor_tags()))
        with self.assertRaisesRegex(ProfileError, '^unknown-tag service$'):
            merge_tags(service, donor, 'nosuch')
        with self.assertRaisesRegex(ProfileError, '^unknown-tag donor$'):
            merge_tags(service, donor, 'keep')
        with self.assertRaisesRegex(ProfileError, '^reference-type service$'):
            merge_tags(service, donor, 'c00')
        donor_curve_h = self.load(encode({'h': (2, fixture_points(1)), 'update': (3, ())}))
        with self.assertRaisesRegex(ProfileError, '^reference-type donor$'):
            merge_tags(service, donor_curve_h, 'h')


class CliAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.folder.name)
        self.service = self.root / 'service.icp'
        self.donor = self.root / 'donor.icp'
        self.target = self.root / 'target.icp'
        self.samples_file = self.root / 'samples.bin'
        self.samples_file.write_bytes(sample_stream(SAMPLES))

    def tearDown(self):
        self.folder.cleanup()

    def apply(self, pack, name, output):
        result = cli('apply', str(pack), name, str(self.samples_file), '-o', str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        return pathlib.Path(output).read_bytes()

    def test_two_configs_and_second_round(self):
        for config in (1, 2):
            with self.subTest(config=config):
                self.service.write_bytes(encode(service_tags(config)))
                self.donor.write_bytes(encode(donor_tags()))
                result = cli('update', str(self.service), str(self.donor), 'update',
                             '-o', str(self.target))
                self.assertEqual(result.returncode, 0, result.stderr)
                summary = json.loads(result.stdout)
                self.assertEqual(summary['scope'], 'full')
                self.assertEqual(summary['name'], 'update')
                self.assertEqual(summary['tags'], 70)
                self.assertEqual(summary['points'], 195 if config == 1 else 194)
                product = self.target.read_bytes()
                self.assertEqual(summary['bytes'], len(product))
                self.assertLessEqual(len(product), STAGING_LIMIT)
                # Frozen verify and decode accept the whole pack.
                verify = cli('verify', str(self.target))
                self.assertEqual(verify.returncode, 0, verify.stderr)
                self.assertEqual(json.loads(verify.stdout)['input_sha256'], summary['sha256'])
                decoded = self.root / 'decoded.icr'
                self.assertEqual(cli('decode', str(self.target), '-o', str(decoded)).returncode, 0)
                read_pack(product)
                # Byte-exact agreement with the corresponding source packs.
                self.assertEqual(self.apply(self.target, 'update', self.root / 'u1'),
                                 self.apply(self.donor, 'update', self.root / 'u2'))
                self.assertEqual(self.apply(self.target, 'keep', self.root / 'k1'),
                                 self.apply(self.service, 'keep', self.root / 'k2'))
                self.assertEqual(self.apply(self.target, 'h', self.root / 'h1'),
                                 self.apply(self.service, 'h', self.root / 'h2'))
                # Every in-service pipeline stays usable by its original name.
                for name in ('h', 'h0', 'h1', 'keep', 'update'):
                    tag = cli('tag', str(self.target), name)
                    self.assertEqual(tag.returncode, 0, tag.stderr)
                    self.assertEqual(json.loads(tag.stdout)['name'], name)
                    self.apply(self.target, name, self.root / f'a-{name}')
                # The workstation can reopen the product and evaluate it.
                with open(self.target, 'rb', buffering=0) as stream, \
                        open(self.donor, 'rb', buffering=0) as reference:
                    profile = IndexedProfile(stream)
                    donor_profile = IndexedProfile(reference)
                    for rgb in SAMPLES[:64]:
                        self.assertEqual(profile.evaluate('update', rgb),
                                         donor_profile.evaluate('update', rgb))
                # Second round: product becomes the in-service input, keep is replaced
                # by an empty pipeline, the previously swapped update must stay in effect.
                donor2 = self.root / 'donor2.icp'
                donor2.write_bytes(encode({'keep': (3, ())}))
                target2 = self.root / 'target2.icp'
                result = cli('update', str(self.target), str(donor2), 'keep', '-o', str(target2))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(cli('verify', str(target2)).returncode, 0)
                self.assertEqual(self.apply(target2, 'keep', self.root / 'k3'),
                                 sample_stream(SAMPLES))
                self.assertEqual(self.apply(target2, 'update', self.root / 'u3'),
                                 self.apply(self.donor, 'update', self.root / 'u4'))

    def test_same_file_as_both_inputs(self):
        self.service.write_bytes(encode(service_tags(1)))
        result = cli('update', str(self.service), str(self.service), 'update', '-o', str(self.target))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(cli('verify', str(self.target)).returncode, 0)


class CliErrorTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.folder.name)
        self.service = self.root / 'service.icp'
        self.donor = self.root / 'donor.icp'
        self.target = self.root / 'target.icp'
        self.service.write_bytes(encode(service_tags(1)))
        self.donor.write_bytes(encode(donor_tags()))

    def tearDown(self):
        self.folder.cleanup()

    def update(self):
        return cli('update', str(self.service), str(self.donor), 'update', '-o', str(self.target))

    def expect_failure(self, result, message):
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, message + b'\n')
        self.assertEqual(self.target.read_bytes(), b'old')

    def test_donor_tail_digest(self):
        data = bytearray(self.donor.read_bytes())
        data[-1] ^= 1
        self.donor.write_bytes(data)
        self.target.write_bytes(b'old')
        self.expect_failure(self.update(), f'sha256 donor {len(data) - 32}'.encode())

    def test_service_unaccessed_body(self):
        data = bytearray(self.service.read_bytes())
        offset = IndexedProfile(io.BytesIO(bytes(data))).index['c63'].offset
        data[offset + 2] ^= 1
        self.service.write_bytes(data)
        self.target.write_bytes(b'old')
        self.expect_failure(self.update(), f'body-crc service {offset}'.encode())

    def test_donor_unselected_body(self):
        data = bytearray(encode(dict(donor_tags(), zz=(2, fixture_points(3)))))
        offset = IndexedProfile(io.BytesIO(bytes(data))).index['zz'].offset
        data[offset + 2] ^= 1
        self.donor.write_bytes(data)
        self.target.write_bytes(b'old')
        self.expect_failure(self.update(), f'body-crc donor {offset}'.encode())

    def test_donor_illegal_reference_valid_checksums(self):
        from indexed_color_profiles.core import serialize
        curve = serialize(Tag(2, ((0, 0), (65535, 65535)), 0), {})
        # update calls directory index 0, which is the curve c00.
        self.donor.write_bytes(container({'c00': (2, curve), 'update': (3, b'\x01\x03\x00\x00')}))
        self.target.write_bytes(b'old')
        # Directory is 37 bytes, bodies start at 51, c00 body is 12, index field at 63 + 2.
        self.expect_failure(self.update(), b'reference-type donor 65')

    def test_selected_missing_or_not_pipeline(self):
        self.target.write_bytes(b'old')
        for name, message in (('nosuch', b'unknown-tag service'), ('keep', b'unknown-tag donor'),
                              ('c00', b'reference-type service')):
            with self.subTest(name=name):
                result = cli('update', str(self.service), str(self.donor), name,
                             '-o', str(self.target))
                self.expect_failure(result, message)
        self.donor.write_bytes(encode({'h': (2, fixture_points(1)), 'update': (3, ())}))
        result = cli('update', str(self.service), str(self.donor), 'h', '-o', str(self.target))
        self.expect_failure(result, b'reference-type donor')

    def test_failure_keeps_absent_target(self):
        data = bytearray(self.donor.read_bytes())
        data[-1] ^= 1
        self.donor.write_bytes(data)
        result = self.update()
        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.target.exists())

    def test_point_capacity(self):
        def wild_points(phase):
            return tuple((64 * i if i < 1023 else 65535, 1 * i + (i + phase) % 2)
                         for i in range(1024))

        service = {f'c{i:02}': (2, wild_points(0)) for i in range(64)}
        service['update'] = (3, ())
        self.service.write_bytes(encode(service))
        self.donor.write_bytes(encode({'update': (3, ((2, 'wild', 'wild', 'wild'),)),
                                       'wild': (2, wild_points(1))}))
        self.target.write_bytes(b'old')
        result = self.update()
        self.assertEqual(result.returncode, 1)
        self.assertRegex(result.stderr, rb'^point-budget output \d+\n$')
        self.assertEqual(self.target.read_bytes(), b'old')

    def test_tag_capacity(self):
        service = {f'c{i:03}': (2, ((0, 0), (65535, 1))) for i in range(255)}
        service['update'] = (3, ())
        self.service.write_bytes(encode(service))
        self.donor.write_bytes(encode({'update': (3, ((2, 'fresh', 'fresh', 'fresh'),)),
                                       'fresh': (2, ((0, 0), (65535, 2)))}))
        self.target.write_bytes(b'old')
        self.expect_failure(self.update(), b'tag-count output 4')

    def test_input_output_alias(self):
        self.target.hardlink_to(self.service)
        before = self.target.read_bytes()
        result = self.update()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, b'input-output-alias output\n')
        self.assertEqual(self.target.read_bytes(), before)
        self.target.unlink()
        self.target.hardlink_to(self.donor)
        before = self.target.read_bytes()
        result = self.update()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, b'input-output-alias output\n')
        self.assertEqual(self.target.read_bytes(), before)

    def test_pre_replace_kill_contention_and_recovery(self):
        self.target.write_bytes(b'old')
        command = CLI + ['update', str(self.service), str(self.donor), 'update',
                         '-o', str(self.target)]
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT) + (os.pathsep + env['PYTHONPATH']
                                         if env.get('PYTHONPATH') else '')
        ready_r, ready_w = os.pipe()
        go_r, go_w = os.pipe()
        try:
            env['ICP_TEST_BARRIER'] = f'{ready_w},{go_r}'
            with subprocess.Popen(command, env=env, pass_fds=(ready_w, go_r),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as writer:
                try:
                    self.assertTrue(select.select([ready_r], [], [], 6)[0])
                    self.assertEqual(os.read(ready_r, 1), b'!')
                    contender = self.update()
                    self.assertEqual(contender.returncode, 1)
                    self.assertEqual(contender.stderr, b'target-busy output\n')
                    self.assertEqual(self.target.read_bytes(), b'old')
                finally:
                    writer.kill()
                    writer.communicate(timeout=5)
                self.assertEqual(writer.returncode, -signal.SIGKILL)
                self.assertEqual(self.target.read_bytes(), b'old')
            result = self.update()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(cli('verify', str(self.target)).returncode, 0)
            self.assertFalse(list(self.root.glob('*.part')))
            self.assertNotEqual(self.target.read_bytes(), b'old')
        finally:
            for fd in (ready_r, ready_w, go_r, go_w):
                try:
                    os.close(fd)
                except OSError:
                    pass

    def test_rerun_after_fixing_input(self):
        data = bytearray(self.donor.read_bytes())
        data[-1] ^= 1
        self.donor.write_bytes(data)
        self.assertEqual(self.update().returncode, 1)
        self.assertFalse(self.target.exists())
        self.donor.write_bytes(encode(donor_tags()))
        result = self.update()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(cli('verify', str(self.target)).returncode, 0)
        with open(self.target, 'rb', buffering=0) as stream:
            self.assertEqual(IndexedProfile(stream).evaluate('update', (65535, 65535, 65535)),
                             (65472, 65472, 65472))

    @unittest.skipIf(os.geteuid() == 0, 'root ignores directory permission bits')
    def test_write_failure_preserves_target(self):
        sub = self.root / 'sub'
        sub.mkdir()
        service = sub / 'service.icp'
        donor = sub / 'donor.icp'
        target = sub / 'target.icp'
        service.write_bytes(self.service.read_bytes())
        donor.write_bytes(self.donor.read_bytes())
        target.write_bytes(b'old')
        sub.chmod(0o555)
        try:
            result = cli('update', str(service), str(donor), 'update', '-o', str(target))
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr, b'io filesystem errno=13\n')
            self.assertEqual(target.read_bytes(), b'old')
        finally:
            sub.chmod(0o755)


class LibraryTests(unittest.TestCase):
    def test_io_sizes_bounded_and_deterministic(self):
        service_data = encode(service_tags(1))
        donor_data = encode(donor_tags())
        reads = []

        class Meter(io.BytesIO):
            def read(self, size=-1):
                reads.append(size)
                return super().read(size)

        writes = []
        output = []

        def write(chunk):
            writes.append(len(chunk))
            output.append(bytes(chunk))
            return len(chunk)

        result = publish_update(Meter(service_data), Meter(donor_data), 'update', write)
        self.assertTrue(reads and all(0 < size <= 16384 for size in reads))
        self.assertTrue(writes and all(0 < size <= 16384 for size in writes))
        data = b''.join(output)
        self.assertEqual(result['bytes'], len(data))
        self.assertEqual(result['sha256'], run_session(Session('decode'), io.BytesIO(data))['input_sha256'])
        again = publish_update(io.BytesIO(service_data), io.BytesIO(donor_data), 'update',
                               lambda chunk: len(chunk))
        self.assertEqual(result['sha256'], again['sha256'])

    def test_write_failure_aborts(self):
        def fail(chunk):
            raise OSError('disk full')

        with self.assertRaises(OSError):
            publish_update(io.BytesIO(encode(service_tags(1))),
                           io.BytesIO(encode(donor_tags())), 'update', fail)


class StagingPeakTests(unittest.TestCase):
    def staging_size(self, folder, pid, inputs, target):
        total = 0
        seen = set()
        for entry in os.scandir(folder):
            info = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or entry.name in inputs or entry.name == target:
                continue
            if entry.name.endswith('.lock') and info.st_size == 0:
                continue
            seen.add((info.st_dev, info.st_ino))
            total += info.st_size
        fd_dir = f'/proc/{pid}/fd'
        if os.path.isdir(fd_dir):
            for fd in os.listdir(fd_dir):
                try:
                    link = os.readlink(os.path.join(fd_dir, fd))
                    info = os.stat(os.path.join(fd_dir, fd))
                except OSError:
                    continue
                if (link.endswith(' (deleted)') and stat.S_ISREG(info.st_mode)
                        and (info.st_dev, info.st_ino) not in seen):
                    total += info.st_size
        return total

    def run_metered(self, folder):
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT) + (os.pathsep + env['PYTHONPATH']
                                         if env.get('PYTHONPATH') else '')
        ready_r, ready_w = os.pipe()
        go_r, go_w = os.pipe()
        env['ICP_TEST_BARRIER'] = f'{ready_w},{go_r}'
        proc = subprocess.Popen(CLI + ['update', 'service.icp', 'donor.icp', 'update',
                                       '-o', 'out.icp'],
                                cwd=folder, env=env, pass_fds=(ready_w, go_r),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        os.close(ready_w)
        os.close(go_r)
        peak = 0
        try:
            deadline = time.monotonic() + 20
            while proc.poll() is None:
                self.assertLess(time.monotonic(), deadline)
                if select.select([ready_r], [], [], 0.05)[0]:
                    if os.read(ready_r, 1) == b'!':
                        peak = self.staging_size(folder, proc.pid,
                                                 {'service.icp', 'donor.icp'}, 'out.icp')
                        os.write(go_w, b'+')
                    break
            stdout, stderr = proc.communicate(timeout=20)
        finally:
            for fd in (ready_r, go_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        return peak, proc.returncode, stderr

    def test_staging_peak_protocol(self):
        service_data = {1: encode(service_tags(1)), 2: encode(service_tags(2))}
        donor_ok = encode(donor_tags())
        donor_bad = bytearray(donor_ok)
        donor_bad[-1] ^= 1
        donor_bad = bytes(donor_bad)
        peaks = {}
        for config in (1, 2):
            for variant, donor in (('ok', donor_ok), ('bad-digest', donor_bad)):
                group = []
                for round_index in range(4):  # one warmup, then three measured rounds
                    with tempfile.TemporaryDirectory() as folder:
                        pathlib.Path(folder, 'service.icp').write_bytes(service_data[config])
                        pathlib.Path(folder, 'donor.icp').write_bytes(donor)
                        peak, code, stderr = self.run_metered(folder)
                        if variant == 'ok':
                            self.assertEqual(code, 0, stderr)
                            self.assertGreater(peak, 0)
                        else:
                            self.assertEqual(code, 1)
                            self.assertTrue(stderr.startswith(b'sha256 donor '), stderr)
                            self.assertEqual(peak, 0)
                        if round_index:
                            group.append(peak)
                peaks[(config, variant)] = max(group)
        for group, peak in peaks.items():
            with self.subTest(group=group):
                self.assertLessEqual(peak, STAGING_LIMIT)


if __name__ == '__main__':
    unittest.main()

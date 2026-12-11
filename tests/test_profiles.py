import io
import os
import pathlib
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from hashlib import sha256

from indexed_color_profiles import IndexedProfile, ProfileError, Session, run_session
from indexed_color_profiles.core import Tag, evaluate, round_ratio, serialize, write_all
from oracle import container, evaluate as oracle, raw, read_pack

MATRIX = (32768, -32768, 0, 0, 0, 0, 0, 0, 0)
CURVE = ((0, 0), (1, 1), (2, 2), (65535, 2))
TAGS = {'m': (1, MATRIX), 'c': (2, CURVE), 'p': (3, ((1, 'm'), (2, 'c', 'c', 'c')))}
GOLD = bytes.fromhex(
    '4943503103002d0000000163023b00000010000000dfdb11f6016d014b00000024000000061ca4c401'
    '70036f0000000c00000073eb87fb25fd7ad0040000000200010001000100fdff0000008000000080ffff'
    '0000000000000000000000000000000000000000000000000000000002010100020000000000000049434531'
    'ae8b353cfc23d65c7783a73958d8361ba11a7e29789f8dca20f90d16a64b4084')


def convert(mode, data, width=13, **kwargs):
    output = io.BytesIO()
    with_output = Session(mode, write=output.write, **kwargs)
    for off in range(0, len(data), width):
        with_output.feed(data[off:off + width])
    with_output.finish()
    return output.getvalue()


IDENTITY = (65536, 0, 0, 0, 65536, 0, 0, 0, 65536)
CALIBRATION = {'m': (1, IDENTITY), 'z': (3, ((1, 'm'),) * 31)}
CALIBRATION.update({f'p{index:03d}': (3, ((3, 'z'),) * 16) for index in range(254)})
CALIBRATION_RAW = raw(CALIBRATION)


def pack_from_bodies(bodies):
    """Assemble ICP1 from {name: (kind, body)} using the v1 directory rules."""
    directory = bytearray()
    offset = 14 + sum(len(name) + 14 for name in bodies)
    for name, (kind, data) in sorted(bodies.items()):
        directory.extend(bytes([len(name)]) + name.encode() + bytes([kind]) +
                         offset.to_bytes(4, 'little') + len(data).to_bytes(4, 'little') +
                         zlib.crc32(data).to_bytes(4, 'little'))
        offset += len(data)
    head = b'ICP1' + len(bodies).to_bytes(2, 'little') + len(directory).to_bytes(4, 'little') + directory
    data = head + zlib.crc32(head).to_bytes(4, 'little') + b''.join(
        body for _, (_, body) in sorted(bodies.items())) + b'ICE1'
    return data + sha256(data).digest()


def calibration_pack():
    """Reference ICP1 bytes for the calibration fixture, written independently."""
    names = sorted(CALIBRATION)
    index = {name: position for position, name in enumerate(names)}
    bodies = {}
    for name in names:
        kind, value = CALIBRATION[name]
        if kind == 1:
            data = b''.join(int(x).to_bytes(4, 'little', signed=True) for x in value)
        elif kind == 2:
            data = len(value).to_bytes(2, 'little') + b''.join(
                int(x).to_bytes(2, 'little') + int(y).to_bytes(2, 'little') for x, y in value)
        else:
            data = bytearray([len(value)])
            for opcode, *args in value:
                data.append(opcode)
                for arg in args:
                    data.extend(index[arg].to_bytes(2, 'little'))
            data += bytes(-len(data) % 4)
            data = bytes(data)
        bodies[name] = (kind, data)
    return pack_from_bodies(bodies)


def calibration_bad():
    """The calibration raw stream and ICP1 plus one trailing self-call in p253."""
    tags = dict(CALIBRATION)
    tags['p253'] = (3, ((3, 'z'),) * 16 + ((3, 'p253'),))
    indices = {name: position for position, name in enumerate(sorted(tags))}
    bodies = {name: (kind, serialize(Tag(kind, value, 0), indices))
              for name, (kind, value) in tags.items()}
    return raw(tags), pack_from_bodies(bodies)


def streaming(mode, data, chunk, **kwargs):
    session = Session(mode, **kwargs)
    try:
        for off in range(0, len(data), chunk):
            session.feed(data[off:off + chunk])
        return session.finish()
    except ProfileError as error:
        return str(error)


class CodecTests(unittest.TestCase):
    def test_exact_golden_and_oracle(self):
        self.assertEqual(read_pack(GOLD), TAGS)
        self.assertEqual(GOLD[59:75], bytes.fromhex('04 00 00 00 02 00 01 00 01 00 01 00 fd ff 00 00'))
        self.assertEqual(GOLD[75:111], bytes.fromhex('00 80 00 00 00 80 ff ff') + bytes(28))
        for width in (1, 2, 7, 128):
            self.assertEqual(convert('encode', raw(TAGS), width), GOLD)
            self.assertEqual(convert('decode', GOLD, width), raw(TAGS))
        self.assertEqual((round_ratio(32768, 65536), round_ratio(-32768, 65536)), (1, -1))
        p = IndexedProfile(io.BytesIO(GOLD))
        _, _, steps, tags = p.prepare('p')
        for rgb, expected in (((1, 0, 0), (1, 0, 0)), ((0, 1, 0), (0, 0, 0))):
            self.assertEqual(evaluate(steps[:1], tags, rgb), expected)
            self.assertEqual(evaluate(steps, tags, rgb), oracle(TAGS, 'p', rgb))

    def test_empty_and_composition(self):
        self.assertEqual(convert('encode', raw({})), container({}))
        self.assertEqual(convert('decode', container({})), raw({}))
        tags = dict(TAGS, a=(3, ((3, 'left'), (3, 'right'), (3, 'left'))),
                    left=(3, ((3, 'p'),)), right=(3, ((3, 'p'),)), identity=(3, ()),
                    extreme=(1, (2147483647, -2147483648, 0, 0, 65536, 0, 0, 0, 65536)),
                    interp=(2, ((0, 0), (2, 1), (65535, 1))),
                    first=(3, ((1, 'extreme'), (2, 'interp', 'interp', 'interp'))),
                    second=(3, ((2, 'interp', 'interp', 'interp'), (1, 'extreme'))))
        p = IndexedProfile(io.BytesIO(convert('encode', raw(tags))))
        self.assertEqual(p.prepare('a')[1], 12)
        for name in ('a', 'first', 'second', 'identity'):
            _, _, steps, cache = p.prepare(name)
            for rgb in ((1, 0, 65535), (65535, 65535, 0), (1, 1, 1), (65535, 0, 0)):
                self.assertEqual(evaluate(steps, cache, rgb), oracle(tags, name, rgb))
        self.assertNotEqual(oracle(tags, 'first', (1, 0, 0)), oracle(tags, 'second', (1, 0, 0)))
        self.assertEqual(convert('apply', b'', profile=p, name='identity'), b'')
        with self.assertRaisesRegex(ProfileError, 'truncated samples 1'):
            convert('apply', b'\x00', profile=p, name='identity')
        with self.assertRaisesRegex(ProfileError, 'sample-budget samples 98304'):
            convert('apply', bytes(6 * 16385), profile=p, name='identity')

    def test_truncations_checksums_and_offsets(self):
        for size in range(len(GOLD)):
            with self.subTest(size=size), self.assertRaisesRegex(ProfileError, f'truncated pack {size}$'):
                convert('decode', GOLD[:size])
        cases = [(b'FAIL' + GOLD[4:], 'magic pack 0'), (GOLD + b'z', 'trailing pack 159'),
                 (GOLD[:55] + bytes([GOLD[55] ^ 1]) + GOLD[56:], 'directory-crc pack 55'),
                 (GOLD[:-1] + bytes([GOLD[-1] ^ 1]), 'sha256 pack 127')]
        for data, message in cases:
            for width in (1, 19, 256):
                with self.assertRaisesRegex(ProfileError, message + '$'):
                    convert('decode', data, width)

    def test_recomputed_malformed(self):
        matrix = (1, GOLD[75:111])
        cases = [({'a': (2, b'\0' * 4)}, 'point-count'),
                 ({'a': (2, bytes.fromhex('020000000200ffff00000000'))}, 'run'),
                 ({'a': (2, bytes.fromhex('020000000100000000000000'))}, 'run'),
                 ({'a': (3, b'\x00\x01\x00\x00')}, 'padding'),
                 ({'a': (3, b'\x00' * 8)}, 'body-length'),
                 ({'a': (3, b'\x01\x03\x01\x00')}, 'index'),
                 ({'a': (3, b'\x01\x01\0\0')}, 'reference-type'),
                 ({'a': (3, b'\x01\x03\0\0')}, 'cycle')]
        for bodies, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ProfileError, expected):
                convert('decode', container(bodies))
        with self.assertRaisesRegex(ProfileError, 'span'):
            convert('decode', container({'a': matrix, 'b': matrix}, {'b': 44}))
        for tags, expected in [({'a': (3, ((3, 'n'),))}, 'missing-reference'),
                               ({'a': (2, ((0, 1), (65535, 0)))}, 'monotonicity'),
                               ({'a': (2, ((0, 0), (5, 1), (4, 2), (65535, 3)))}, 'monotonicity'),
                               ({f'a{i}': (3, ((3, f'a{i + 1}'),) if i < 9 else ()) for i in range(10)}, 'depth'),
                               ({'a': (3, ((3, 'b'),) * 32),
                                 'b': (3, ((1, 'm'),) * 32), 'm': (1, MATRIX)}, 'operation-budget')]:
            with self.subTest(expected=expected), self.assertRaisesRegex(ProfileError, expected):
                convert('encode', raw(tags))
        with self.assertRaisesRegex(ProfileError, 'tag-count'):
            convert('decode', b'ICP1\x01\x01' + bytes(4))
        with self.assertRaisesRegex(ProfileError, 'body-size'):
            convert('encode', b'ICR1\x01\0\x01m\x01\xff\xff\xff\xff')

    def test_local_skips_unrelated_and_bad_tag_undelivered(self):
        class Meter(io.BytesIO):
            def read(self, size):
                self.ranges.append((self.tell(), size))
                return super().read(size)

        corrupt = GOLD[:75] + b'!' + GOLD[76:]
        stream = Meter(corrupt)
        stream.ranges = []
        self.assertEqual(IndexedProfile(stream).tag('c'), {'type': 2, 'name': 'c', 'data': CURVE, 'scope': 'closure', 'tags': 1})
        self.assertFalse(any(a < 111 and a + n > 75 for a, n in stream.ranges))
        names = []
        with self.assertRaisesRegex(ProfileError, 'body-crc pack 75'):
            convert('decode', corrupt, on_tag=lambda name, _: names.append(name))
        self.assertEqual(names, ['c'])

    def test_short_io_reset_and_interleaving(self):
        class Short(io.BytesIO):
            def read(self, size):
                return super().read(min(size, 3))

            def write(self, chunk):
                return super().write(chunk[:2])

        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'pipe'
            os.mkfifo(path)
            read_fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            write_fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
            try:
                reader_fd, feeder_fd = os.pipe()
                try:
                    class PipeReader:
                        offset = 0

                        def read(self, size):
                            nonlocal feeder_fd
                            if feeder_fd is not None:
                                self.offset += os.write(feeder_fd, GOLD[self.offset:self.offset + 3])
                                if self.offset == len(GOLD):
                                    os.close(feeder_fd)
                                    feeder_fd = None
                            return os.read(reader_fd, size)

                    self.assertEqual(run_session(Session('decode'), PipeReader())['tags'], 3)
                finally:
                    os.close(reader_fd)
                    if feeder_fd is not None:
                        os.close(feeder_fd)
                import fcntl
                if hasattr(fcntl, 'F_SETPIPE_SZ'):
                    fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, 4096)
                    payload = bytes(range(256)) * 50
                    drained, writes = bytearray(), []

                    def receive(chunk):
                        count = os.write(write_fd, chunk)
                        writes.append(count)
                        drained.extend(os.read(read_fd, 16384))
                        return count

                    write_all(receive, payload)
                    self.assertLess(writes[0], len(payload))
                    self.assertEqual(drained, payload)
            finally:
                os.close(read_fd)
                os.close(write_fd)
        out = Short()
        run_session(Session('decode', write=out.write), Short(GOLD))
        self.assertEqual(out.getvalue(), raw(TAGS))
        a = Session('decode', on_tag=lambda *_: (_ for _ in ()).throw(ValueError()))
        b = Session('encode')
        b.feed(raw(TAGS)[:12])
        with self.assertRaisesRegex(ProfileError, 'callback'):
            a.feed(GOLD)
        self.assertEqual(a.state, 'failed')
        a.reset()
        a.feed(GOLD)
        b.feed(raw(TAGS)[12:])
        self.assertEqual(a.finish()['input_sha256'], b.finish()['sha256'])
        a.reset(write=lambda _: 0)
        with self.assertRaisesRegex(ProfileError, 'io'):
            a.feed(GOLD)
        a.reset(on_tag=lambda *_: a.feed(b''))
        with self.assertRaisesRegex(ProfileError, 'reentrant'):
            a.feed(GOLD)

    def test_cli_stdin_and_no_update(self):
        def cli(*args, data=b''):
            return subprocess.run([sys.executable or shutil.which("python3") or os.path.join(sys.base_prefix, "bin", "python3"), '-B', '-m', 'indexed_color_profiles', *args],
                                  input=data, capture_output=True, timeout=10)

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            path = root / 'profile'
            output = root / 'out'
            self.assertEqual(cli('encode', '-', '-o', str(path), data=raw(TAGS)).returncode, 0)
            self.assertEqual(path.read_bytes(), GOLD)
            output.write_bytes(b'old')
            self.assertNotEqual(cli('decode', '-', '-o', str(output), data=GOLD[:-1]).returncode, 0)
            self.assertEqual(output.read_bytes(), b'old')
            output.unlink()
            output.symlink_to(path)
            self.assertIn(b'target-file-type', cli('decode', str(path), '-o', str(output)).stderr)
            output.unlink()
            output.hardlink_to(path)
            self.assertIn(b'input-output-alias', cli('decode', str(path), '-o', str(output)).stderr)


class SharedGraphTests(unittest.TestCase):
    """Regression coverage for the cached whole-graph expansion."""

    @classmethod
    def setUpClass(cls):
        cls.pack = calibration_pack()
        cls.bad_raw, cls.bad_pack = calibration_bad()

    def test_frozen_bytes_and_receiver_flow(self):
        self.assertEqual(len(CALIBRATION_RAW), 15136)
        self.assertEqual(len(self.pack), 17992)
        self.assertEqual(sha256(CALIBRATION_RAW).hexdigest(),
                         'a8e8e84cda67a6420d9c9aa827873852943ebde8c3dba3bd950f1ff723733723')
        self.assertEqual(sha256(self.pack).hexdigest(),
                         '25085c311b14aa79d03eb485428260211c8a7c0ccd5fe809b4294b2158cb2197')
        self.assertEqual(read_pack(self.pack), CALIBRATION)
        for width in (1, 2, 7, 128, 16384):
            self.assertEqual(convert('encode', CALIBRATION_RAW, width), self.pack)
            self.assertEqual(convert('decode', self.pack, width), CALIBRATION_RAW)
        summary = run_session(Session('decode'), io.BytesIO(self.pack))
        self.assertEqual(summary, {'scope': 'full', 'tags': 256, 'points': 0,
                                   'sha256': sha256(CALIBRATION_RAW).hexdigest(),
                                   'input_sha256': sha256(self.pack).hexdigest(),
                                   'bytes': len(CALIBRATION_RAW)})
        profile = IndexedProfile(io.BytesIO(self.pack))
        selected = profile.tag('p253')
        self.assertEqual((selected['type'], selected['scope'], selected['tags']), (3, 'closure', 3))
        self.assertEqual(len(selected['data']), 16)
        self.assertEqual(profile.evaluate('p253', (0, 32768, 65535)), (0, 32768, 65535))
        output = io.BytesIO()
        applied = run_session(Session('apply', write=output.write, profile=profile, name='p253'),
                              io.BytesIO(struct.pack('<HHH', 0, 32768, 65535)))
        self.assertEqual(output.getvalue(), struct.pack('<HHH', 0, 32768, 65535))
        self.assertEqual((applied['samples'], applied['operations'], applied['tags']), (1, 512, 3))

    def test_budget_error_before_graph_structure(self):
        for chunk in (1, 3, 13, 4096, 16384, 1 << 20):
            self.assertEqual(streaming('encode', self.bad_raw, chunk),
                             'operation-budget raw 15036')
            self.assertEqual(streaming('decode', self.bad_pack, chunk),
                             'operation-budget pack 17858')

    def test_shared_depth_and_partial_errors(self):
        matrix = (1, IDENTITY)

        def levels(count):
            tags = {'m': matrix, 'x0': (3, ())}
            for index in range(1, count + 1):
                tags[f'x{index}'] = (3, ((3, f'x{index - 1}'),))
            tags['root'] = (3, ((3, f'x{count}'),))
            tags['other'] = (3, ((3, f'x{count - 1}'),))
            return tags
        self.assertIsInstance(streaming('encode', raw(levels(7)), 16384), dict)
        self.assertEqual(streaming('encode', raw(levels(8)), 16384), 'depth raw 99')
        later = {'m': matrix, 'p': (3, ((1, 'm'),)), 'q': (3, ((3, 'p'), (3, 'p'), (1, 'p')))}
        self.assertEqual(streaming('encode', raw(later), 16384), 'reference-type raw 75')
        unused = {'m': matrix, 'ok': (3, ((1, 'm'),)), 'bad': (3, ((3, 'nope'),))}
        self.assertEqual(streaming('encode', raw(unused), 16384), 'missing-reference raw 17')
        cyclic = {'m': matrix, 'a': (3, ((3, 'b'), (1, 'm'))), 'b': (3, ((3, 'a'),))}
        self.assertEqual(streaming('encode', raw(cyclic), 16384), 'cycle raw 29')

    def test_operation_budget_boundaries(self):
        matrix = (1, IDENTITY)
        tags = {'m': matrix, 'a': (3, ((1, 'm'),) * 31)}
        tags.update({f'r{index:03d}': (3, ((3, 'a'),) * 16) for index in range(16)})
        self.assertIsInstance(streaming('encode', raw(tags), 16384), dict)
        tags['zz'] = (3, ((3, 'a'),) * 17)
        self.assertEqual(streaming('encode', raw(tags), 16384), 'operation-budget raw 1152')
        tags['zz'] = (3, ((1, 'm'),) * 32)
        self.assertIsInstance(streaming('encode', raw(tags), 16384), dict)
        tags['zz'] = (3, ((1, 'm'),) * 33)
        self.assertEqual(streaming('encode', raw(tags), 16384), 'operation-count raw 1102')

    def test_bad_flags_and_reset_reuse(self):
        session = Session('encode')
        try:
            session.feed(self.bad_raw)
            session.finish()
        except ProfileError as error:
            self.assertEqual(str(error), 'operation-budget raw 15036')
        self.assertEqual(session.state, 'failed')
        with self.assertRaisesRegex(ProfileError, 'session-failed'):
            session.feed(b'')
        session.reset()
        self.assertEqual(session.state, 'open')
        session.feed(CALIBRATION_RAW)
        self.assertEqual(session.finish()['tags'], 256)
        session.reset()
        output = io.BytesIO()
        session.reset(write=output.write)
        session.feed(b'ICR1')
        session.feed(CALIBRATION_RAW[4:])
        self.assertEqual(session.finish()['sha256'], sha256(self.pack).hexdigest())
        self.assertEqual(output.getvalue(), self.pack)

    def test_cli_publish_readback_and_pinned_offsets(self):
        def cli(*args, data=b''):
            return subprocess.run([sys.executable, '-B', '-m', 'indexed_color_profiles', *args],
                                  input=data, capture_output=True, timeout=60)

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            good, bad = root / 'good.icp', root / 'bad.icp'
            bad_raw = root / 'bad.icr'
            bad_raw.write_bytes(self.bad_raw)
            self.assertEqual(cli('encode', str(bad_raw), '-o', str(bad)).returncode, 1)
            self.assertIn(b'operation-budget raw 15036', cli('encode', str(bad_raw), '-o', str(bad)).stderr)
            self.assertFalse(bad.exists())
            encoded = cli('encode', '-', '-o', str(good), data=CALIBRATION_RAW)
            self.assertEqual(encoded.returncode, 0)
            summary = __import__('json').loads(encoded.stdout)
            self.assertEqual((summary['tags'], summary['bytes']),
                             (256, len(self.pack)))
            self.assertEqual(good.read_bytes(), self.pack)
            verified = cli('verify', str(good))
            self.assertEqual(verified.returncode, 0)
            self.assertEqual(__import__('json').loads(verified.stdout)['tags'], 256)
            decoded = root / 'roundtrip.icr'
            self.assertEqual(cli('decode', str(good), '-o', str(decoded)).returncode, 0)
            self.assertEqual(decoded.read_bytes(), CALIBRATION_RAW)
            tagged = cli('tag', str(good), 'p253')
            self.assertEqual(__import__('json').loads(tagged.stdout)['tags'], 3)
            samples = root / 'samples.bin'
            samples.write_bytes(struct.pack('<HHH', 0, 32768, 65535))
            result = root / 'result.bin'
            self.assertEqual(cli('apply', str(good), 'p253', str(samples), '-o', str(result)).returncode, 0)
            self.assertEqual(result.read_bytes(), samples.read_bytes())


if __name__ == '__main__':
    unittest.main()

import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

from indexed_color_profiles import IndexedProfile, ProfileError, Session, run_session
from indexed_color_profiles.core import evaluate, round_ratio, write_all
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


if __name__ == '__main__':
    unittest.main()

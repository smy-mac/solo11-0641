"""File entry points and durable cooperative publication."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import select
import stat
import sys
import time

from .core import IndexedProfile, ProfileError, Session, blocks, run_session
from .update import publish_update


def same(a, b):
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


class DeadlineStdin:
    def __init__(self, role):
        self.fd = sys.stdin.fileno()
        self.deadline = time.monotonic() + 90
        self.role = role
        self.offset = 0

    def fileno(self):
        return self.fd

    def read(self, size):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
            raise ProfileError('input-timeout', self.role, self.offset)
        data = os.read(self.fd, size)
        self.offset += len(data)
        return data


def opened(path, stack, seekable=False, role='input'):
    if path == '-' and not seekable:
        return DeadlineStdin(role)
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ProfileError('input-file-type', 'pack' if seekable else 'input')
        stream = os.fdopen(fd, 'rb', buffering=0)
    except BaseException:
        os.close(fd)
        raise
    return stack.enter_context(stream)


def open_input(path, stack, role):
    try:
        return opened(path, stack, role=role)
    except ProfileError as error:
        if error.category == 'input-file-type':
            raise ProfileError('input-file-type', role) from error
        raise


def test_barrier():
    setting = os.environ.get('ICP_TEST_BARRIER')
    if setting is None:
        return
    ready, release = map(int, setting.split(','))
    os.set_blocking(ready, False)
    os.set_blocking(release, False)
    os.write(ready, b'!')
    if not select.select([release], [], [], 10)[0] or os.read(release, 1) != b'+':
        raise ProfileError('barrier-timeout', 'output')


def atomic_output(path, inputs, produce, check):
    parent, name = os.path.split(path)
    if name in ('', '.', '..') or re.fullmatch(r'\.icp-[0-9a-f]{64}\.(lock|part)', name):
        raise ProfileError('output-name', 'output')
    stem = '.icp-' + hashlib.sha256(os.fsencode(name)).hexdigest()
    directory = os.open(parent or '.', os.O_RDONLY | os.O_DIRECTORY)
    stage, lock = stem + '.part', stem + '.lock'
    created = False
    lock_fd = None

    def target_check():
        try:
            current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISREG(current.st_mode):
            raise ProfileError('target-file-type', 'output')
        if any(same(current, source) for source in inputs):
            raise ProfileError('input-output-alias', 'output')

    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
        lock_stat = os.fstat(lock_fd)
        if (not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_uid != os.geteuid() or
                lock_stat.st_nlink != 1 or stat.S_IMODE(lock_stat.st_mode) != 0o600 or
                any(same(lock_stat, source) for source in inputs)):
            raise ProfileError('lock-file-type', 'output')
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ProfileError('target-busy', 'output') from error
        target_check()
        try:
            stale = os.stat(stage, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if (not stat.S_ISREG(stale.st_mode) or stale.st_uid != os.geteuid() or
                    stale.st_nlink != 1 or stat.S_IMODE(stale.st_mode) != 0o600 or
                    any(same(stale, source) for source in inputs)):
                raise ProfileError('unowned-stage', 'output')
            os.unlink(stage, dir_fd=directory)
        fd = os.open(stage, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600, dir_fd=directory)
        created = True
        with os.fdopen(fd, 'w+b', buffering=0) as stream:
            result = produce(stream)
            stream.seek(0)
            check(stream, result)
            os.fsync(stream.fileno())
        test_barrier()
        target_check()
        os.replace(stage, name, src_dir_fd=directory, dst_dir_fd=directory)
        created = False
        try:
            os.fsync(directory)
        except OSError as error:
            raise ProfileError('publication-unconfirmed', 'output') from error
        return result
    finally:
        try:
            if created:
                os.unlink(stage, dir_fd=directory)
        finally:
            if lock_fd is not None:
                os.close(lock_fd)
            os.close(directory)


def check_bytes(stream, result):
    digest = hashlib.sha256()
    size = 0
    for data in blocks(stream):
        size += len(data)
        if size > result['bytes']:
            raise ProfileError('readback', 'output', result['bytes'])
        digest.update(data)
    if size != result['bytes'] or digest.hexdigest() != result['sha256']:
        raise ProfileError('readback', 'output')


def check_pack(stream, result):
    decoded = run_session(Session('decode'), stream)
    if (decoded['tags'] != result['tags'] or decoded['sha256'] != result['input_sha256'] or
            decoded['input_sha256'] != result['sha256']):
        raise ProfileError('readback', 'output')


def execute(args):
    with contextlib.ExitStack() as stack:
        mode = args.mode
        if mode == 'update':
            service = open_input(args.service, stack, 'service')
            donor = open_input(args.donor, stack, 'donor')

            def produce(target):
                return publish_update(service, donor, args.name, target.write)

            return atomic_output(args.output, [os.fstat(item.fileno()) for item in (service, donor)],
                                 produce, check_bytes)
        if mode in ('tag', 'apply'):
            indexed = opened(args.pack, stack, seekable=True)
            profile = IndexedProfile(indexed)
            if mode == 'tag':
                return profile.tag(args.name)
            source = opened(args.samples, stack, role='samples')
            inputs = [indexed, source]
            options = {'profile': profile, 'name': args.name}
        else:
            source = opened(args.input, stack, role='raw' if mode == 'encode' else 'pack')
            inputs, options = [source], {}
        if mode == 'verify':
            return run_session(Session('decode'), source)

        def produce(target):
            return run_session(Session(mode, write=target.write, **options), source)

        return atomic_output(args.output, [os.fstat(item.fileno()) for item in inputs],
                             produce, check_pack if mode == 'encode' else check_bytes)


def parser():
    root = argparse.ArgumentParser(prog='indexed_color_profiles')
    sub = root.add_subparsers(dest='mode', required=True)
    for mode in ('encode', 'decode', 'verify', 'tag', 'apply'):
        command = sub.add_parser(mode)
        if mode in ('tag', 'apply'):
            command.add_argument('pack')
            command.add_argument('name')
            if mode == 'apply':
                command.add_argument('samples')
        else:
            command.add_argument('input')
        if mode in ('encode', 'decode', 'apply'):
            command.add_argument('-o', '--output', required=True)
    command = sub.add_parser('update')
    command.add_argument('service')
    command.add_argument('donor')
    command.add_argument('name')
    command.add_argument('-o', '--output', required=True)
    return root


def main(argv=None):
    try:
        print(json.dumps(execute(parser().parse_args(argv)), ensure_ascii=True))
        return 0
    except ProfileError as error:
        print(error, file=sys.stderr)
    except OSError as error:
        print(f'io filesystem errno={error.errno}', file=sys.stderr)
    return 1

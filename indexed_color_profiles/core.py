"""Streaming ICR1/ICP1 codec and indexed evaluator."""
import bisect
import hashlib
import os
import re
import struct
import tempfile
import zlib
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import groupby

BLOCK = 16384
LIMIT = 8 << 20
DIRECTORY = 256 * 45
NAME = re.compile(rb'[a-z0-9-]{1,31}')


def pack(fmt, *values):
    return struct.pack('<' + fmt, *values)


def unpack(fmt, data):
    return struct.unpack('<' + fmt, data)


class ProfileError(ValueError):
    def __init__(self, category, role, offset=None):
        self.category, self.role, self.offset = category, role, offset
        super().__init__(f'{category} {role}' + ('' if offset is None else f' {offset}'))


class Cursor:
    def __init__(self, data, role, base):
        self.data, self.role, self.base, self.pos = data, role, base, 0

    def fail(self, category, pos=None):
        raise ProfileError(category, self.role, self.base + (self.pos if pos is None else pos))

    def take(self, size):
        start = self.pos
        self.pos += size
        if self.pos > len(self.data):
            self.fail('field-boundary', len(self.data))
        return self.data[start:self.pos]

    def fields(self, fmt):
        return unpack(fmt, self.take(struct.calcsize('<' + fmt)))

    def name(self):
        start = self.pos
        size, = self.fields('B')
        if not 1 <= size <= 31:
            self.fail('name', start)
        value = self.take(size)
        if not NAME.fullmatch(value):
            self.fail('name', start)
        return value.decode('ascii')

    def end(self, padded=False):
        start = self.pos
        if padded and any(self.take(-start % 4)):
            self.fail('padding', start)
        if self.pos != len(self.data):
            self.fail('body-length')


def name_bytes(name):
    data = name.encode('ascii')
    return bytes([len(data)]) + data


@dataclass(frozen=True)
class Entry:
    name: str
    kind: int
    offset: int
    size: int
    crc: int = 0


@dataclass(frozen=True)
class Tag:
    kind: int
    data: tuple
    offset: int

    def json(self):
        return {'type': self.kind, 'data': self.data}


def size_check(kind, size, cursor, pos):
    if kind not in (1, 2, 3):
        cursor.fail('type', pos - 1)
    if not 1 <= size <= (4096 if kind == 3 else 8192):
        cursor.fail('body-size', pos)


def header(data, indexed):
    role = 'pack' if indexed else 'raw'
    c = Cursor(data, role, 0)
    if c.take(4) != (b'ICP1' if indexed else b'ICR1'):
        c.fail('magic', 0)
    count, = c.fields('H')
    if count > 256:
        c.fail('tag-count', 4)
    if indexed:
        size, = c.fields('I')
        if size > DIRECTORY or not 15 * count <= size <= 45 * count:
            c.fail('directory-size', 6)
        return count, size
    return count


def directory(head, data, checksum):
    count, size = header(head, True)
    if zlib.crc32(head + data) != unpack('I', checksum)[0]:
        raise ProfileError('directory-crc', 'pack', 10 + size)
    c = Cursor(data, 'pack', 10)
    end = 14 + size
    entries = []
    previous = ''
    for _ in range(count):
        begin = c.pos
        name = c.name()
        if name <= previous:
            c.fail('name-order', begin)
        previous = name
        position = c.pos
        kind, offset, length, crc = c.fields('BIII')
        if kind not in (1, 2, 3):
            c.fail('type', position)
        size_check(kind, length, c, position + 5)
        if offset != end:
            c.fail('span', position + 1)
        if length % 4 or end + length + 36 > LIMIT:
            c.fail('body-size', position + 5)
        entries.append(Entry(name, kind, offset, length, crc))
        end += length
    c.end()
    return entries, end


def body(entry, data, entries=None):
    indexed = entries is not None
    c = Cursor(data, 'pack' if indexed else 'raw', entry.offset)
    if indexed and zlib.crc32(data) != entry.crc:
        c.fail('body-crc', 0)
    positions = []
    if entry.kind == 1:
        value = c.fields('9i')
    elif entry.kind == 2:
        count, = c.fields('H')
        if not 2 <= count <= 1024:
            c.fail('point-count', 0)
        if indexed:
            y, = c.fields('H')
            x = 0
            points = [(x, y)]
            previous = None
            while len(points) < count:
                position = c.pos
                repeat, dx, dy = c.fields('HHH')
                if (not repeat or not dx or (dx, dy) == previous or
                        len(points) + repeat > count or x + repeat * dx > 65535 or y + repeat * dy > 65535):
                    c.fail('run', position)
                previous = dx, dy
                points.extend((x + i * dx, y + i * dy) for i in range(1, repeat + 1))
                x, y = points[-1]
        else:
            points = [c.fields('HH') for _ in range(count)]
            for i, ((x, y), (xx, yy)) in enumerate(zip(points, points[1:]), 1):
                if x >= xx or y > yy:
                    c.fail('monotonicity', 2 + i * 4)
        if points[0][0] != 0 or points[-1][0] != 65535:
            c.fail('endpoint', 0)
        value = tuple(points)
    else:
        count, = c.fields('B')
        if count > 32:
            c.fail('operation-count', 0)
        ops = []
        for _ in range(count):
            start = c.pos
            opcode, = c.fields('B')
            if opcode not in (1, 2, 3):
                c.fail('opcode', start)
            names, offsets = [], []
            for _ in range(3 if opcode == 2 else 1):
                position = c.pos
                offsets.append(c.base + position)
                if indexed:
                    index, = c.fields('H')
                    if index >= len(entries):
                        c.fail('index', position)
                    names.append(entries[index].name)
                else:
                    names.append(c.name())
            ops.append((opcode, *names))
            positions.append(tuple(offsets))
        value = tuple(ops)
    c.end(indexed)
    return Tag(entry.kind, value, entry.offset), tuple(positions)


def serialize(tag, indices=None):
    if tag.kind == 1:
        data = pack('9i', *tag.data)
    elif tag.kind == 2:
        data = bytearray(pack('H', len(tag.data)))
        if indices is None:
            for x, y in tag.data:
                data.extend(pack('HH', x, y))
        else:
            data.extend(pack('H', tag.data[0][1]))
            diffs = ((b[0] - a[0], b[1] - a[1]) for a, b in zip(tag.data, tag.data[1:]))
            for (dx, dy), run in groupby(diffs):
                data.extend(pack('HHH', sum(1 for _ in run), dx, dy))
    else:
        data = bytearray([len(tag.data)])
        for opcode, *names in tag.data:
            data.append(opcode)
            for name in names:
                data.extend(name_bytes(name) if indices is None else pack('H', indices[name]))
    if indices is not None:
        data += b'\0' * (-len(data) % 4)
    return bytes(data)


def plan(root, kinds, load, role, limit=512, *, closure=False):
    steps = []
    active = set()
    cost = 0

    def visit(name, depth):
        nonlocal cost
        tag, positions = load(name)
        active.add(name)
        for (opcode, *names), offsets in zip(tag.data, positions):
            cost += 1
            if cost > limit:
                raise ProfileError('operation-budget', role, offsets[0])
            for target, offset in zip(names, offsets):
                if target not in kinds:
                    raise ProfileError('missing-reference', role, offset)
                if kinds[target] != opcode:
                    raise ProfileError('reference-type', role, offset)
                if opcode == 3:
                    if target in active:
                        raise ProfileError('cycle', role, offset)
                    if depth == 8:
                        raise ProfileError('depth', role, offset)
                    visit(target, depth + 1)
                elif closure:
                    load(target)
            if opcode != 3:
                steps.append((opcode, names))
        active.remove(name)

    visit(root, 0)
    return cost, steps


def validate_graph(kinds, pipelines, role):
    total = 0
    for name, kind in kinds.items():
        if kind == 3:
            cost, _ = plan(name, kinds, pipelines.__getitem__, role, min(512, 131072 - total))
            total += cost


def round_ratio(numerator, denominator):
    quotient, remainder = divmod(abs(numerator), denominator)
    result = quotient + (2 * remainder >= denominator)
    return -result if numerator < 0 else result


def evaluate(steps, tags, rgb):
    for opcode, names in steps:
        if opcode == 1:
            matrix = tags[names[0]].data
            rgb = tuple(max(0, min(65535, round_ratio(sum(matrix[row + j] * rgb[j]
                                                        for j in range(3)), 65536)))
                        for row in (0, 3, 6))
        else:
            output = []
            for name, x in zip(names, rgb):
                points = tags[name].data
                i = bisect.bisect_left(points, (x, -1))
                x1, y1 = points[i]
                if x == x1:
                    output.append(y1)
                else:
                    x0, y0 = points[i - 1]
                    output.append(y0 + round_ratio((x - x0) * (y1 - y0), x1 - x0))
            rgb = tuple(output)
    return rgb


def write_all(write, data):
    view = memoryview(data)
    while view:
        count = write(view[:BLOCK])
        if type(count) is not int or not 0 < count <= min(BLOCK, len(view)):
            raise OSError('invalid write progress')
        view = view[count:]


def blocks(stream):
    while True:
        chunk = stream.read(BLOCK)
        if chunk is None:
            raise OSError('read made no progress')
        if not chunk:
            return
        if len(chunk) > BLOCK:
            raise OSError('oversized read')
        yield chunk


def exact(stream, size, offset, role):
    result = bytearray()
    while len(result) < size:
        chunk = stream.read(min(BLOCK, size - len(result)))
        if not chunk:
            raise ProfileError('truncated', role, offset + len(result))
        if len(chunk) > size - len(result):
            raise ProfileError('io', role, offset + len(result))
        result.extend(chunk)
    return bytes(result)


class IndexedProfile:
    """Local reader. Caller owns a stable seekable stream."""
    def __init__(self, stream):
        self.stream = stream
        length = stream.seek(0, os.SEEK_END)
        if length > LIMIT:
            raise ProfileError('stream-size', 'pack', LIMIT)
        stream.seek(0)
        head = exact(stream, 10, 0, 'pack')
        _, size = header(head, True)
        data = exact(stream, size, 10, 'pack')
        crc = exact(stream, 4, 10 + size, 'pack')
        self.entries, end = directory(head, data, crc)
        if length < end + 36:
            raise ProfileError('truncated', 'pack', length)
        stream.seek(end)
        if exact(stream, 4, end, 'pack') != b'ICE1':
            raise ProfileError('footer', 'pack', end)
        if length > end + 36:
            raise ProfileError('trailing', 'pack', end + 36)
        self.index = {e.name: e for e in self.entries}
        self.kinds = {e.name: e.kind for e in self.entries}

    def prepare(self, name, pipeline=False):
        if name not in self.index:
            raise ProfileError('unknown-tag', 'query')
        if pipeline and self.kinds[name] != 3:
            raise ProfileError('reference-type', 'query')
        cache = {}
        points = 0

        def load(key):
            nonlocal points
            if key not in cache:
                entry = self.index[key]
                self.stream.seek(entry.offset)
                result = body(entry, exact(self.stream, entry.size, entry.offset, 'pack'), self.entries)
                if entry.kind == 2:
                    points += len(result[0].data)
                    if points > 65536:
                        raise ProfileError('point-budget', 'pack', entry.offset)
                cache[key] = result
            return cache[key]

        tag, _ = load(name)
        cost, steps = plan(name, self.kinds, load, 'pack', closure=True) if tag.kind == 3 else (0, [])
        return tag, cost, steps, {key: value[0] for key, value in cache.items()}

    def evaluate(self, name, rgb):
        """Validate a closure and transform one integer triple."""
        rgb = tuple(rgb)
        if len(rgb) != 3 or any(type(x) is not int or not 0 <= x <= 65535 for x in rgb):
            raise ProfileError('sample-domain', 'samples')
        _, _, steps, tags = self.prepare(name, pipeline=True)
        return evaluate(steps, tags, rgb)

    def tag(self, name):
        tag, _, _, tags = self.prepare(name)
        return {**tag.json(), 'name': name, 'scope': 'closure', 'tags': len(tags)}


class Session:
    """Push parser with synchronous provisional output and explicit finish/reset."""
    def __init__(self, mode, *, write=None, on_tag=None, profile=None, name=None):
        if mode not in ('encode', 'decode', 'apply'):
            raise ValueError('unknown mode')
        self.mode, self.profile, self.name = mode, profile, name
        self.role = {'encode': 'raw', 'decode': 'pack', 'apply': 'samples'}[mode]
        self.busy = False
        self.parser = None
        self.reset(write=write, on_tag=on_tag)

    def reset(self, *, write=None, on_tag=None):
        if self.busy:
            self.error = ProfileError('reentrant', self.role, self.offset)
            raise self.error
        self.close()
        self.state, self.error = 'open', None
        self.offset, self.output_size = 0, 0
        self.buffer = bytearray()
        self.input_hash = hashlib.sha256()
        self.output_hash = hashlib.sha256()
        self.write, self.on_tag = write, on_tag
        self.parser = self.samples() if self.mode == 'apply' else self.codec()
        self.busy = True
        try:
            self.request = next(self.parser)
        except BaseException as error:
            self.abort(error)
        finally:
            self.busy = False

    def close(self):
        if self.busy:
            self.error = ProfileError('reentrant', self.role, self.offset)
            raise self.error
        if self.parser is not None:
            self.parser.close()
            self.parser = None
        self.state = 'closed'

    def abort(self, error):
        self.error = error if isinstance(error, ProfileError) else ProfileError(
            'io' if isinstance(error, OSError) else 'callback', self.role, self.offset
        )
        self.parser.close()
        self.parser = None
        self.buffer.clear()
        self.state = 'failed'
        if self.error is error:
            raise self.error
        raise self.error from error

    def require_open(self):
        if self.busy:
            self.error = ProfileError('reentrant', self.role, self.offset)
            raise self.error
        if self.state != 'open':
            raise ProfileError('session-' + self.state, self.role, self.offset)

    def feed(self, chunk):
        self.require_open()
        self.busy = True
        try:
            view = memoryview(chunk).cast('B')
            while view:
                if self.request == 'eof':
                    raise ProfileError('trailing', self.role, self.offset)
                count = min(len(view), self.request - len(self.buffer), LIMIT - self.offset, BLOCK)
                if not count:
                    raise ProfileError('stream-size', self.role, self.offset)
                self.buffer.extend(view[:count])
                self.input_hash.update(view[:count])
                self.offset += count
                view = view[count:]
                if len(self.buffer) == self.request:
                    data = bytes(self.buffer)
                    self.buffer.clear()
                    self.request = self.parser.send(data)
                    if self.error:
                        raise self.error
        except BaseException as error:
            self.abort(error)
        finally:
            self.busy = False

    def finish(self):
        self.require_open()
        self.busy = True
        try:
            if self.request != 'eof' and (self.mode != 'apply' or self.buffer):
                raise ProfileError('truncated', self.role, self.offset)
            try:
                self.parser.send(None)
            except StopIteration as stop:
                if self.error:
                    raise self.error
                self.state = 'finished'
                return {**stop.value, 'sha256': self.output_hash.hexdigest(),
                        'input_sha256': self.input_hash.hexdigest(), 'bytes': self.output_size}
            raise RuntimeError('parser did not finish')
        except BaseException as error:
            self.abort(error)
        finally:
            self.busy = False

    def emit(self, data):
        if self.output_size + len(data) > LIMIT:
            raise ProfileError('output-size', self.role, self.offset)
        if self.write is not None:
            write_all(self.write, data)
            if self.error:
                raise self.error
        self.output_hash.update(data)
        self.output_size += len(data)

    def samples(self):
        _, cost, steps, tags = self.profile.prepare(self.name, pipeline=True)
        count = 0
        while (data := (yield 6)) is not None:
            count += 1
            if count > 16384 or count * cost > 1 << 22:
                raise ProfileError('sample-budget', self.role, self.offset - 6)
            self.emit(pack('HHH', *evaluate(steps, tags, unpack('HHH', data))))
        return {'scope': 'closure', 'samples': count, 'tags': len(tags), 'operations': count * cost}

    def codec(self):
        indexed = self.mode == 'decode'
        head = yield 10 if indexed else 6
        if indexed:
            count, size = header(head, True)
            data = (yield size) if size else b''
            crc = yield 4
            entries, _ = directory(head, data, crc)
            self.emit(b'ICR1' + pack('H', count))
        else:
            count = header(head, False)
            entries = []
        kinds, pipelines = {}, {}
        previous = ''
        points = 0
        digest = hashlib.sha256()
        if indexed:
            digest.update(head + data + crc)
        with (nullcontext() if indexed else tempfile.TemporaryFile()) as spool:
            for index in range(count):
                if indexed:
                    entry = entries[index]
                else:
                    start = self.offset
                    size, = unpack('B', (yield 1))
                    if not 1 <= size <= 31:
                        raise ProfileError('name', self.role, start)
                    descriptor = bytes([size]) + (yield size + 5)
                    c = Cursor(descriptor, self.role, start)
                    name = c.name()
                    if name <= previous:
                        c.fail('name-order', 0)
                    previous = name
                    kind, length = c.fields('BI')
                    size_check(kind, length, c, size + 2)
                    if self.offset + length > LIMIT:
                        c.fail('stream-size', size + 2)
                    entry = Entry(name, kind, self.offset, length)
                    entries.append(entry)
                data = yield entry.size
                tag, positions = body(entry, data, entries if indexed else None)
                kinds[entry.name] = entry.kind
                if entry.kind == 2:
                    points += len(tag.data)
                    if points > 65536:
                        raise ProfileError('point-budget', self.role, entry.offset)
                if entry.kind == 3:
                    pipelines[entry.name] = tag, positions
                if indexed:
                    digest.update(data)
                    raw = serialize(tag)
                    self.emit(name_bytes(entry.name) + pack('BI', entry.kind, len(raw)) + raw)
                    if self.on_tag is not None:
                        self.on_tag(entry.name, tag)
                        if self.error:
                            raise self.error
                elif entry.kind != 3:
                    compressed = serialize(tag, {})
                    entries[index] = Entry(entry.name, entry.kind, spool.tell(), len(compressed), zlib.crc32(compressed))
                    write_all(spool.write, compressed)
            if indexed:
                end = self.offset
                footer = yield 4
                if footer != b'ICE1':
                    raise ProfileError('footer', self.role, end)
                digest.update(footer)
                if (yield 32) != digest.digest():
                    raise ProfileError('sha256', self.role, end + 4)
            yield 'eof'
            validate_graph(kinds, pipelines, self.role)
            if not indexed:
                self.publish_pack(entries, pipelines, spool)
        return {'scope': 'full', 'tags': count, 'points': points}

    def publish_pack(self, entries, pipelines, spool):
        indices = {entry.name: i for i, entry in enumerate(entries)}
        for index, entry in enumerate(entries):
            if entry.kind == 3:
                compressed = serialize(pipelines[entry.name][0], indices)
                entries[index] = Entry(entry.name, entry.kind, spool.tell(), len(compressed), zlib.crc32(compressed))
                write_all(spool.write, compressed)
        size = sum(len(entry.name) + 14 for entry in entries)
        offset = 14 + size
        toc = bytearray(b'ICP1' + pack('HI', len(entries), size))
        for entry in entries:
            toc.extend(name_bytes(entry.name) + pack('BIII', entry.kind, offset, entry.size, entry.crc))
            offset += entry.size
        if offset + 36 > LIMIT:
            raise ProfileError('output-size', self.role, self.offset)
        toc.extend(pack('I', zlib.crc32(toc)))
        self.emit(toc)
        for entry in entries:
            spool.seek(entry.offset)
            self.emit(exact(spool, entry.size, entry.offset, 'spool'))
        self.emit(b'ICE1')
        self.emit(self.output_hash.digest())


def run_session(session, stream):
    try:
        try:
            for data in blocks(stream):
                session.feed(data)
        except (OSError, ProfileError) as error:
            if session.state == 'open':
                session.abort(error)
            raise
        return session.finish()
    finally:
        if session.state == 'open':
            session.close()

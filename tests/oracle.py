"""Independent fixture writer, whole-buffer reader and slow rational interpreter."""
from fractions import Fraction
from hashlib import sha256
from zlib import crc32


def le(n, width):
    return n.to_bytes(width, 'little', signed=n < 0)


def named(name):
    return bytes([len(name)]) + name.encode('ascii')


def raw(tags):
    result = bytearray(b'ICR1' + le(len(tags), 2))
    for name, (kind, value) in sorted(tags.items()):
        if kind == 1:
            data = b''.join(le(x, 4) for x in value)
        elif kind == 2:
            data = le(len(value), 2) + b''.join(le(x, 2) + le(y, 2) for x, y in value)
        else:
            data = bytes([len(value)]) + b''.join(bytes([op]) + b''.join(map(named, args))
                                                   for op, *args in value)
        result.extend(named(name) + bytes([kind]) + le(len(data), 4) + data)
    return bytes(result)


def container(bodies, offsets=None):
    directory = bytearray()
    offset = 14 + sum(len(key) + 14 for key in bodies)
    for key, (kind, data) in sorted(bodies.items()):
        location = offsets.get(key, offset) if offsets else offset
        directory.extend(named(key) + bytes([kind]) + le(location, 4) + le(len(data), 4) + le(crc32(data), 4))
        offset += len(data)
    head = b'ICP1' + le(len(bodies), 2) + le(len(directory), 4) + directory
    data = head + le(crc32(head), 4) + b''.join(value[1] for _, value in sorted(bodies.items())) + b'ICE1'
    return data + sha256(data).digest()


def read_pack(data):
    def num(blob, offset, length, signed=False):
        return int.from_bytes(blob[offset:offset + length], 'little', signed=signed)

    assert data[:4] == b'ICP1' and data[-36:-32] == b'ICE1'
    assert sha256(data[:-32]).digest() == data[-32:]
    tail = 10 + num(data, 6, 4)
    assert crc32(data[:tail]) == num(data, tail, 4)
    pos, end = 10, tail + 4
    rows = []
    for _ in range(num(data, 4, 2)):
        width = data[pos]
        key = data[pos + 1:pos + 1 + width].decode('ascii')
        pos += width + 1
        kind = data[pos]
        off, size, check = [num(data, pos + j, 4) for j in (1, 5, 9)]
        assert off == end and size % 4 == 0
        blob = data[off:off + size]
        assert crc32(blob) == check
        rows.append((key, kind, blob))
        pos += 13
        end += size
    assert pos == tail and end == len(data) - 36
    names = [item[0] for item in rows]
    assert names == sorted(set(names))
    result = {}
    for key, kind, blob in rows:
        if kind == 1:
            item = tuple(num(blob, i, 4, True) for i in range(0, 36, 4))
            used = 36
        elif kind == 2:
            points = [(0, num(blob, 2, 2))]
            count = num(blob, 0, 2)
            used, previous = 4, None
            while len(points) < count:
                repeat, dx, dy = [num(blob, used + i, 2) for i in (0, 2, 4)]
                assert repeat > 0 and dx > 0 and previous != (dx, dy)
                previous = dx, dy
                for _ in range(repeat):
                    x, y = points[-1]
                    points.append((x + dx, y + dy))
                used += 6
            assert len(points) == count and points[-1][0] == 65535
            item = tuple(points)
        else:
            used = 1
            operations = []
            for _ in range(blob[0]):
                op = blob[used]
                used += 1
                args = []
                for _ in range(3 if op == 2 else 1):
                    args.append(names[num(blob, used, 2)])
                    used += 2
                operations.append((op, *args))
            item = tuple(operations)
        assert blob[used:] == bytes(-used % 4)
        result[key] = kind, item
    return result


def nearest(value):
    rounded = int(abs(value) + Fraction(1, 2))
    return -rounded if value < 0 else rounded


def curve(points, x):
    for (a, b), (c, d) in zip(points, points[1:]):
        if x <= c:
            return b + nearest(Fraction((x - a) * (d - b), c - a))
    raise AssertionError('sample out of domain')


def evaluate(tags, root, rgb):
    for op, *args in tags[root][1]:
        if op == 1:
            matrix = tags[args[0]][1]
            rgb = tuple(min(65535, max(0, nearest(Fraction(sum(a * b for a, b in zip(matrix[i:i + 3], rgb)), 65536))))
                        for i in range(0, 9, 3))
        elif op == 2:
            rgb = tuple(curve(tags[name][1], value) for name, value in zip(args, rgb))
        else:
            rgb = evaluate(tags, args[0], rgb)
    return rgb

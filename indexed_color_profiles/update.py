"""Offline single-pipeline update: merge a donor closure into an in-service ICP1."""
import hashlib
import io
import itertools
import zlib

from .core import ProfileError, Session, Tag, name_bytes, pack, run_session, serialize, write_all

ALPHABET = 'abcdefghijklmnopqrstuvwxyz0123456789'


def compress_points(points):
    """Merge maximal runs of collinear adjacent segments.

    Segments that share one rational slope interpolate identically through a
    single span, so every u16 input keeps the exact same integer output.
    """
    points = tuple(points)
    if len(points) <= 2:
        return points
    kept = [points[0]]
    pdx = points[1][0] - points[0][0]
    pdy = points[1][1] - points[0][1]
    for index in range(1, len(points) - 1):
        x, y = points[index]
        dx = points[index + 1][0] - x
        dy = points[index + 1][1] - y
        if dy * pdx != pdy * dx:
            kept.append((x, y))
            pdx, pdy = dx, dy
    kept.append(points[-1])
    return tuple(kept)


def fresh_names(taken):
    """Yield shortest available legal names, deterministically."""
    length = 1
    while True:
        for combo in itertools.product(ALPHABET, repeat=length):
            candidate = ''.join(combo)
            if candidate not in taken:
                taken.add(candidate)
                yield candidate
        length += 1


def load_pack(stream, role):
    """Fully validate one ICP1 stream; input errors are re-issued under `role`."""
    tags = {}
    session = Session('decode', on_tag=lambda name, tag: tags.__setitem__(name, tag))
    try:
        summary = run_session(session, stream)
    except ProfileError as error:
        if error.role == 'pack':
            raise ProfileError(error.category, role, error.offset) from error
        raise
    except OSError as error:
        raise ProfileError('io', role, session.offset) from error
    return tags, summary


def merge_tags(service, donor, name):
    """Combine both tag maps: the donor's `name` closure replaces the in-service one.

    Every other in-service pipeline keeps its in-service meaning, including
    callers of the replaced pipeline. Donor closure members keep their own
    reference meaning under fresh internal names where the originals collide.
    """
    for role, tags in (('service', service), ('donor', donor)):
        if name not in tags:
            raise ProfileError('unknown-tag', role)
        if tags[name].kind != 3:
            raise ProfileError('reference-type', role)
    taken = set(service) | set(donor)
    fresh = fresh_names(taken)
    leaf_ops = []
    leaves = []
    leaf_seen = set()
    reached = set()

    def expand(pipeline):
        reached.add(pipeline)
        for op in donor[pipeline].data:
            if op[0] == 3:
                expand(op[1])
            else:
                leaf_ops.append(op)
                for target in op[1:]:
                    if target not in leaf_seen:
                        leaf_seen.add(target)
                        leaves.append(target)

    expand(name)
    out = {}
    for key, tag in service.items():
        out[key] = (tag.kind, compress_points(tag.data) if tag.kind == 2 else tag.data)
    callers = [key for key, tag in service.items()
               if key != name and tag.kind == 3 and any(name in op[1:] for op in tag.data)]
    if callers:
        renamed = next(fresh)
        out[renamed] = out.pop(name)
        for caller in callers:
            kind, data = out[caller]
            out[caller] = (kind, tuple((op[0],) + tuple(renamed if target == name else target
                                                        for target in op[1:]) for op in data))
    else:
        del out[name]
    by_content = {}
    for key, (kind, data) in out.items():
        if kind != 3:
            by_content.setdefault((kind, data), key)
    leaf_map = {}
    for key in sorted(leaves):
        tag = donor[key]
        content = (tag.kind, compress_points(tag.data) if tag.kind == 2 else tag.data)
        if content in by_content:
            leaf_map[key] = by_content[content]
            continue
        target = key if key not in out else next(fresh)
        out[target] = content
        by_content[content] = target
        leaf_map[key] = target
    if len(leaf_ops) <= 32:
        out[name] = (3, tuple((op[0],) + tuple(leaf_map[target] for target in op[1:])
                              for op in leaf_ops))
    else:
        pipeline_map = {name: name}
        for key in sorted(reached - {name}):
            pipeline_map[key] = key if key not in out else next(fresh)
        for key in reached:
            ops = []
            for op in donor[key].data:
                if op[0] == 3:
                    ops.append((3, pipeline_map[op[1]]))
                else:
                    ops.append((op[0],) + tuple(leaf_map[target] for target in op[1:]))
            out[pipeline_map[key]] = (3, tuple(ops))
    return out


def build_pack(tags):
    """Serialize a name -> (kind, data) map into a complete ICP1 stream."""
    names = sorted(tags)
    indices = {name: index for index, name in enumerate(names)}
    bodies = [serialize(Tag(tags[name][0], tags[name][1], 0), indices) for name in names]
    size = sum(len(name) + 14 for name in names)
    toc = bytearray(b'ICP1' + pack('HI', len(names), size))
    offset = 14 + size
    for name, data in zip(names, bodies):
        toc.extend(name_bytes(name) + pack('BIII', tags[name][0], offset, len(data), zlib.crc32(data)))
        offset += len(data)
    toc.extend(pack('I', zlib.crc32(toc)))
    result = bytearray(toc)
    for data in bodies:
        result.extend(data)
    result.extend(b'ICE1')
    result.extend(hashlib.sha256(result).digest())
    return bytes(result)


def publish_update(service, donor, name, write):
    """Validate both packs, merge `name` from donor into service, emit one ICP1 pack."""
    service_tags, service_summary = load_pack(service, 'service')
    donor_tags, donor_summary = load_pack(donor, 'donor')
    data = build_pack(merge_tags(service_tags, donor_tags, name))
    try:
        summary = run_session(Session('decode'), io.BytesIO(data))
    except ProfileError as error:
        raise ProfileError(error.category, 'output', error.offset) from error
    write_all(write, data)
    return {'scope': 'full', 'name': name, 'tags': summary['tags'], 'points': summary['points'],
            'service_sha256': service_summary['input_sha256'],
            'donor_sha256': donor_summary['input_sha256'],
            'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}

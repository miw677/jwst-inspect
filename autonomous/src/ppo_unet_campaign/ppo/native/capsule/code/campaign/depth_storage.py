"""Versioned lossless depth arrays; new files are exclusive, legacy NPZ is read-only.

save_depth(path, depth) -> provenance dict
load_depth(path, *, max_array_bytes=256 MiB) -> C-contiguous float32 ndarray

Depth meaning/units are caller metadata. No numeric value, NaN payload or pixel is
changed. The encoded-file hash and decoded-array hash are distinct identities.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import zlib
import numpy as np

MAGIC = b'JWDEPTH1'
FORMAT = 'jwst-depth-delta-byte-zlib-v1'
MAX_HEADER_BYTES = 4096
DEFAULT_MAX_ARRAY_BYTES = 256 * 1024 * 1024
MAX_AXIS = 16384


class DepthStorageError(ValueError):
    """Malformed, unsupported, oversized or corrupted depth storage."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _dimensions(shape, dtype, limit):
    if type(limit) is not int or not 4 <= limit <= 1024**3:
        raise DepthStorageError('max_array_bytes must be an integer in [4, 1 GiB]')
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2 or
        any(type(x) is not int or not 1 <= x <= MAX_AXIS for x in shape)):
        raise DepthStorageError('Expected two positive image dimensions, each <=16384')
    if dtype not in ('<f4', '>f4'):
        raise DepthStorageError('Only explicit-endian IEEE float32 is supported')
    nbytes = shape[0] * shape[1] * 4
    if nbytes > limit:
        raise DepthStorageError('Depth array exceeds byte limit')
    return nbytes


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DepthStorageError('Duplicate header key')
        result[key] = value
    return result


def save_depth(path, depth, *, max_array_bytes=DEFAULT_MAX_ARRAY_BYTES):
    """Create a deterministic new depth file; never overwrite an existing path.

    No directories are created. Exclusive creation happens only after encoding.
    If an I/O failure leaves a partial file, it is retained and the error raised;
    the loader rejects it. Caller may choose a new output path for retry.
    """
    if not isinstance(depth, np.ndarray):
        raise DepthStorageError('depth must be a numpy ndarray')
    nbytes = _dimensions(depth.shape, depth.dtype.str, max_array_bytes)
    array = np.ascontiguousarray(depth)
    raw = array.tobytes()
    word_dtype = array.dtype.str.replace('f', 'u')
    words = array.view(word_dtype).astype('<u4', copy=True)
    original = words[:, :-1].copy()
    words[:, 1:] -= original
    shuffled = words.view(np.uint8).reshape(-1, 4).T.copy().tobytes()
    payload = zlib.compress(shuffled, level=6)
    header = dict(format=FORMAT, dtype=array.dtype.str, shape=list(array.shape),
                  raw_bytes=nbytes, raw_sha256=_sha(raw),
                  transform='row-uint32-delta-mod2^32-byte-shuffle-le',
                  compression='zlib', compression_level=6)
    encoded_header = json.dumps(header, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')
    blob = MAGIC + struct.pack('<I', len(encoded_header)) + encoded_header + payload
    with Path(path).open('xb') as stream:
        stream.write(blob)
        stream.flush()
    return dict(format=FORMAT, dtype=array.dtype.str, shape=list(array.shape),
                raw_bytes=nbytes, raw_sha256=header['raw_sha256'],
                encoded_bytes=len(blob), encoded_sha256=_sha(blob))


def _load_legacy(path, limit):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) != 1 or entries[0].filename != 'depth_m.npy':
            raise DepthStorageError('Legacy archive must contain only depth_m.npy')
        entry = entries[0]
        if entry.file_size > limit + MAX_HEADER_BYTES or entry.flag_bits & 1:
            raise DepthStorageError('Oversized or encrypted legacy member')
        with archive.open(entry) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=MAX_HEADER_BYTES)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=MAX_HEADER_BYTES)
            else:
                raise DepthStorageError('Unsupported legacy NPY version')
            nbytes = _dimensions(shape, dtype.str, limit)
            if entry.file_size - stream.tell() != nbytes:
                raise DepthStorageError('Legacy member size does not match array')
            raw = stream.read(nbytes + 1)
            if len(raw) != nbytes:
                raise DepthStorageError('Truncated legacy array')
    return np.array(np.frombuffer(raw, dtype=dtype).reshape(shape, order='F' if fortran else 'C'), order='C', copy=True)


def load_depth(path, *, max_array_bytes=DEFAULT_MAX_ARRAY_BYTES):
    """Read versioned storage or original single-depth_m NPZ, with strict bounds.

    Returns a writable C-order array with its original endian float32 dtype.
    Header SHA protects exact decoded bytes; it does not authenticate provenance.
    """
    _dimensions((1, 1), '<f4', max_array_bytes)
    path = Path(path)
    try:
        if path.stat().st_size > max_array_bytes + 1024 * 1024:
            raise DepthStorageError('Encoded file exceeds byte limit')
        with path.open('rb') as stream:
            magic = stream.read(8)
            if magic.startswith(b'PK\x03\x04'):
                return _load_legacy(path, max_array_bytes)
            if magic != MAGIC:
                raise DepthStorageError('Unknown depth format')
            size_bytes = stream.read(4)
            if len(size_bytes) != 4:
                raise DepthStorageError('Truncated header length')
            header_size = struct.unpack('<I', size_bytes)[0]
            if not 1 <= header_size <= MAX_HEADER_BYTES:
                raise DepthStorageError('Invalid header length')
            encoded_header = stream.read(header_size)
            if len(encoded_header) != header_size:
                raise DepthStorageError('Truncated header')
            header = json.loads(encoded_header.decode('ascii'), object_pairs_hook=_no_duplicates)
            fields = {'format', 'dtype', 'shape', 'raw_bytes', 'raw_sha256', 'transform', 'compression', 'compression_level'}
            if not isinstance(header, dict) or set(header) != fields:
                raise DepthStorageError('Unexpected header fields')
            if (header['format'] != FORMAT or header['compression'] != 'zlib' or
                type(header['compression_level']) is not int or header['compression_level'] != 6 or
                header['transform'] != 'row-uint32-delta-mod2^32-byte-shuffle-le'):
                raise DepthStorageError('Unsupported depth encoding')
            nbytes = _dimensions(header['shape'], header['dtype'], max_array_bytes)
            digest = header['raw_sha256']
            if (type(header['raw_bytes']) is not int or header['raw_bytes'] != nbytes or
                not isinstance(digest, str) or len(digest) != 64 or
                any(c not in '0123456789abcdef' for c in digest)):
                raise DepthStorageError('Invalid raw byte identity')
            payload = stream.read(max_array_bytes + 1024 * 1024 + 1)
        decoder = zlib.decompressobj()
        shuffled = decoder.decompress(payload, nbytes + 1)
        if len(shuffled) != nbytes or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise DepthStorageError('Truncated, trailing or oversized compressed payload')
        words = np.frombuffer(shuffled, np.uint8).reshape(4, -1).T.copy().reshape(-1).view('<u4').reshape(header['shape'])
        words = np.add.accumulate(words, axis=1, dtype=np.uint32)
        array = words.astype(header['dtype'].replace('f', 'u'), copy=False).view(header['dtype'])
        if _sha(array.tobytes()) != digest:
            raise DepthStorageError('Decoded array SHA256 mismatch')
        return array
    except (OSError, FileNotFoundError):
        raise
    except DepthStorageError:
        raise
    except (ValueError, TypeError, KeyError, EOFError, OverflowError, zlib.error, zipfile.BadZipFile) as error:
        raise DepthStorageError('Malformed depth file: ' + str(error)) from error

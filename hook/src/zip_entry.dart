// Extracts one file from a zip archive on an HTTP server without downloading
// the whole archive. The NuGet packages are large (the CPU package holds the
// libraries of every platform, about 180 MB), but the server answers range
// requests, so only the central directory and the one entry are fetched.
// A server that ignores ranges gets the whole archive downloaded once instead.
//
// The caller checks the SHA-256 of the result; the transport is not trusted.
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';

/// Thrown when a download or an archive is not what the hook expects.
final class FetchException implements Exception {
  FetchException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Writes [entry] of the zip archive at [url] to [destination] and returns
/// the SHA-256 (lowercase hex) of what was written. [scratch] holds the whole
/// archive if the server does not support range requests.
Future<String> extractZipEntry({
  required HttpClient client,
  required Uri url,
  required String entry,
  required File destination,
  required Directory scratch,
}) async {
  var source = await _RangeSource.open(client, url, scratch);
  try {
    final tailLength = source.length < 65557 ? source.length : 65557;
    final tail = await source.read(source.length - tailLength, tailLength);
    final eocd = _findEndOfCentralDirectory(tail);
    final cdSize = _u32(tail, eocd + 12);
    final cdOffset = _u32(tail, eocd + 16);
    if (cdOffset == 0xffffffff) throw FetchException('$url: zip64 archives are not supported');
    final tailStart = source.length - tailLength;
    final directory = cdOffset >= tailStart
        ? Uint8List.sublistView(tail, cdOffset - tailStart, cdOffset - tailStart + cdSize)
        : await source.read(cdOffset, cdSize);
    final found = _findEntry(directory, entry);
    if (found == null) throw FetchException('$url has no entry $entry');

    final local = await source.read(found.localHeaderOffset, 30);
    if (_u32(local, 0) != 0x04034b50) throw FetchException('$url: bad local header for $entry');
    final dataStart = found.localHeaderOffset + 30 + _u16(local, 26) + _u16(local, 28);

    var data = source.stream(dataStart, found.compressedSize);
    switch (found.method) {
      case 0:
        break;
      case 8:
        data = ZLibDecoder(raw: true).bind(data);
      default:
        throw FetchException('$url: $entry uses unsupported compression method ${found.method}');
    }

    final digest = _DigestSink();
    final hasher = sha256.startChunkedConversion(digest);
    final partial = File('${destination.path}.part');
    await partial.parent.create(recursive: true);
    final out = partial.openWrite();
    var written = 0;
    try {
      await for (final chunk in data) {
        hasher.add(chunk);
        out.add(chunk);
        written += chunk.length;
      }
    } finally {
      await out.close();
    }
    hasher.close();
    if (written != found.uncompressedSize) {
      await partial.delete();
      throw FetchException('$url: $entry came out as $written bytes, expected ${found.uncompressedSize}');
    }
    if (destination.existsSync()) await destination.delete();
    await partial.rename(destination.path);
    return digest.value.toString();
  } finally {
    await source.close();
  }
}

final class _DigestSink implements Sink<Digest> {
  late Digest value;

  @override
  void add(Digest data) => value = data;

  @override
  void close() {}
}

int _u16(Uint8List b, int o) => b[o] | (b[o + 1] << 8);

int _u32(Uint8List b, int o) => b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24);

int _findEndOfCentralDirectory(Uint8List tail) {
  for (var i = tail.length - 22; i >= 0; i--) {
    if (_u32(tail, i) == 0x06054b50) return i;
  }
  throw FetchException('not a zip archive (no end of central directory)');
}

final class _Entry {
  _Entry(this.method, this.compressedSize, this.uncompressedSize, this.localHeaderOffset);

  final int method;
  final int compressedSize;
  final int uncompressedSize;
  final int localHeaderOffset;
}

_Entry? _findEntry(Uint8List directory, String name) {
  var o = 0;
  while (o + 46 <= directory.length && _u32(directory, o) == 0x02014b50) {
    final nameLength = _u16(directory, o + 28);
    final extraLength = _u16(directory, o + 30);
    final commentLength = _u16(directory, o + 32);
    final entryName = String.fromCharCodes(directory, o + 46, o + 46 + nameLength);
    if (entryName == name) {
      return _Entry(
        _u16(directory, o + 10),
        _u32(directory, o + 20),
        _u32(directory, o + 24),
        _u32(directory, o + 42),
      );
    }
    o += 46 + nameLength + extraLength + commentLength;
  }
  return null;
}

/// Byte ranges of a remote file, or of a local copy when the server ignores
/// range requests.
final class _RangeSource {
  _RangeSource._(this._client, this._url, this.length, this._local);

  final HttpClient _client;
  final Uri _url;
  final int length;
  final RandomAccessFile? _local;

  static Future<_RangeSource> open(HttpClient client, Uri url, Directory scratch) async {
    final request = await client.getUrl(url);
    request.headers.set(HttpHeaders.rangeHeader, 'bytes=0-0');
    final response = await request.close();
    if (response.statusCode == HttpStatus.partialContent) {
      await response.drain<void>();
      final range = response.headers.value(HttpHeaders.contentRangeHeader) ?? '';
      final total = int.tryParse(range.substring(range.lastIndexOf('/') + 1));
      if (total == null) throw FetchException('$url: unexpected Content-Range "$range"');
      return _RangeSource._(client, url, total, null);
    }
    if (response.statusCode != HttpStatus.ok) {
      await response.drain<void>();
      throw FetchException('$url: HTTP ${response.statusCode}');
    }
    // No range support: keep the whole archive.
    await scratch.create(recursive: true);
    final file = File.fromUri(scratch.uri.resolve('archive.zip'));
    await response.pipe(file.openWrite());
    final local = await file.open();
    return _RangeSource._(client, url, await local.length(), local);
  }

  Future<Uint8List> read(int start, int count) async {
    final builder = BytesBuilder(copy: false);
    await stream(start, count).forEach(builder.add);
    final bytes = builder.takeBytes();
    if (bytes.length != count) throw FetchException('$_url: short read at $start');
    return bytes;
  }

  Stream<List<int>> stream(int start, int count) async* {
    if (count == 0) return;
    final local = _local;
    if (local != null) {
      await local.setPosition(start);
      var left = count;
      while (left > 0) {
        final chunk = await local.read(left < 1 << 20 ? left : 1 << 20);
        if (chunk.isEmpty) throw FetchException('$_url: archive ended early');
        left -= chunk.length;
        yield chunk;
      }
      return;
    }
    final request = await _client.getUrl(_url);
    request.headers.set(HttpHeaders.rangeHeader, 'bytes=$start-${start + count - 1}');
    final response = await request.close();
    if (response.statusCode != HttpStatus.partialContent) {
      await response.drain<void>();
      throw FetchException('$_url: HTTP ${response.statusCode} for a range request');
    }
    yield* response;
  }

  Future<void> close() async => _local?.close();
}

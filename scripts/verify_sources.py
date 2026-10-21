#!/usr/bin/env python3
"""Verify the reviewed source export; optionally compare the original ZIP archives."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from zipfile import BadZipFile, ZipFile


LANGUAGES = ('swift', 'cpp', 'python', 'javascript', 'rust', 'go')
FORBIDDEN_PARTS = {
    '.git', '.venv', 'venv', 'node_modules', '__pycache__', '.build',
    'build', 'dist', 'target', '.cache', '.mypy_cache', '.ruff_cache',
}
FORBIDDEN_SUFFIXES = {
    '.onnx', '.mlmodel', '.mlmodelc', '.mlpackage', '.pt', '.pth', '.safetensors',
    '.o', '.a', '.so', '.dylib', '.dll', '.exe', '.wasm', '.pyc', '.zip',
}


@dataclass(frozen=True)
class SourceFile:
    path: str
    archive_entry: str
    sha256: str
    size: int
    mode: int


@dataclass(frozen=True)
class Track:
    language: str
    archive: str
    sha256: str
    files: tuple[SourceFile, ...]


def require_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f'Invalid {label}: expected nonempty text')

    return value


def safe_path(value: object) -> str:
    path = require_text(value, 'path')
    parts = path.split('/')
    if '\\' in path or ':' in path or any(ord(char) < 32 for char in path):
        raise ValueError(f'Unsafe path: {path!r}')
    if any(part in ('', '.', '..') for part in parts):
        raise ValueError(f'Unsafe path: {path!r}')
    if any(part in FORBIDDEN_PARTS for part in parts):
        raise ValueError(f'Forbidden artifact path: {path}')
    if Path(path).suffix.lower() in FORBIDDEN_SUFFIXES:
        raise ValueError(f'Forbidden artifact path: {path}')

    return path


def require_hash(value: object) -> str:
    digest = require_text(value, 'SHA-256')
    if not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Invalid SHA-256')

    return digest


def read_manifest(root: Path) -> tuple[Track, ...]:
    path = root / 'source-manifest.json'
    if path.is_symlink():
        raise ValueError('Manifest must not be a symlink')

    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
        raise ValueError('Unsupported source manifest')
    if manifest.get('website_repository') != 'https://github.com/silvergrund/BadBobAstro':
        raise ValueError('Unexpected website repository')
    commit = require_text(manifest.get('website_commit'), 'website commit')
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('Invalid website commit')
    if manifest.get('archive_directory') != 'public/examples':
        raise ValueError('Unexpected archive directory')

    raw_tracks = manifest.get('tracks')
    if not isinstance(raw_tracks, list) or len(raw_tracks) != len(LANGUAGES):
        raise ValueError('Manifest must contain exactly six language tracks')

    tracks = []
    seen_paths = set()
    for raw in raw_tracks:
        if not isinstance(raw, dict) or raw.get('language') not in LANGUAGES:
            raise ValueError('Invalid language track')

        language = require_text(raw.get('language'), 'language')
        archive = require_text(raw.get('archive'), 'archive')
        if archive != f'badbob-playground-{language}.zip':
            raise ValueError('Unexpected archive filename')

        raw_files = raw.get('files')
        if not isinstance(raw_files, list) or not raw_files:
            raise ValueError(f'No source files for {language}')

        files = []
        for item in raw_files:
            if not isinstance(item, dict):
                raise ValueError('Invalid source entry')

            path = safe_path(item.get('path'))
            if not path.startswith(f'{language}/') or path.casefold() in seen_paths:
                raise ValueError(f'Duplicate or wrong-language source path: {path}')

            entry = safe_path(item.get('archive_entry'))
            if entry != f'badbob-playground-{language}/{path.split("/", 1)[1]}':
                raise ValueError(f'Archive entry does not match source path: {path}')

            size = item.get('size')
            mode = item.get('mode')
            if type(size) is not int or size < 0 or mode not in ('0644', '0755'):
                raise ValueError(f'Invalid source size or mode: {path}')

            files.append(SourceFile(path, entry, require_hash(item.get('sha256')), size, int(mode, 8)))
            seen_paths.add(path.casefold())

        paths = {source.path for source in files}
        if not {f'{language}/README.md', f'{language}/LICENSE'} <= paths:
            raise ValueError(f'Missing required README/license in {language} manifest')
        if language == 'javascript' and not {
            'javascript/public/notices/onnxruntime-LICENSE.txt',
            'javascript/public/notices/onnxruntime-ThirdPartyNotices.txt',
        } <= paths:
            raise ValueError('Missing JavaScript third-party notices in manifest')

        tracks.append(Track(language, archive, require_hash(raw.get('sha256')), tuple(files)))

    if {track.language for track in tracks} != set(LANGUAGES):
        raise ValueError('Duplicate or missing language tracks')

    return tuple(tracks)


def collect_source_files(root: Path, directory: Path) -> set[str]:
    relative = directory.relative_to(root).as_posix()
    if directory.is_symlink():
        raise ValueError(f'Symlink is not allowed: {relative}')
    if not directory.exists():
        return set()
    if not directory.is_dir():
        raise ValueError(f'Expected source directory: {relative}')

    files = set()
    for child in directory.iterdir():
        path = child.relative_to(root).as_posix()
        if child.is_symlink():
            raise ValueError(f'Symlink is not allowed: {path}')
        if child.is_dir():
            files.update(collect_source_files(root, child))
            continue
        if not stat.S_ISREG(child.stat().st_mode):
            raise ValueError(f'Not a regular source file: {path}')

        files.add(path)

    return files


def verify_export(root: Path, tracks: tuple[Track, ...]) -> int:
    expected = {source.path for track in tracks for source in track.files}
    actual = set()
    for language in LANGUAGES:
        actual.update(collect_source_files(root, root / language))

    missing = expected - actual
    unexpected = actual - expected
    if missing:
        raise ValueError('Missing source files: ' + ', '.join(sorted(missing)))
    if unexpected:
        raise ValueError('Unexpected source files: ' + ', '.join(sorted(unexpected)))

    for track in tracks:
        for source in track.files:
            path = root / source.path
            data = path.read_bytes()
            if len(data) != source.size or hashlib.sha256(data).hexdigest() != source.sha256:
                raise ValueError(f'Content mismatch: {source.path}')
            if os.name == 'posix' and stat.S_IMODE(path.stat().st_mode) != source.mode:
                raise ValueError(f'Mode mismatch: {source.path}')

    return len(expected)


def verify_archive(directory: Path, track: Track) -> None:
    path = directory / track.archive
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Archive is missing or unsafe: {track.archive}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != track.sha256:
        raise ValueError(f'Archive hash mismatch: {track.archive}')

    expected = {source.archive_entry: source for source in track.files}
    seen = set()
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            name = safe_path(entry.filename)
            if name in seen or name not in expected:
                raise ValueError(f'Duplicate or unlisted archive entry: {name}')

            source = expected[name]
            mode = entry.external_attr >> 16
            if entry.flag_bits & 1 or not stat.S_ISREG(mode):
                raise ValueError(f'Unsafe archive entry: {name}')
            if stat.S_IMODE(mode) != source.mode:
                raise ValueError(f'Archive mode mismatch: {name}')

            data = archive.read(entry)
            if len(data) != source.size or hashlib.sha256(data).hexdigest() != source.sha256:
                raise ValueError(f'Archive content mismatch: {name}')

            seen.add(name)

    if seen != set(expected):
        raise ValueError(f'Missing archive entries: {track.archive}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--archives-dir', type=Path, help='Original website public/examples directory')
    arguments = parser.parse_args()

    try:
        root = arguments.root.resolve(strict=True)
        tracks = read_manifest(root)
        count = verify_export(root, tracks)
        if arguments.archives_dir:
            for track in tracks:
                verify_archive(arguments.archives_dir, track)
    except (ValueError, OSError, BadZipFile, RuntimeError) as error:
        print(f'Integrity check failed: {error}', file=sys.stderr)
        return 1

    print(f'Verified {count} source files across {len(tracks)} language tracks (bytes and POSIX modes).')
    if arguments.archives_dir:
        print('Verified all six original ZIP hashes and every archive entry.')

    return 0


if __name__ == '__main__':
    sys.exit(main())

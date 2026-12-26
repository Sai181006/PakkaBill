"""Single-writer append-only call log. Use a separate file for every GPU shard."""
from pathlib import Path
import hashlib
import json
import os
import warnings

KEY_FIELDS = ('image_sha', 'pass', 'prompt_sha', 'model_id', 'revision')

def cache_key(record):
    return tuple(record[k] for k in KEY_FIELDS)

class ReadCache:
    def __init__(self, path):
        self.path = Path(path)
        self.records = []
        self.errors = []
        self._tail = None
        if self.path.exists():
            data = self.path.read_bytes()
            lines = data.splitlines(keepends=True)
            for i, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError) as exc:
                    digest = hashlib.sha256(line.rstrip(b'\r\n')).hexdigest()
                    recovered = False
                    if i + 1 < len(lines):
                        try:
                            recovered = json.loads(lines[i + 1]).get('_recovered_tail') == digest
                        except (ValueError, UnicodeDecodeError, AttributeError):
                            recovered = False
                    if not recovered and (i != len(lines)-1 or line.endswith(b'\n')):
                        raise ValueError(f'Corrupt cache line {i+1}: {self.path}') from exc
                    message = f'Interrupted cache tail at line {i+1}; retained and recorded'
                    self.errors.append(message)
                    warnings.warn(message, RuntimeWarning)
                    if not recovered:
                        self._tail = digest
                    continue
                if not isinstance(row, dict):
                    raise ValueError(f'Cache line {i+1} is not an object')
                if '_recovered_tail' not in row:
                    cache_key(row)
                    self.records.append(row)
            self._needs_newline = bool(data and not data.endswith(b'\n'))
        else:
            self._needs_newline = False
        self._by_key = {}
        for record in self.records:
            key = cache_key(record)
            if key in self._by_key:
                raise ValueError('Duplicate cache key: use independent shard files')
            self._by_key[key] = record

    def get(self, record):
        return self._by_key.get(cache_key(record))

    def append(self, record):
        key = cache_key(record)
        if key in self._by_key:
            raise ValueError('Refusing duplicate finished call')
        payload = json.dumps(record, ensure_ascii=False, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8', newline='\n') as stream:
            if self._needs_newline:
                stream.write('\n')
            if self._tail:
                stream.write(json.dumps({'_recovered_tail': self._tail}) + '\n')
            stream.write(payload + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self._needs_newline = False
        self._tail = None
        self.records.append(record)
        self._by_key[key] = record

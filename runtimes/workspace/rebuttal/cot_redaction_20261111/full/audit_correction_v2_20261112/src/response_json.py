"""Conservative recovery of JSON objects written one per answer record.

No query-ID filtering or semantic selection happens here: all detected records
are returned, so the caller can reject duplicates, missing IDs and examples.
"""
import json
import re

RESPONSE_JSON_VERSION = 'pairwise-json-lines-v1'
_RECORD = re.compile(r'^[ \t]*(?:(?P<label>q\d+)[ \t]*[:：][ \t]*)?(?P<start>\{)')


def extract_pairwise_records(text, *, object_pairs_hook=None, parse_constant=None):
    """Recover bare/prefixed JSON objects; reject malformed or conflicting records.

    Objects may span lines. Explanatory lines are skipped, but every object
    starting a line (optionally after qNNN:) must parse and is retained. A
    record's external qNNN prefix must agree with its internal query_id.
    This deliberately does not repair quotes, braces, fields or relation labels.
    """
    decoder = json.JSONDecoder(object_pairs_hook=object_pairs_hook, parse_constant=parse_constant)
    records = []
    lines = text.splitlines(keepends=True)
    offsets, offset = [], 0
    for line in lines:
        offsets.append(offset)
        offset += len(line)
    consumed = 0
    for line, offset in zip(lines, offsets):
        if offset < consumed:
            continue
        match = _RECORD.match(line)
        if not match:
            continue
        start = offset + match.start('start')
        data, end = decoder.raw_decode(text, start)
        if not isinstance(data, dict):
            raise ValueError('Expected a JSON object record')
        line_end = text.find('\n', end)
        line_end = len(text) if line_end < 0 else line_end
        if text[end:line_end].strip() not in ('', ','):
            raise ValueError('Unexpected text after a JSON record')
        if match['label'] and data.get('query_id') != match['label']:
            raise ValueError('External query ID does not match JSON query_id')
        records.append(data)
        consumed = end
    if not records:
        raise ValueError('No standalone JSON records')
    return records

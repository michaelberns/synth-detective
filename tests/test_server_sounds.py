# The answer of /api/sounds: every wav file of results.json in one block.

import json
import os

from analysis_tool.server import all_sounds


def test_all_sounds_packs_every_file_that_exists(tmp_path):
    files = {'a_target.wav': b'RIFFaaaa', 'a_ga.wav': b'RIFFbbbbbb', 'b_target.wav': b'RIFFcc'}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    results = {'targets': [
        {'file': 'a_target.wav', 'runs': [{'file': 'a_ga.wav'}, {'file': 'missing.wav'}]},
        {'file': 'b_target.wav', 'runs': []},
    ]}
    (tmp_path / 'results.json').write_text(json.dumps(results))

    block = all_sounds(str(tmp_path))

    n = int.from_bytes(block[:4], 'little')
    index = json.loads(block[4:4 + n])
    assert [e[0] for e in index] == ['a_target.wav', 'a_ga.wav', 'b_target.wav']   # the missing file is left out
    at = 4 + n
    for name, size in index:
        assert block[at:at + size] == files[name]
        at += size
    assert at == len(block)


def test_all_sounds_stays_inside_the_folder(tmp_path):
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'secret.wav').write_bytes(b'no')
    (tmp_path / 'runs' / 'results.json').write_text(json.dumps({'targets': [{'file': '../secret.wav', 'runs': []}]}))
    block = all_sounds(str(tmp_path / 'runs'))
    n = int.from_bytes(block[:4], 'little')
    assert json.loads(block[4:4 + n]) == []

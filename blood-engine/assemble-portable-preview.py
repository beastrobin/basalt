#!/usr/bin/env python3
"""Assemble, never build or execute, a new Windows preview runtime from verified manifests."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys

OVERLAP = ('m287_mmproj', 'm294_m150', 'm299_video')
NATIVE = {'blood-basalt.exe', 'blood-video-prep.exe', 'bb88_bridge.dll', 'blood_m193.dll', 'm195.dll',
          *(x + '.dll' for x in OVERLAP)}
MODULES = ('m202_ln', 'm202_gelu', 'm212_table', 'm212_rotation', 'm212_pos',
           'm217_sm', 'm223_residual', 'm223_merge', 'm227_layout', 'm229_hs',
           'm235_qg', 'm239_qb', 'm244_graph', 'm263_host', *OVERLAP)
ALIASES = {'m161_pipeline.dll', 'm171_pipeline.dll', 'm263_pipeline.dll'}
MEDIA = {x + suffix for x in MODULES for suffix in ('.dll', '.lib')} | ALIASES | {
    'm263_pipeline.lib', 'm263-host.exe', 'm263-host.lib',
    'm294_routing_concurrency_test.exe', 'm299_video_routing_test.exe', 'm328_lifecycle_test.exe'}
# Build-only import libraries and test/host executables are deliberately not shipped.
RUNTIME = NATIVE | {x + '.dll' for x in MODULES} | ALIASES
WINDOWS = {'bcrypt.dll', 'advapi32.dll', 'dxgi.dll', 'kernel32.dll', 'ws2_32.dll'}
VC_RUNTIME = {'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'}
TOKEN_WRAPPERS = ('m316_blood_merge_table','m317_blood_vocab_unspell','m324_blood_merges_parse')
TOKEN_MACROS = ['BLOOD_M316_MERGE_TABLE=1','BLOOD_M317_VOCAB_UNSPELL=1','BLOOD_M324_MERGES_PARSE=1']
TOKEN_CPP = ['src/program/tokenizer/'+x+'.cpp' for x in ('bpe','bpe_merge','pretok_qwen35','pretok_glm4','pretok_cased','unicode_flags')] + ['src/program/json_scan.cpp','src/models/deepseek41/tokenizer/pretok_joyai.cpp'] + ['src/core/'+x+'.cpp' for x in TOKEN_WRAPPERS]
TOKEN_ARCHIVE = ('include/basalt','src/program/tokenizer','src/program/json_scan.cpp','src/models/deepseek41/adapter.hpp','src/models/deepseek41/tokenizer/pretok_joyai.cpp',*('src/core/'+x+'.cpp' for x in TOKEN_WRAPPERS))


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def identity(path):
    require(path.is_file() and not path.is_symlink(), 'missing regular file: ' + path.name)
    return {'bytes': path.stat().st_size, 'sha256': digest(path)}


def checked(path, row):
    require(isinstance(row, dict) and type(row.get('bytes')) is int and row['bytes'] > 0
            and re.fullmatch(r'[0-9a-fA-F]{64}', row.get('sha256', '')),
            'invalid artifact identity: ' + path.name)
    actual = identity(path)
    require(actual == {'bytes': row['bytes'], 'sha256': row['sha256'].lower()},
            'artifact hash/size mismatch: ' + path.name)
    return actual


def load(path):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, 'duplicate JSON key: ' + k)
            result[k] = v
        return result
    require(path.is_file() and not path.is_symlink(), 'missing manifest: ' + path.name)
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique)


def command(*argv):
    return subprocess.run([str(x) for x in argv], check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE).stdout


def git(repo, *argv):
    return command('git', '-C', repo, *argv)


def exact_commit(repo, commit):
    require(isinstance(commit, str) and re.fullmatch(r'[0-9a-f]{40}', commit)
            and git(repo, 'rev-parse', commit + '^{commit}').decode().strip() == commit,
            'manifest must identify an available exact source commit')
    return commit


def relative_source(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in name,
            'invalid source path in manifest')
    return p.as_posix()


def source_hash_matches(blob, expected):
    # Git's text checkout may use LF or CRLF. Accept only exact committed bytes or
    # a deterministic line-ending conversion of those same bytes, no source edits.
    lf = blob.replace(b'\r\n', b'\n')
    return expected.lower() in {hashlib.sha256(x).hexdigest()
                                for x in (blob, lf, lf.replace(b'\n', b'\r\n'))}


# A deliberately narrow exception for the already-published B5 documentation
# child of its audited runtime commit. Every executable build input remains
# unchanged except actual frontend source; no wildcard documentation allowance.
FRONTEND_PUBLISHED_DOCS = {'README.md', 'README.zh-CN.md', 'blood-engine/README.md', 'blood-engine/B5-PREVIEW.md'}
FRONTEND_ASSEMBLER = 'blood-engine/assemble-portable-preview.py'
FRONTEND_PUBLISHED_B5_DOCS_COMMIT = '4c80cb54dd59882b5e86964e4fd087e5c4f42c7f'


def changed_paths(repo, old, new):
    return set(git(repo, 'diff', '--no-renames', '--name-only', '-z', old, new).decode().split('\0')[:-1])


def verify_frontend_delta(repo, nc, fc, fi, assembler, expected_docs):
    git(repo, 'merge-base', '--is-ancestor', nc, fc)
    changed = changed_paths(repo, nc, fc)
    declared = fi.get('changed_paths')
    require(isinstance(declared, list) and all(isinstance(s, str) for s in declared)
            and len(set(declared)) == len(declared) and set(declared) == changed,
            'frontend-only changed-path manifest mismatch')
    non_front = {s for s in changed if not s.startswith('blood-engine/app/src/')}
    if not non_front:
        return
    require(non_front <= FRONTEND_PUBLISHED_DOCS | {FRONTEND_ASSEMBLER}
            and FRONTEND_ASSEMBLER in non_front,
            'frontend-only rebuild must preserve all native/runtime source inputs')
    docs = exact_commit(repo, fi.get('published_docs_commit'))
    require(docs == expected_docs
            and git(repo, 'rev-list', '--parents', '-n', '1', docs).decode().split() == [docs, nc],
            'frontend-only documentation exception requires the exact published B5 docs-only child')
    git(repo, 'merge-base', '--is-ancestor', docs, fc)
    pub = changed_paths(repo, nc, docs)
    require(pub and pub <= FRONTEND_PUBLISHED_DOCS and non_front == pub | {FRONTEND_ASSEMBLER}
            and not (changed_paths(repo, docs, fc) & FRONTEND_PUBLISHED_DOCS),
            'published docs paths/blobs changed or unexpected provenance exception')
    # Every permitted documentation entry is a regular tracked file, not a
    # symlink, deleted path, submodule or rename into a runtime source.
    rows = git(repo, 'ls-tree', '-r', '-z', docs, '--', *sorted(pub)).split(b'\0')
    docs_files = set()
    for row in rows:
        if not row:
            continue
        header, raw_path = row.split(b'\t', 1)
        mode, kind, blob = header.decode().split()
        require(mode in ('100644', '100755') and kind == 'blob', 'nonregular published docs entry')
        docs_files.add(raw_path.decode())
    require(docs_files == pub, 'published docs files missing')
    require(not assembler.is_symlink() and not (repo / FRONTEND_ASSEMBLER).is_symlink(),
            'assembler provenance requires regular source')
    assembler = assembler.resolve()
    require(assembler == (repo / FRONTEND_ASSEMBLER).resolve() and assembler.is_file() and not assembler.is_symlink(),
            'assembler provenance path mismatch')
    script_tree = git(repo, 'ls-tree', fc, '--', FRONTEND_ASSEMBLER).decode().split()
    require(len(script_tree) == 4 and script_tree[0] in ('100644', '100755') and script_tree[1] == 'blob'
            and script_tree[2] == fi.get('assembler_git_blob') and script_tree[3] == FRONTEND_ASSEMBLER
            and fi.get('assembler_sha256') == digest(assembler)
            and source_hash_matches(git(repo, 'cat-file', 'blob', script_tree[2]), digest(assembler)),
            'assembler must be the exact committed reviewed validation source')

def verify_tokenizer(repo, commit, front, post):
    expected = {}
    for row in git(repo, 'ls-tree', '-r', '-z', commit, '--', *TOKEN_ARCHIVE).split(b'\0'):
        if not row: continue
        hdr, name = row.split(b'\t',1)
        mode, kind, blob = hdr.decode().split()
        require(mode in ('100644','100755') and kind=='blob', 'nonregular tokenizer source')
        expected[name.decode()] = blob
    rows = post['tokenizer_source_files']
    require(set(expected) == set(rows) and set(TOKEN_CPP) <= set(rows), 'tokenizer source closure mismatch')
    r = front / 'tokenizer-source'
    require({x.relative_to(r).as_posix() for x in r.rglob('*') if x.is_file()} == set(rows), 'unexpected tokenizer source file')
    for name, blob in expected.items():
        relative_source(name)
        row = rows[name]
        require(row.get('git_blob') == blob and hashlib.sha256(git(repo, 'cat-file','blob',blob)).hexdigest() == row['sha256'], 'tokenizer committed blob mismatch: '+name)
        checked(r/name,row)
    build = post['tokenizer_build']
    require(build == load(front/'tokenizer-build.json') and build.get('source') == commit
            and build.get('macros') == TOKEN_MACROS
            and build.get('sources') == TOKEN_CPP+['blood-engine/app/src/tokenizer_adapter.cpp']
            and build.get('library_sha256') == post['native_lib_identity']['bb_qwen_tokenizer.lib']['sha256'],
            'tokenizer actual compiler/source manifest mismatch')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('native-build', 'media-build', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--frontend-build', type=Path,
                   help='optional newer verified frontend-only snapshot; default native-build/app')
    p.add_argument('--llvm-readobj', default='llvm-readobj', help='installed LLVM executable')
    args = p.parse_args()
    repo = Path(__file__).resolve().parent.parent
    native, media, out = (x.resolve() for x in (args.native_build, args.media_build, args.output))
    front = args.frontend_build.resolve() if args.frontend_build else native / 'app'
    front_receipts = front if args.frontend_build else native
    require(not out.exists(), 'output must be a new nonexistent directory')
    require(all(out != x and x not in out.parents and out not in x.parents
                for x in (native, media, front)), 'output must not overlap any input')

    native_manifest = native / 'artifact-manifest.json'
    provenance = native / 'source-provenance-with-sidecars.json'
    nm, np = load(native_manifest), load(provenance)
    nc = exact_commit(repo, nm['source'])
    require(nm.get('nativeBridgeBuilt') is True and np.get('status') == 'PASS'
            and not np.get('errors') and np.get('commit') == nc
            and np.get('tracked_inputs_checked', 0) > 0 and np.get('compile_commands', 0) > 0,
            'fresh complete native bridge/provenance required (not configure-only/CPU-only)')
    nrows = {}
    for row in nm['artifacts']:
        name = row['name']
        require(name in NATIVE and name not in nrows, 'unexpected/duplicate native artifact')
        nrows[name] = checked(native / 'app' / name, row)
    require(set(nrows) == NATIVE, 'incomplete native artifact manifest')
    for name, sha in np['sidecar_sha256'].items():
        require(name in {x + ext for x in OVERLAP for ext in ('.dll', '.lib')},
                'unexpected native sidecar identity')
        require(identity(native / 'native' / 'blood-sidecars' / name)['sha256'] == sha.lower(),
                'native provenance sidecar mismatch: ' + name)

    mm_path = media / 'media-closure.json'
    mm = load(mm_path)
    require(mm.get('schema') == 2 and mm.get('status') == 'built' and set(mm['artifacts']) == MEDIA
            and set(mm['modules']) == set(MODULES), 'incomplete fresh media source closure')
    require(set(x.name for x in (media / 'runtime').iterdir()) == MEDIA,
            'unexpected/missing media runtime artifact')
    mrows = {name: checked(media / 'runtime' / name, row) for name, row in mm['artifacts'].items()}
    require(all(mrows[x] == mrows['m263_pipeline.dll'] for x in ALIASES),
            'pipeline aliases are not identical')
    require(all(isinstance(mm['modules'][m].get('actual_exports'), list)
                and mm['modules'][m].get('required_exports')
                and set(mm['modules'][m]['required_exports']) <= set(mm['modules'][m]['actual_exports'])
                and mm['modules'][m].get('build') == 'fresh stable export'
                and mm['modules'][m].get('stable_entry') in mm['modules'][m]['required_exports']
                and len(mm['modules'][m].get('header_sha256', '')) == 64 for m in MODULES),
            'media export/build proof incomplete')
    require(mm['pipeline_exports'].get('required') and set(mm['pipeline_exports']['required'])
            <= set(mm['pipeline_exports']['actual']), 'pipeline export proof incomplete')
    require(len(mm['source_files']) >= 88 and mm.get('generated', {}).get('builtin_models.inc'),
            'media source/generation proof incomplete')
    for name, sha in mm['source_files'].items():
        rel = relative_source(name.removeprefix('basalt/'))
        blob = git(repo, 'show', nc + ':' + rel)
        require(source_hash_matches(blob, sha), 'media source does not match native commit: ' + rel)
    for stem in OVERLAP:
        dll, lib = stem + '.dll', stem + '.lib'
        require(nrows[dll] == mrows[dll] == identity(native / 'native' / 'blood-sidecars' / dll)
                and mrows[lib] == identity(native / 'native' / 'blood-sidecars' / lib),
                'overlapping DLL/import library differs: ' + stem + '; rebuild both with the same toolchain/source')

    before, after = front_receipts / 'frontend-source-pre.json', front_receipts / 'frontend-source-post.json'
    pre, post = load(before), load(after)
    fc = exact_commit(repo, post['commit'])
    require(pre.get('status') == 'SOURCE_SNAPSHOT_MATCH' and post.get('status') == 'FRONTEND_STATIC_MATCH'
            and post.get('before_sha256') == digest(before)
            and all(pre.get(k) == post.get(k) for k in ('commit', 'source_files', 'native_lib_identity', 'tokenizer_pin', 'tokenizer_source_files', 'tokenizer_build'))
            and post.get('tokenizer_pin') == fc
            and pre.get('blood_toolchain') == post.get('blood_toolchain')
            and post.get('blood_toolchain',{}).get('version','').startswith('blood 0.0.30 '), 'frontend pre/post source identity mismatch')
    verify_tokenizer(repo, fc, front, post)
    if args.frontend_build:
        fi = load(front / 'frontend-only-identity.json')
        require(fi.get('native_built_commit') == nc and fi.get('frontend_source_commit') == fc
                and fi.get('native_provenance_sha') == digest(provenance)
                and fi.get('native_manifest_sha') == digest(native_manifest)
                and fi.get('frontend_pre_sha') == digest(before) and fi.get('frontend_post_sha') == digest(after)
                and fi.get('frontend_sha') == post['exe_identity']['sha256'],
                'frontend-only identity is not linked to exact fresh native build')
        verify_frontend_delta(repo, nc, fc, fi, Path(__file__), FRONTEND_PUBLISHED_B5_DOCS_COMMIT)
    else:
        require(fc == nc, 'frontend source differs from native build')
    source_prefix = 'blood-engine/app/'
    tree = git(repo, 'ls-tree', '-r', '-z', fc, '--', source_prefix + 'package.blood', source_prefix + 'src')
    expected = {}
    for record in tree.split(b'\0'):
        if record:
            header, name = record.split(b'\t', 1)
            mode, kind, blob = header.decode().split()
            require(kind == 'blob' and mode in ('100644', '100755'), 'nonregular frontend source')
            expected[name.decode()[len(source_prefix):]] = blob
    require(set(expected) == set(post['source_files']), 'frontend source-file set mismatch')
    for name, blob in expected.items():
        relative_source(name)
        row = post['source_files'][name]
        require(row.get('git_blob') == blob and source_hash_matches(git(repo, 'cat-file', 'blob', blob), row['sha256']),
                'frontend committed source mismatch: ' + name)
        checked(front / name, row)
    require(set(post['native_lib_identity']) == {'bb_qwen_tokenizer.lib', 'm299_video.lib'},
            'frontend import/static library identity incomplete')
    native_post = load(native / 'frontend-source-post.json')
    require(native_post.get('status') == 'FRONTEND_STATIC_MATCH' and native_post.get('commit') == nc
            and native_post.get('tokenizer_pin') == nc
            and native_post.get('before_sha256') == digest(native / 'frontend-source-pre.json'),
            'original native frontend receipt is incomplete')
    verify_tokenizer(repo, nc, native/'app', native_post)
    for name, row in post['native_lib_identity'].items():
        checked(front / 'native' / name, row)
        original = checked(native / 'app' / 'native' / name, native_post['native_lib_identity'][name])
        if name == 'm299_video.lib':
            require(identity(front / 'native' / name) == original == mrows[name],
                    'frontend shared m299 import library differs from native/media')
        elif args.frontend_build:
            # The static tokenizer is embedded in the independently rebuilt EXE,
            # not a shared runtime DLL or import library. COFF build paths can
            # differ. Bind both independently built identities to the same exact
            # pinned source archive and unchanged committed adapter.
            require(post['tokenizer_source_files'] == native_post['tokenizer_source_files']
                    and post['tokenizer_build']['macros'] == native_post['tokenizer_build']['macros']
                    and post['source_files']['src/tokenizer_adapter.cpp']['git_blob'] ==
                    native_post['source_files']['src/tokenizer_adapter.cpp']['git_blob'],
                    'frontend tokenizer source differs from original build')
        else:
            require(identity(front / 'native' / name) == original, 'native static tokenizer mismatch')
    exe = checked(front / 'blood-basalt.exe', post['exe_identity'])
    if not args.frontend_build:
        require(exe == nrows['blood-basalt.exe'], 'frontend and native manifest EXE mismatch')

    files = {name: (native / 'app' / name, nrows[name]) for name in NATIVE}
    files.update({name: (media / 'runtime' / name, mrows[name]) for name in RUNTIME - NATIVE})
    files['blood-basalt.exe'] = (front / 'blood-basalt.exe', exe)
    require(set(files) == RUNTIME, 'runtime file allowlist mismatch')
    imports = set()
    for name, (path, _) in files.items():
        coff = command(args.llvm_readobj, '--file-headers', '--coff-imports', path).decode(errors='replace')
        require('IMAGE_FILE_MACHINE_AMD64' in coff, 'not Windows x64 PE: ' + name)
        imports.update(x.lower() for x in re.findall(r'^  Name: ([^\r\n]+\.dll)\s*$', coff, re.I | re.M))
    external = imports - {name.lower() for name in files}
    require(all(x in WINDOWS | VC_RUNTIME or x.startswith(('api-ms-win-core-', 'api-ms-win-crt-'))
                for x in external), 'unresolved non-system PE import: ' + ', '.join(sorted(external - WINDOWS - VC_RUNTIME)))

    # All checks above precede output creation. A failed copy leaves an incomplete
    # directory without a manifest; rerun with a new path rather than overwriting.
    out.mkdir(parents=False, exist_ok=False)
    for name, (path, row) in sorted(files.items()):
        shutil.copyfile(path, out / name)
        checked(out / name, row)
    result = {'schema': 1, 'status': 'assembled', 'scope': 'Windows x64 preview; assembly/static identity only',
              'native_source': nc, 'frontend_source': fc, 'media_source': nc,
              'input_manifest_sha256': {'native': digest(native_manifest), 'native_provenance': digest(provenance),
                                        'media': digest(mm_path), 'frontend_pre': digest(before), 'frontend_post': digest(after)},
              'overlap_bitwise_equal': list(OVERLAP), 'artifacts': {name: row for name, (_, row) in sorted(files.items())},
              'external_pe_imports': sorted(external),
              'other_runtime_requirements': ['compatible NVIDIA driver/CUDA 13.3 runtime libraries (dynamically loaded)',
                                             'compatible user-supplied model pack; none included',
                                             'optional compressed MP4 uses a separate bundled CPU helper and user-supplied compatible FFmpeg shared DLLs; codecs not included'],
              'runtime_acceptance': 'not performed by assembly'}
    (out / 'portable-manifest.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Assembled {len(files)} runtime files; SHA-256 manifest written; no inference executed.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as e:
        print('ASSEMBLY REFUSED:', str(e), file=sys.stderr)
        sys.exit(1)

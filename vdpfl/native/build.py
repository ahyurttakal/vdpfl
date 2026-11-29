"""Compile vdnative into a shared library next to this file.

Usage: python -m vdpfl.native.build   (or: python vdpfl/native/build.py)
Needs a C compiler with __int128 support (gcc or clang on a 64-bit system).
OpenMP is used when the compiler supports it; set VDPFL_NO_OPENMP=1 to disable.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, 'libvdnative.dylib' if sys.platform == 'darwin' else 'libvdnative.so')


def build(verbose=True):
    cc = os.environ.get('CC') or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if not cc:
        raise RuntimeError('no C compiler found; install gcc or clang')
    # compile to a temporary file and rename, so that a concurrent import never loads a partial library
    tmp = '%s.%d.tmp' % (LIB, os.getpid())
    base = [cc, '-O3', '-fPIC', '-shared', '-fvisibility=hidden', '-std=gnu99',
            '-Wno-unused-function', '-Wno-cpp', '-I', HERE, '-I', os.path.join(HERE, 'ref10'),
            os.path.join(HERE, 'vdnative.c'), '-o', tmp]
    if os.environ.get('VDPFL_NATIVE_ARCH', '1') == '1' and sys.platform != 'darwin':
        base.insert(2, '-march=native')
    attempts = [] if os.environ.get('VDPFL_NO_OPENMP') else [base + ['-fopenmp']]
    if sys.platform == 'darwin' and not os.environ.get('VDPFL_NO_OPENMP'):
        brew = '/opt/homebrew/opt/libomp' if os.path.isdir('/opt/homebrew/opt/libomp') else '/usr/local/opt/libomp'
        attempts.append(base + ['-Xpreprocessor', '-fopenmp', '-I', brew + '/include', '-L', brew + '/lib', '-lomp'])
    attempts.append(base)
    if '-march=native' in base:      # some compilers reject -march=native: retry without it
        attempts += [[c for c in cmd if c != '-march=native'] for cmd in list(attempts)]
    last = None
    for cmd in attempts:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(tmp, LIB)
            if verbose:
                print('built', LIB, '(OpenMP)' if any('openmp' in c for c in cmd) else '(no OpenMP)')
            return LIB
        last = r.stderr
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError('compilation failed:\n' + (last or ''))


if __name__ == '__main__':
    build()

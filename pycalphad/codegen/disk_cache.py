"""
Opt-in persistent cache of compiled (LLVM) functions.

Compiling the energy, gradient, Hessian, moles and constraint functions of every phase is most of the
time of a first equilibrium calculation in a new Python process. Set the environment variable
``PYCALPHAD_CODEGEN_CACHE_DIR`` to a directory to keep the compiled machine code there, so later
processes load it instead of compiling again. It is off when the variable is unset or empty.

- Entries are keyed by a SHA-256 digest of the exact expression that is compiled (every number
  bit for bit, every symbol by name and input position), what is compiled from it (function,
  gradient or Hessian, and with respect to which variables), the lambdify options, and the
  versions of pycalphad, SymEngine and Python, the platform and the CPU. A loaded function is the
  machine code the same compile would produce, so results do not change.
- Entries are written to a temporary file and renamed into place, so concurrent processes never
  read a partial entry; an unreadable entry is compiled again and replaced.
- Entries are pickles, and loading one runs code from it. Only use a directory that only you can
  write to. Nothing is ever deleted; remove the directory to clear the cache.
"""
import hashlib
import os
import pickle
import platform
import sys
import tempfile
from functools import lru_cache as _functools_lru_cache

from symengine import Basic, Symbol

ENV_VAR = 'PYCALPHAD_CODEGEN_CACHE_DIR'
_FORMAT = b'pycalphad-codegen-cache-1'


def cache_dir():
    "The cache directory, or None if the cache is off."
    return os.environ.get(ENV_VAR) or None


@_functools_lru_cache(maxsize=1)
def _environment_key():
    import symengine
    import pycalphad
    cpu = ''
    try:
        if sys.platform.startswith('linux'):
            with open('/proc/cpuinfo') as f:
                info = f.read()
            # model name and feature flags of the first CPU
            cpu = '\n'.join(line for line in info.split('\n\n')[0].splitlines()
                            if line.split(':')[0].strip() in ('vendor_id', 'model name', 'flags', 'Features', 'CPU part', 'CPU implementer'))
        elif sys.platform == 'darwin':
            import ctypes
            libc = ctypes.CDLL(None)
            values = []
            for name in (b'machdep.cpu.brand_string', b'hw.cputype', b'hw.cpusubtype', b'hw.cpufamily'):
                size = ctypes.c_size_t(0)
                if libc.sysctlbyname(name, None, ctypes.byref(size), None, 0) != 0:
                    continue
                buf = ctypes.create_string_buffer(size.value)
                if libc.sysctlbyname(name, buf, ctypes.byref(size), None, 0) == 0:
                    values.append(buf.raw[:size.value].hex())
            cpu = ' '.join(values)
    except Exception:
        pass
    parts = [_FORMAT, pycalphad.__version__, symengine.__version__, sys.version, platform.platform(),
             platform.machine(), platform.processor(), cpu]
    return '\x1f'.join(str(p) for p in parts).encode()


def _exact_tokens(exprs):
    """Tokens that determine expressions exactly: type names, numbers bit for bit, symbol names.

    Repeated subexpressions are written once and then referenced; they are found with SymEngine
    equality, the equality the in-memory caches (build_functions, ...) already share compiled
    functions under.
    """
    tokens = []
    memo = {}

    def visit(e):
        if isinstance(e, (list, tuple)):
            tokens.append('[%d' % len(e))
            for x in e:
                visit(x)
            tokens.append(']')
            return
        if isinstance(e, Symbol):
            tok = 'S' + e.name
        elif e.is_Number:
            if e.is_Integer or e.is_Rational:
                tok = 'Q' + str(e)
            elif type(e).__name__ == 'RealDouble':
                tok = 'D' + float(e).hex()
            elif type(e).__name__ == 'ComplexDouble':
                c = complex(e)
                tok = 'C' + c.real.hex() + ',' + c.imag.hex()
            else:
                # other number types: only their exact string form is used
                tok = 'N' + type(e).__name__ + ':' + str(e)
        else:
            args = e.args
            if args:
                ref = memo.get(e)
                if ref is not None:
                    tokens.append(ref)
                    return
                tokens.append('(' + type(e).__name__)
                for a in args:
                    visit(a)
                tokens.append(')')
                memo[e] = '#%d' % len(memo)
                return
            tok = 'A' + type(e).__name__ + ':' + str(e)
        tokens.append(tok)

    visit(exprs)
    return tokens


def expr_digest(exprs):
    "SHA-256 digest of the exact form of a (nested) list of expressions."
    return hashlib.sha256('\x1f'.join(_exact_tokens(exprs)).encode()).hexdigest()


def key(kind, inp, wrt, source_digest, options_key):
    """Digest for compiling kind ('func', 'grad', ...) with inputs inp, w.r.t. wrt (or None) and lambdify
    options, from the expressions with expr_digest source_digest."""
    h = hashlib.sha256(_environment_key())
    for part in (kind, options_key, [s.name for s in inp], None if wrt is None else [s.name for s in wrt], source_digest):
        h.update(b'\x1e' + repr(part).encode())
    return h.hexdigest()


def _path(directory, digest):
    return os.path.join(directory, digest[:2], digest + '.pkl')


def load(directory, digest):
    "The compiled function stored under digest, or None."
    try:
        with open(_path(directory, digest), 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def store(directory, digest, func):
    "Store a compiled function under digest; errors (e.g. a read-only directory) are ignored."
    try:
        data = pickle.dumps(func)
        path = _path(directory, digest)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except Exception:
        pass


def cached_compile(kind, inp, wrt, source_digest, options, options_key, compile_func):
    """compile_func(), or the result of the same compile stored by an earlier process.

    source_digest (a callable returning expr_digest of the expressions that, with kind and wrt,
    determine what is compiled) is only evaluated if the cache is on.
    """
    directory = cache_dir()
    if directory is None or options.get('backend') != 'llvm':
        return compile_func()
    digest = key(kind, inp, wrt, source_digest(), options_key)
    func = load(directory, digest)
    if func is None:
        func = compile_func()
        store(directory, digest, func)
    return func

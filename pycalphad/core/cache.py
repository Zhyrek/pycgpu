"""
The cache module handles caching of expensive function calls.

Based on Raymond Hettinger's backport of lru_cache
The difference is _HashedSeq has been modified to use a custom hash function.
http://code.activestate.com/recipes/578078-py26-and-py30-backport-of-python-33s-lru-cache/
"""

from collections.abc import Iterable, Mapping
from collections import OrderedDict, namedtuple
from threading import RLock
from functools import update_wrapper
import os


def fhash(thing):
    "Compute a hash of an object. Works on dicts and lists."
    try:
        return hash(thing)
    except TypeError:
        if isinstance(thing, Mapping):
            return fhash(sorted(thing.items()))
        elif isinstance(thing, Iterable):
            try:
                return hash(tuple(fhash(t) for t in thing))
            except TypeError: # iteration over 0-d array
                return hash(type(thing))
        raise


_CacheInfo = namedtuple("CacheInfo", ["hits", "misses", "maxsize", "currsize"])

class _HashedSeq(list):
    __slots__ = 'hashvalue'

    def __init__(self, tup, hash=fhash):
        self[:] = tup
        self.hashvalue = hash(tup)

    def __hash__(self):
        return self.hashvalue

def _make_key(args, kwds, typed,
             kwd_mark = (object(),),
             fasttypes = {int, str, frozenset, type(None)},
             sorted=sorted, tuple=tuple, type=type, len=len):
    "Make a cache key from optionally typed positional and keyword arguments."
    key = args
    if kwds:
        sorted_items = sorted(kwds.items())
        key += kwd_mark
        for item in sorted_items:
            key += item
    if typed:
        key += tuple(type(v) for v in args)
        if kwds:
            key += tuple(type(v) for k, v in sorted_items)
    elif len(key) == 1 and type(key[0]) in fasttypes:
        return key[0]
    return _HashedSeq(key)

def lru_cache(maxsize=100, typed=False):
    """Least-recently-used cache decorator.

    If *maxsize* is set to None, the LRU features are disabled and the cache
    can grow without bound.

    If *typed* is True, arguments of different types will be cached separately.
    For example, f(3.0) and f(3) will be treated as distinct calls with
    distinct results.

    Arguments to the cached function must be hashable.

    View the cache statistics named tuple (hits, misses, maxsize, currsize) with
    f.cache_info().  Clear the cache and statistics with f.cache_clear().
    Access the underlying function with f.__wrapped__.

    See:  http://en.wikipedia.org/wiki/Cache_algorithms#Least_Recently_Used

    """

    # Users should only access the lru_cache through its public API:
    #       cache_info, cache_clear, and f.__wrapped__
    # The internals of the lru_cache are encapsulated for thread safety and
    # to allow the implementation to change (including a possible C version).

    def decorating_function(user_function):

        cache = dict()
        stats = [0, 0]                  # make statistics updateable non-locally
        HITS, MISSES = 0, 1             # names for the stats fields
        make_key = _make_key
        cache_get = cache.get           # bound method to lookup key or return None
        _len = len                      # localize the global len() function
        lock = RLock()                  # because linkedlist updates aren't threadsafe
        root = []                       # root of the circular doubly linked list
        root[:] = [root, root, None, None]      # initialize by pointing to self
        nonlocal_root = [root]                  # make updateable non-locally
        PREV, NEXT, KEY, RESULT = 0, 1, 2, 3    # names for the link fields

        if maxsize == 0:

            def wrapper(*args, **kwds):
                # no caching, just do a statistics update after a successful call
                result = user_function(*args, **kwds)
                stats[MISSES] += 1
                return result

        elif maxsize is None:

            def wrapper(*args, **kwds):
                # simple caching without ordering or size limit
                key = make_key(args, kwds, typed)
                result = cache_get(key, root)   # root used here as a unique not-found sentinel
                if result is not root:
                    stats[HITS] += 1
                    return result
                result = user_function(*args, **kwds)
                cache[key] = result
                stats[MISSES] += 1
                return result

        else:

            def wrapper(*args, **kwds):
                # size limited caching that tracks accesses by recency
                key = make_key(args, kwds, typed)
                with lock:
                    link = cache_get(key)
                    if link is not None:
                        # record recent use of the key by moving it to the front of the list
                        root, = nonlocal_root
                        link_prev, link_next, key, result = link
                        link_prev[NEXT] = link_next
                        link_next[PREV] = link_prev
                        last = root[PREV]
                        last[NEXT] = root[PREV] = link
                        link[PREV] = last
                        link[NEXT] = root
                        stats[HITS] += 1
                        return result
                result = user_function(*args, **kwds)
                with lock:
                    root, = nonlocal_root
                    if key in cache:
                        # getting here means that this same key was added to the
                        # cache while the lock was released.  since the link
                        # update is already done, we need only return the
                        # computed result and update the count of misses.
                        pass
                    elif _len(cache) >= maxsize:
                        # use the old root to store the new key and result
                        oldroot = root
                        oldroot[KEY] = key
                        oldroot[RESULT] = result
                        # empty the oldest link and make it the new root
                        root = nonlocal_root[0] = oldroot[NEXT]
                        oldkey = root[KEY]
                        oldvalue = root[RESULT]
                        root[KEY] = root[RESULT] = None
                        # now update the cache dictionary for the new links
                        del cache[oldkey]
                        cache[key] = oldroot
                    else:
                        # put result in a new link at the front of the list
                        last = root[PREV]
                        link = [last, root, key, result]
                        last[NEXT] = root[PREV] = cache[key] = link
                    stats[MISSES] += 1
                return result

        def cache_info():
            "Report cache statistics."
            with lock:
                return _CacheInfo(stats[HITS], stats[MISSES], maxsize, len(cache))

        def cache_clear():
            "Clear the cache and cache statistics."
            with lock:
                cache.clear()
                root = nonlocal_root[0]
                root[:] = [root, root, None, None]
                stats[:] = [0, 0]

        wrapper.__wrapped__ = user_function
        wrapper.cache_info = cache_info
        wrapper.cache_clear = cache_clear
        return update_wrapper(wrapper, user_function)

    return decorating_function


cacheit = lru_cache()


# ---------------------------------------------------------------------------
# Per-Database memo of derived objects (filtered phase lists, Model dicts,
# PhaseRecordFactory objects, sampled grids).
#
# Keyed by Database *identity* (not Database.__hash__/__eq__, which hash and
# compare the full content and are both slow and mutable). Each entry carries a
# fingerprint of everything Models and PhaseRecordFactory read from the
# Database; a lookup that finds a different fingerprint drops the entry, so
# mutating a Database between calls (add_parameter, symbols[...] = ...,
# changing a Phase's model_hints, refstates, ...) is picked up.
#
# Cached values hold strong references to their Database (Model._dbe), so a
# weak-keyed map could never release them; instead the number of Databases is
# bounded (LRU), and so is the number of values per Database and kind.
#
# Set PYCALPHAD_NO_DATABASE_CACHE=1 (or DATABASE_CACHE_ENABLED = False) to
# disable it.
# ---------------------------------------------------------------------------

DATABASE_CACHE_ENABLED = os.environ.get('PYCALPHAD_NO_DATABASE_CACHE', '') in ('', '0')
_DB_CACHE_LOCK = RLock()
_DB_CACHE = OrderedDict()  # id(dbf) -> _DbCacheEntry, least recently used first
_MAX_DATABASES = 4
_MAX_PER_KIND = {'filter_phases': 64, 'models': 16, 'prf': 16, 'grid': 8}
_MAX_GRID_BYTES = 16_000_000
_MAX_TOTAL_GRID_BYTES = 64_000_000


def _db_fingerprint(dbf):
    """Snapshot of the Database state that Models and PhaseRecordFactory depend on.

    Returns None when the state cannot be fingerprinted (then nothing is cached).
    TinyDB's Table replaces its raw table dict on every write (insert, update,
    remove, truncate), so the identity of that dict tracks parameter changes.
    """
    try:
        params = dbf.__dict__.get('_parameters')
        storage = getattr(params, 'storage', None)
        mem = getattr(storage, 'memory', None)
        if not isinstance(mem, dict):
            return None
        tables = tuple(mem.items())
        phases = tuple((name, phase, phase.constituents, phase.sublattices, dict(phase.model_hints))
                       for name, phase in dbf.phases.items())
        symbols = tuple(dbf.symbols.items())
        return (params, tables, len(dbf._parameter_queue), symbols, phases,
                frozenset(dbf.elements), frozenset(dbf.species),
                {k: dict(val) for k, val in dbf.refstates.items()})
    except (AttributeError, TypeError):
        return None


def _same_fingerprint(a, b):
    params_a, tables_a, queue_a, symbols_a, phases_a, rest_a = a[0], a[1], a[2], a[3], a[4], a[5:]
    params_b, tables_b, queue_b, symbols_b, phases_b, rest_b = b[0], b[1], b[2], b[3], b[4], b[5:]
    if params_a is not params_b or queue_a != queue_b or len(tables_a) != len(tables_b):
        return False
    for (name_a, table_a), (name_b, table_b) in zip(tables_a, tables_b):
        if name_a != name_b or table_a is not table_b:
            return False
    # Symbol values are compared by identity: replacing a value always makes a new object.
    if len(symbols_a) != len(symbols_b):
        return False
    for (key_a, val_a), (key_b, val_b) in zip(symbols_a, symbols_b):
        if val_a is not val_b or key_a != key_b:
            return False
    if len(phases_a) != len(phases_b):
        return False
    for pa, pb in zip(phases_a, phases_b):
        if pa[0] != pb[0] or pa[1] is not pb[1] or pa[2] != pb[2] or pa[3] != pb[3] or pa[4] != pb[4]:
            return False
    return rest_a == rest_b


class _DbCacheEntry:
    __slots__ = ('dbf', 'fingerprint', 'kinds', 'grid_bytes')

    def __init__(self, dbf, fingerprint):
        self.dbf = dbf
        self.fingerprint = fingerprint
        self.kinds = {}
        self.grid_bytes = 0


def _get_db_entry(dbf, fingerprint):
    "Return the valid entry for dbf, creating (or replacing a stale) one. Caller holds _DB_CACHE_LOCK."
    key = id(dbf)
    entry = _DB_CACHE.get(key)
    if entry is None or entry.dbf is not dbf or not _same_fingerprint(entry.fingerprint, fingerprint):
        entry = _DbCacheEntry(dbf, fingerprint)
        _DB_CACHE[key] = entry
    _DB_CACHE.move_to_end(key)
    while len(_DB_CACHE) > _MAX_DATABASES:
        _DB_CACHE.popitem(last=False)
    return entry


def _grid_nbytes(grid):
    return sum(getattr(val, 'nbytes', 0) for _, val in getattr(grid, 'data_vars', {}).values())


def db_cache_get(dbf, kind, key):
    """Look up a value derived from dbf; None if absent or if dbf changed since it was stored."""
    if not DATABASE_CACHE_ENABLED:
        return None
    fingerprint = _db_fingerprint(dbf)
    if fingerprint is None:
        return None
    with _DB_CACHE_LOCK:
        entry = _get_db_entry(dbf, fingerprint)
        od = entry.kinds.get(kind)
        if od is None:
            return None
        val = od.get(key)
        if val is not None:
            od.move_to_end(key)
        return val


def db_cache_put(dbf, kind, key, value):
    """Store a value derived from dbf (in its current state)."""
    if not DATABASE_CACHE_ENABLED:
        return
    nbytes = _grid_nbytes(value) if kind == 'grid' else 0
    if nbytes > _MAX_GRID_BYTES:
        return
    fingerprint = _db_fingerprint(dbf)
    if fingerprint is None:
        return
    with _DB_CACHE_LOCK:
        entry = _get_db_entry(dbf, fingerprint)
        od = entry.kinds.setdefault(kind, OrderedDict())
        if kind == 'grid':
            old = od.pop(key, None)
            if old is not None:
                entry.grid_bytes -= _grid_nbytes(old)
            while od and entry.grid_bytes + nbytes > _MAX_TOTAL_GRID_BYTES // _MAX_DATABASES:
                _, evicted = od.popitem(last=False)
                entry.grid_bytes -= _grid_nbytes(evicted)
            entry.grid_bytes += nbytes
        od[key] = value
        od.move_to_end(key)
        while len(od) > _MAX_PER_KIND.get(kind, 16):
            _, evicted = od.popitem(last=False)
            if kind == 'grid':
                entry.grid_bytes -= _grid_nbytes(evicted)


def db_cache_clear(dbf=None):
    """Drop everything cached for dbf (for all Databases if dbf is None)."""
    with _DB_CACHE_LOCK:
        if dbf is None:
            _DB_CACHE.clear()
        else:
            _DB_CACHE.pop(id(dbf), None)

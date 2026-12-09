"""
The TDB reader tokenizes most commands without pyparsing (pycalphad.io.tdb._fast_tokenize)
and falls back to the pyparsing grammar for everything else. These tests check that both
paths give the same tokens, the same Database and the same errors.
"""
import ast
import random
import warnings
from importlib.resources import files

import pytest
from pyparsing import ParseException

from pycalphad import Database
import pycalphad.io.tdb as tdb
import pycalphad.tests.databases


def _raw_action(toks):
    return [('RAW', tuple(toks.as_list()))]


def _norm(x):
    "Tokens as comparable values (function expressions as their raw tokens, floats by repr)."
    if isinstance(x, tdb._RawFuncExpr):
        return ('RAW', tuple(_norm(y) for y in x))
    if isinstance(x, (list, tuple)):
        return tuple(_norm(y) for y in x)
    if isinstance(x, float):
        return ('float', repr(x))
    return x


def _commands(text):
    "The commands of a TDB file, preprocessed as read_tdb does."
    lines = text.upper().replace('\t', ' ').split('\n')
    lines = [''.join(k.partition('$')[0].partition('!')[:2]) for k in lines]
    return [c for c in ' '.join(lines).split('!') if c]


@pytest.fixture(scope='module')
def raw_grammar():
    return tdb._tdb_grammar(func_expr_action=_raw_action)


def _check_command(grammar, command):
    "If the fast tokenizer accepts the command, its tokens must be pyparsing's. Returns whether it accepted."
    fast = tdb._fast_tokenize(command)
    if fast is None:
        return False
    assert _norm(grammar.parse_string(command).as_list()) == _norm(fast), command
    return True


def _ser_expr(e):
    "Order-preserving structure of a SymEngine expression (Add/Mul term order counts)."
    if not getattr(e, 'args', ()):
        return (type(e).__name__, repr(float(e)) if type(e).__name__ == 'RealDouble' else str(e))
    return (type(e).__name__, tuple(_ser_expr(a) for a in e.args))


def _ser_species(s):
    return (s.name, tuple(sorted(s.constituents.items())), s.charge)


def _ser_db(dbf):
    return {
        'elements': sorted(dbf.elements),
        'species': sorted(_ser_species(s) for s in dbf.species),
        'refstates': sorted((k, sorted(v.items())) for k, v in dbf.refstates.items()),
        'phases': [(name, ph.sublattices, tuple(tuple(sorted(_ser_species(s) for s in subl)) for subl in ph.constituents),
                    repr(ph.model_hints)) for name, ph in dbf.phases.items()],
        'symbols': [(k, _ser_expr(v)) for k, v in dbf.symbols.items()],
        'parameters': [tuple((k, _ser_expr(v) if k == 'parameter' else repr(v)) for k, v in sorted(p.items()))
                       for p in dbf._parameters.all()],
    }


def _load(text, fast):
    "Load a TDB string with or without the fast tokenizer; returns (result, warnings)."
    saved = tdb._fast_tokenize
    if not fast:
        tdb._fast_tokenize = lambda command: None
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                result = ('ok', _ser_db(Database.from_string(text, fmt='tdb')))
            except ParseException as e:
                result = ('raised', 'ParseException', str(e), e.loc, e.lineno, e.col, e.line)
            except Exception as e:
                result = ('raised', type(e).__name__, str(e))
    finally:
        tdb._fast_tokenize = saved
    return result, [(x.category.__name__, str(x.message)) for x in w]


def _assert_same_load(text):
    fast = _load(text, fast=True)
    slow = _load(text, fast=False)
    assert fast == slow
    return fast[0]


def test_fast_tokenizer_matches_pyparsing_on_test_databases(raw_grammar):
    "Every command of every test TDB is handled by the fast tokenizer, with pyparsing's tokens."
    for path in sorted(files(pycalphad.tests.databases).iterdir(), key=str):
        if not str(path).lower().endswith('.tdb'):
            continue
        for command in _commands(path.read_text()):
            assert _check_command(raw_grammar, command), (path.name, command)


@pytest.mark.parametrize('name', ['alcrni.tdb', 'Al-Fe-O_Lindwall2015.tdb', 'cumg.tdb', 'diffusion.tdb',
                                  'issue43.tdb', 'alnipt.tdb', 'Al-Fe_sundman2009.tdb'])
def test_fast_and_pyparsing_paths_load_identical_databases(name):
    "Phases, constituents, parameters (in order), symbols (in order, with term order) and warnings match."
    text = (files(pycalphad.tests.databases) / name).read_text()
    assert _assert_same_load(text)[0] == 'ok'


HEADER = """
ELEMENT /-   ELECTRON_GAS              0.0000E+00  0.0000E+00  0.0000E+00!
ELEMENT VA   VACUUM                    0.0000E+00  0.0000E+00  0.0000E+00!
ELEMENT AL   FCC_A1                    2.6982E+01  4.5773E+03  2.8322E+01!
ELEMENT NI   FCC_A1                    5.8690E+01  4.7870E+03  2.9796E+01!
TYPE_DEFINITION % SEQ *!
PHASE FCC_A1  %  2 1   1 !
CONSTITUENT FCC_A1  :AL,NI : VA :  !
PHASE LIQUID:L %  1  1.0  !
CONSTITUENT LIQUID:L :AL,NI :  !
"""

# Odd but valid commands. Each is loaded after HEADER, with and without the fast tokenizer.
ODD_VALID = [
    'FUNCTION GHSERAL 298.15 -7976.15+137.093038*T-24.3671976*T*LN(T); 6000 N !',
    'function ghseral 298.15 -7976.15+137.093038*T-24.3671976*t*ln(t); 6000 n !',
    'FUN GHSERAL 298.15 +1; 6000 N 91DIN !',
    'FUNCT GHSERAL 298.15 +1; 6000 N 91DIN:A-B_C !',
    'FUNC GHSERAL 298.15 +1;,,,6000 N !',
    'FUNCTION GHSERAL 298.15 +1; 6000 !',
    'FUNCTION GHSERAL 298.15 +1; !',
    'FUNCTION GHSERAL 298.15 +1; 6000 REF1 !',
    'FUNCTION GHSERAL ,,, +1; 6000 N !',
    'FUNCTION GHSERAL +1; 6000 N !',
    'FUNCTION GHSERAL 298.15 +1; 700 Y +2*T; 900 Y\n +3*T;  6000 N !',
    'FUNCTION GHSERAL 298.15 +1; 700 +2*T; 6000 N !',
    'FUNCTION GHSERAL 298.15 +1; 700 Y +2*T; 6000 Y !',
    'FUNCTION GHSERAL 298. +1; 6000. N !',
    'FUNCTION GHSERAL 2.9815E+02 +1.5E-3*T**2; 6.0E3 N !',
    'FUNCTION GHSERAL 1e3 +exp(T)+log(T)+LN(T); 6000 N !',
    'FUNCTION GHSERAL 298.15\n   +1\n   +T; 6000 N !',
    'FUNCTION GHSERAL\t298.15\t+1;\t6000\tN !',
    'FUNCTION GHSERAL 298.15 +1; 6000 N\r\n!',
    'FUNCTION GHSERAL 298.15 +1;6000N!',
    'FUNCTION GHSERAL 298.15 +1; 6000 NREF!',
    'FUNCTION GHSERAL 298.15 +1;; 6000 N!',
    'FUNCTION GHSERAL 298.15+1; 6000 N!',
    'FUNCTION GHSERAL 100+5*T; 6000 N!',
    'PARAMETER G(FCC_A1,AL:VA;0) 298.15 +1; 6000 N REF0 !',
    'PARA G(FCC_A1,AL:VA) 298.15 +1; 6000 N !',
    'PAR G ( FCC_A1 , AL : VA ; 0 ) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL,NI:VA;1) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,NI,AL:VA;1) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL NI:VA;1) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,,AL:VA;01) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL%:VA%;2) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL,NI:VA;0) 298.15 +1; 6000 N!',
    'PARAMETER L(LIQUID,AL,NI;0) 298.15 +1; 6000 N !',
    'PARAMETER TC(FCC_A1,AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER BMAG(FCC_A1,AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER BM(FCC_A1,AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER MQ(FCC_A1&AL,AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER MQ(FCC_A1 & AL,AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,*:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,X1:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL:VA;0) 298.15 +1; 6000 N\n REF1 !',
    'P G(FCC_A1,AL:VA;0) 298.15 +1; 6000 N !',
    'SPECIES AL2 AL2!',
    'SPECIES AL2NI3 AL2NI3/-2!',
    'SPECIES AL+ AL1/+1!',
    'SPECIES ALNI% AL0.5NI.5!',
    'SPECIES ALNI ALNI!',
    'SPECIES ALO AL1 NI 2!',
    'SPEC AL2 AL2 !',
    'ELEM CU FCC_A1 63.546 5004.1 33.15 !',
    'ELEMENT CU FCC_A1 63.546 5004.1 33.15 REF!',
    'ELEMENT CU FCC_A1 63.546 5004.1!',
    'PHASE BCC_A2 %B 2 1 3 !',
    'PHASE BCC_A2 %B 2 1 3 JUNK!',
    'PHASE BCC_A2:B %B 2 1 3.0 !',
    'PHASE BCC_A2 %B 2 1 3 ! TYPE_DEF B GES A_P_D BCC_A2 MAGNETIC -1.0 0.4 !',
    'PHASE BCC_A2 % 2 1 3 ! CONST BCC_A2 :AL,NI : VA% : !',
    'PHASE BCC_A2 % 2 1 3 ! CONSTITUENT BCC_A2:AL:VA: !',
    'PHASE BCC_A2 % 2 1 3 ! CONSTITUENT BCC_A2 :AL NI:VA: !',
    'TYPE_DEF A GES A_P_D FCC_A1 MAGNETIC -3 0.28 !',
    'TYPE_DEFINITION B SEQ * !',
    'TYPE-DEF C SEQ * !',
    'DEFINE_SYSTEM_DEFAULT ELEMENT 2 !',
    'DEF ELEMENT 2 !',
    'D ELEMENT 2 !',
    'DEFAULT_COMMAND DEF_SYS_ELEMENT VA /- !',
    'TEMPERATURE_LIMITS 298.15 6000 !',
    'TEMP-LIM 298.15 6000 !',
    'DATABASE_INFO anything at all, even ( ) : , !',
    'VERSION_DATE Last update 2026-12-09 !',
    'ADD_REFERENCES whatever !',
    'LIST_OF_REFERENCES NUMBER SOURCE !',
    'ASSESSED_SYSTEMS AL-NI(TDB +FCC_A1) !',
    'ZEROVOLUME_SPECIES VA !',
    'REFERENCE_FILE X !',
    '   !',
    ' $ a comment with ! inside\n!',
]


@pytest.mark.parametrize('snippet', ODD_VALID)
def test_odd_valid_commands_load_identically(snippet, raw_grammar):
    for command in _commands(snippet):
        _check_command(raw_grammar, command)
    _assert_same_load(HEADER + snippet + '\n')


# Invalid commands. Errors (type, message, and loc/line/column of a ParseException) must
# be the same with and without the fast tokenizer.
INVALID = [
    'FUNCTION GHSERAL 298.15 +1 6000 N !',
    'FUNCTION GHSERAL 298.15 ; 6000 N !',
    'FUNCTION GHSERAL 298.15 +1; 6000 N REF1 REF2 !',
    'FUNCTION GHSERAL 298.15 +1+; 6000 N !',
    'FUNCTION GHSERAL 298.15 +1..2; 6000 N !',
    'FUNCTION GHSERAL 298.15 +2.98D2; 6000 N !',
    'FUNCTION GHSERAL 298.15 +T.REAL; 6000 N !',
    'FUNCTION GHSERAL 298.15 +(); 6000 N !',
    'FUNCTION GHSERAL 298.15 +1//2; 6000 N !',
    'FUNCTION GHSERAL 298.15 *T; 6000 N !',
    'FUNCTION GHSERAL 298.15 +F(*T); 6000 N !',
    'FUNCTION GHSERAL 298.15 +LN(FCC.A1); 6000 N !',
    'FUNCTION GHSERAL 298.15 +T^2; 6000 N !',
    'FUNCTION GHSERAL 298.15 +LAMBDA; 6000 N !',
    'FUNCTION GHSERAL 298.15 +1; 6000 N ! FUNCTION GHSERAL 298.15 +2; 6000 N !',
    'FUNCTION GHSERAL 298.15 NIX+1; 6000 N !',
    'FUNCTION GHSERAL 298.15 +1; 6000 Y !N',
    'FUNC 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL:VA;0) 298.15 +1; 6000 N REF0 REF1 !',
    'PARAMETER G(FCC_A1,AL::VA;0) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL:VA;) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL:VA;0 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1 AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL,:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER XYZ(FCC_A1,AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER MQ(FCC_A1&ALX,AL:VA;0) 298.15 +1; 6000 N !',
    'PARAMETER G(FCC_A1,AL:VA;0) 298.15 +1; 6000 N\n JUNK JUNK !',
    'PARAMETER G(FCC_A1,AL:VA;0)!',
    'PAR!',
    'XYZZY 1 2 3 !',
    'ELEMENT CU FCC_A1 63.546 5004.1 33.15 1!',
    'ELEMENT CUX FCC_A1 63.546 5004.1 33.15 !',
    'ELEMENT CU FCC_A1 63.546 1.E3 33.15 !',
    'SPECIES AL2 !',
    'SPECIES AL2 AL2/!',
    'SPECIES AL2 AL2/+-1!',
    'SPECIES AL2 AL1.E3!',
    'PHASE BCC_A2 %B 2 !',
    'PHASE BCC_A2 %B !',
    'PHASE BCC_A2 %B 2.5 1 1 !',
    'CONSTITUENT FCC_A1 :AL,NI : VA !',
    'CONSTITUENT FCC_A1 AL,NI : VA : !',
    'CONSTITUENT NOPHASE :AL:VA: !',
    'CONSTITUENT FCC_A1 :AL,XX : VA : !',
    'TYPE_DEFINITION !',
    'TYPE_DEFINITION AB SEQ * !',
    'DIFFUSION FOO FCC_A1 !',
]


@pytest.mark.parametrize('snippet', INVALID)
def test_invalid_commands_raise_identically(snippet, raw_grammar):
    for command in _commands(snippet):
        _check_command(raw_grammar, command)
    _assert_same_load(HEADER + snippet + '\n')


def test_parse_error_location_is_unchanged():
    "The ParseException of a bad command after many fast-path commands points at the original text."
    text = HEADER + 'FUNCTION GHSERAL 298.15 +1; 6000 N !\n$ comment ! here\nPARAMETER G(FCC_A1,AL::VA;0) 298.15 +1; 6000 N !\n'
    result, _ = _load(text, fast=True)
    assert result[:2] == ('raised', 'ParseException')
    assert result == _load(text, fast=False)[0]
    assert result[4] == text.count('\n', 0, text.index('PARAMETER')) + 1  # lineno


def test_fast_tokenizer_fuzz(raw_grammar):
    "Random edits of real commands: whenever the fast tokenizer accepts one, pyparsing agrees."
    rnd = random.Random(1234)
    text = (files(pycalphad.tests.databases) / 'alnipt.tdb').read_text()
    commands = _commands(text)
    pieces = [' ', '  ', '', ',', ';', ':', '(', ')', '&', '%', 'N', 'Y', '\r', '1', '1.', '.5', 'E3', 'REF', '+T',
              'AL', 'G', 'PAR ', 'FUN ', '-', '/', '*', '!']
    accepted = 0
    for _ in range(3000):
        c = rnd.choice(commands)
        for _ in range(rnd.randint(1, 3)):
            i = rnd.randrange(len(c) + 1)
            j = min(len(c), i + rnd.randint(0, 3))
            c = c[:i] + rnd.choice(pieces) + c[j:]
        for command in c.split('!'):
            if command:
                accepted += _check_command(raw_grammar, command)
    assert accepted > 500


def test_keyword_resolution():
    "Abbreviated commands resolve to the commands the grammar would try, in its order."
    assert tdb._matching_commands('PARAMETER') == ('PARAMETER',)
    assert tdb._matching_commands('PAR') == ('PARAMETER',)
    assert tdb._matching_commands('P') == ('PHASE', 'PARAMETER')
    assert tdb._matching_commands('TYPE-DEF') == ('TYPE_DEFINITION',)
    assert tdb._matching_commands('D')[0] == 'DEFINE_SYSTEM_DEFAULT'
    assert tdb._matching_commands('XYZZY') == ()
    assert tdb._matching_param_type('G') == 'G'
    assert tdb._matching_param_type('BMAG') == 'BMAGN'
    assert tdb._matching_param_type('XYZZY') is None
    # The keyword caches are keyed on the exact candidate string and bounded
    assert tdb._matching_commands.cache_info().maxsize is not None
    assert tdb._matching_param_type.cache_info().maxsize is not None


def test_sympify_string_cache():
    a = tdb._sympify_string('+GHSERAL#+1.5*T*LN(T)')
    b = tdb._sympify_string('+GHSERAL#+1.5*T*LN(T)')
    assert a == b
    assert tdb._sympify_string_cached.cache_info().maxsize is not None
    # Errors are not cached: they are raised every time, with the same message
    for _ in range(2):
        with pytest.raises(ValueError, match='not in whitelist: T.real'):
            tdb._sympify_string('T.real')
        with pytest.raises(SyntaxError):
            tdb._sympify_string('1..2')


@pytest.mark.parametrize('expr', ['()', '( )', '*X', 'F(*X)', 'F( **X)', 'T.X', 'T . X', '1 .X', '(T).X', '1..X',
                                  '1//2', 'F()', 'X(1)(*Y)', 'not T', 'T if T else T', 'T[1]', '-T,T', 'T<1', "'A'"])
def test_whitelist_precheck_only_skips_safe_strings(expr):
    "_only_whitelisted_nodes never vouches for a string whose AST has a node outside the whitelist."
    try:
        nodes = ast.Expression(ast.parse(expr).body[0].value)
    except SyntaxError:
        return
    if tdb._only_whitelisted_nodes(expr):
        assert all(type(n) in tdb._AST_WHITELIST for n in ast.walk(nodes)), expr


def test_whitelist_precheck_random_strings():
    rnd = random.Random(99)
    pieces = ['T', 'X', 'GHSERAL', '_', 'ln', 'log', 'exp', 'LN', 'lnx', '1', '07', '1.5', '.5', '1.', '1E5', '1.E-3',
              '1_0', '0X1F', '2J', '...', '+', '-', '*', '**', '/', '//', '(', ')', ' ', '.', 'E', 'J']
    vouched = 0
    for _ in range(20000):
        expr = ''.join(rnd.choice(pieces) for _ in range(rnd.randint(1, 8)))
        try:
            nodes = ast.Expression(ast.parse(expr).body[0].value)
        except Exception:
            continue
        if tdb._only_whitelisted_nodes(expr):
            vouched += 1
            assert all(type(n) in tdb._AST_WHITELIST for n in ast.walk(nodes)), expr
    assert vouched > 1000


def test_repeated_loads_are_identical():
    "Loading the same database twice (warm caches) gives the same result as the first load."
    text = (files(pycalphad.tests.databases) / 'alcrni.tdb').read_text()
    first = _load(text, fast=True)
    second = _load(text, fast=True)
    assert first == second
    assert Database.from_string(text, fmt='tdb') == Database.from_string(text, fmt='tdb')


def test_fast_path_does_not_import_pyparsing_grammar(monkeypatch):
    "Files the fast tokenizer covers completely never build the pyparsing grammar."
    def fail(*args, **kwargs):
        raise AssertionError('pyparsing grammar built')
    monkeypatch.setattr(tdb, '_tdb_grammar', fail)
    Database(str(files(pycalphad.tests.databases) / 'alcrni.tdb'))

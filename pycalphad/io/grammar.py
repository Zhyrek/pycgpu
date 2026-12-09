""""Common pyparsing grammar patterns."""

import re

regex_after_decimal = r'([0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)'

_LAZY_PYPARSING = None


def _init_pyparsing():
    global _LAZY_PYPARSING
    if _LAZY_PYPARSING is None:
        from pyparsing import alphas, nums
        from pyparsing import Group, OneOrMore, Optional, Regex, Suppress, Word

        pos_neg_int_number = Word('+-' + nums).set_parse_action(lambda t: [int(t[0])])  # '+3' or '-2' are examples
        # matching float w/ regex is ugly but is recommended by pyparsing
        float_number = Regex(r'[-+]?([0-9]+\.(?!([0-9]|[eE])))|{0}'.format(regex_after_decimal)) \
            .set_parse_action(lambda t: [float(t[0])])

        chemical_formula = Group(OneOrMore(Word(alphas, min=1, max=2) + Optional(float_number, default=1.0))) + \
                           Optional(Suppress('/') + pos_neg_int_number, default=0)
        _LAZY_PYPARSING = {
            'pos_neg_int_number': pos_neg_int_number,
            'float_number': float_number,
            'chemical_formula': chemical_formula,
        }
    return _LAZY_PYPARSING


def __getattr__(name):
    if name in ('pos_neg_int_number', 'float_number', 'chemical_formula'):
        val = _init_pyparsing()[name]
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


reg_symbol = r'([A-z][A-z]?)'
reg_amount = r'([-+]?([0-9]+\.(?!([0-9]|[eE])))|([0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?))?'
reg_charge = r'/([+-]?[0-9]+)'
chem_regex = reg_symbol + reg_amount
_CHEM_RE = re.compile(chem_regex)
_CHARGE_RE = re.compile(reg_charge)


def parse_chemical_formula(formula):
    """"""
    matches = _CHEM_RE.findall(formula)
    sym_amnts = [(m[0], float(m[1]) if m[1] != '' else 1.0) for m in matches]
    charge = _CHARGE_RE.search(formula)
    if charge is None:
        charge = 0
    else:
        charge = int(charge.groups()[0])
    return (sym_amnts, charge)

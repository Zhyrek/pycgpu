import pytest

from pycalphad.io.cs_dat import TokenParser, TokenParserError, parse_header


@pytest.mark.parametrize(
    ("extras", "blank_lines"),
    [("", ""), ("  7  8", ""), ("\t7   8  9   ", "\n  \t")],
)
def test_parse_header_discards_only_second_line_extra_tokens(extras, blank_lines):
    toks = TokenParser(
        "title\n"
        f"2 1 1 0{extras}\n"
        f"{blank_lines}AL NI\n"
        "26.9815 58.6934\n"
        "2 1 2\n"
        "2 3 4\n"
    )

    assert toks.parse(str) == "title"
    header = parse_header(toks)

    assert header.list_soln_species_count == [1]
    assert header.num_stoich_phases == 0
    assert header.pure_elements == ["AL", "NI"]
    assert header.pure_elements_mass == [26.9815, 58.6934]
    assert header.gibbs_coefficient_idxs == [1, 2]
    assert header.excess_coefficient_idxs == [3, 4]


def test_parse_header_extras_do_not_hide_later_malformed_line():
    toks = TokenParser("title\n1 1 1 0 7 8\nAL\nnot-a-mass\n")

    assert toks.parse(str) == "title"
    with pytest.raises(TokenParserError, match="not-a-mass"):
        parse_header(toks)


def _lookahead_reference(parser, i):
    "TokenParser.__getitem__ as it was: a fresh TokenParser over the remaining text."
    from collections import deque
    lines = "\n".join(deque([" ".join(parser._tokens_deque)]) + parser._lines_deque)
    tmp_parser = TokenParser(lines)
    if i > 0:
        for _ in range(i - 1):
            tmp_parser._next()
    return tmp_parser._next()


def test_token_parser_lookahead_matches_reference():
    "Lookahead (toks[i]) returns the same token as before at every position, and does not consume."
    text = "a b\n\n  c\t d \n\ne\n  \nf g h\n\n"
    toks = TokenParser(text)
    while True:
        for i in range(-1, 12):
            try:
                expected = _lookahead_reference(toks, i)
            except IndexError:
                with pytest.raises(IndexError):
                    toks[i]
            else:
                assert toks[i] == expected
        line_number = toks._line_number
        try:
            toks._next()
        except IndexError:
            break
        assert toks._line_number >= line_number

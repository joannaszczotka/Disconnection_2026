"""Science-style table rules: three horizontal hairlines, no vertical lines.

Thirteen of the fifteen supplementary tables draw their own borders this way -- a rule
above the header, a rule under it, and a rule under the last row, with no vertical lines
anywhere. Two (S1 and S12) used python-docx's built-in "Table Grid" style instead, which
boxes every cell. That reads as a spreadsheet next to the others.

`hairline(table)` applies the house rules to a FINISHED table (all rows added), so it is
a one-line replacement for `t.style = "Table Grid"` moved to after the row loop.
"""
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

THIN = {"val": "single", "sz": "4", "color": "000000"}
NONE_B = {"val": "nil"}


def _set_cell_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge, val in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val.get("val", "single"))
        el.set(qn("w:sz"), val.get("sz", "4"))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), val.get("color", "000000"))
        tcBorders.append(el)
    tcPr.append(tcBorders)


def hairline(table):
    """Rule above the header, under the header, and under the last row. No verticals."""
    table.style = None
    nrows = len(table.rows)
    for i, row in enumerate(table.rows):
        for cell in row.cells:
            _set_cell_border(
                cell,
                left=NONE_B, right=NONE_B,
                top=THIN if i <= 1 else NONE_B,
                bottom=THIN if (i == 0 or i == nrows - 1) else NONE_B)
    return table

"""One page geometry for every supplementary table.

The journal requires 1 inch margins on all four sides. Portrait 8.5 x 11 then leaves
6.5 inches of usable width, and that is the only width any of these tables may assume.

Seven tables were landscape (S3, S7, S8, S9, S13, S14, S15) and the rest used 0.5-1.25
inch margins, so every one of them was laid out against a different width. None of the
landscape ones needed to be: measured as widest-cell characters per inch, all seven land
between 11 and 18 ch/in at 6.5 inches, and S5/S6 already render comfortably at 16 ch/in
with fifteen columns. The landscape pages were habit, not necessity.

No script sets explicit column widths -- the tables autofit to the usable width -- so
normalising the section is enough to reflow them. Applied immediately before the save so
it overrides whatever the script set earlier, and cannot be forgotten by a new table.
"""
from docx.enum.section import WD_ORIENT
from docx.shared import Inches, Pt

USABLE_IN = 6.5          # 8.5 - 1 - 1


CHAR_IN = 0.063          # ~width of one 8 pt Arial character, with a little slack
PAD_IN = 0.10            # Word's default cell padding, left + right


def _fit_tables(doc, usable_in=USABLE_IN):
    """Fit every table into `usable_in` WITHOUT breaking words.

    The first version of this scaled all columns by one factor. That is wrong: a column
    holding "Forebrain" has a hard floor of one word's width, and squeezing it below that
    makes Word break the word character by character, stacking it vertically. A column of
    single letters is worse than a slightly wider table.

    So each column is given its longest WORD as a floor, and whatever is left over is
    shared out in proportion to how much text the column actually holds. Only when the
    floors alone exceed the page does everything scale down together -- at that point the
    table genuinely does not fit and the fix is fewer columns, not narrower ones.
    """
    for t in doc.tables:
        ncols = len(t.columns)
        if not ncols:
            continue
        # A long token with no break opportunity ("Basal_Ganglia") sets the column's
        # floor all by itself. Underscores in these labels are an artefact of the column
        # names they came from, so make them wrappable.
        for r in t.rows:
            for c in r.cells:
                for par in c.paragraphs:
                    for run in par.runs:
                        if "_" in run.text and max(map(len, run.text.split())) > 8:
                            run.text = run.text.replace("_", " ")
        floors, loads = [], []
        for i in range(ncols):
            longest_word, longest_cell = 1, 1
            for r in t.rows:
                txt = r.cells[i].text
                longest_cell = max(longest_cell, len(txt))
                for w in txt.split():
                    longest_word = max(longest_word, len(w))
            floors.append(longest_word * CHAR_IN + PAD_IN)
            loads.append(longest_cell)
        need = sum(floors)
        if need >= usable_in:
            # The floors do not fit at the current font. Squeezing the columns anyway is
            # what stacked "Forebrain" into a column of single letters. Give up font size
            # instead, down to a 7 pt floor -- normal for a wide supplementary table, and
            # it shrinks every floor in proportion. Only below 7 pt do we scale columns,
            # at which point the table really is too wide and wants fewer columns.
            k = usable_in / need
            new_pt = max(7.0, round(8.0 * k, 1))
            if new_pt < 8.0:
                for r in t.rows:
                    for c in r.cells:
                        for par in c.paragraphs:
                            for run in par.runs:
                                run.font.size = Pt(new_pt)
                shrink = new_pt / 8.0
                floors = [(f - PAD_IN) * shrink + PAD_IN for f in floors]
                need = sum(floors)
            if need >= usable_in:
                widths = [f * (usable_in / need) for f in floors]
            else:
                spare = usable_in - need
                tot = sum(loads) or 1
                widths = [f + spare * (l / tot) for f, l in zip(floors, loads)]
        else:
            spare = usable_in - need
            tot = sum(loads) or 1
            widths = [f + spare * (l / tot) for f, l in zip(floors, loads)]
        t.autofit = False
        for col, w in zip(t.columns, widths):
            col.width = Inches(w)
            for cell in col.cells:                 # Word honours the CELL width
                cell.width = Inches(w)


def portrait_1in(doc, fit=True):
    """8.5 x 11 portrait, 1 inch on all four sides, tables scaled into the text block."""
    for s in doc.sections:
        s.orientation = WD_ORIENT.PORTRAIT
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.left_margin = s.right_margin = Inches(1)
        s.top_margin = s.bottom_margin = Inches(1)
    if fit:
        _fit_tables(doc)
    return doc

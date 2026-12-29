"""Font of all revision 2 figures: Arial from one file, the same as in revision 1.

    import figfont; figfont.use()      # after importing matplotlib.pyplot, before the first figure

The file is /home/<user>/Arial.ttf (FIG_FONT overrides it). A missing file is an error, so that no figure silently falls
back to another font. Text stays text in the PDFs (Type 42), so it can be edited in Illustrator.
"""
import os

PATH = os.environ.get('FIG_FONT', os.path.expanduser('~/Arial.ttf'))


def use():
    import matplotlib
    from matplotlib import font_manager
    if not os.path.isfile(PATH):
        raise FileNotFoundError(f'figure font not found: {PATH} (set FIG_FONT)')
    font_manager.fontManager.addfont(PATH)
    name = font_manager.FontProperties(fname=PATH).get_name()
    matplotlib.rcParams.update({'font.family': name, 'mathtext.fontset': 'custom', 'mathtext.rm': name, 'mathtext.it': name,
                                'mathtext.bf': name, 'mathtext.cal': name, 'mathtext.tt': name,
                                'mathtext.sf': name, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    print(f'font: {name} ({PATH})', flush=True)
    return name

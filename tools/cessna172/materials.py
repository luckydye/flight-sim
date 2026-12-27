"""The materials more than one module uses, so that a colour or a grain is the
same wherever it turns up: `M("leather")`. What only one module needs it makes
itself, with `paint`.

The grains here are kept once, in assets/cessna-172/textures.cheetmesh, which
every part names; a module's own images go into its own parts.
"""
import numpy as np

from . import paint
from .paint import Grain, cells, noise

# The scheme, sRGB.
WHITE, NAVY, ACCENT = "#e9ebec", "#17315f", "#b0272c"           # Outside.
PANEL, GLARE = "#85888a", "#3b3c3e"                              # Panel; glareshield.
TRIM, TRIM_DARK, LINER = "#d3cdc0", "#918b81", "#e4dfd3"         # Cabin plastics; headliner.
LEATHER, LEATHER_DARK, STITCH = "#b58d69", "#8c6b51", "#e6d6b8"  # Seats.
CARPET, BELT = "#746d62", "#4a4b4f"
PRINT, DIAL = "#f6f4ea", "#0f1113"                               # Lettering; a dial's black.
ARC_GREEN, ARC_YELLOW, ARC_RED, BUG = "#2f9e44", "#e3b322", "#cf2b23", "#ee7a1c"
SCREEN_AMBER, SCREEN_GREEN = "#ff8a1f", "#7dff9a"                # Lit digits.


def grains():
    def smooth(a, lo, hi):
        t = np.clip((a - lo) / (hi - lo), 0, 1)
        return t * t * (3 - 2 * t)

    # Full-grain leather: pebbles parted by creases, softly swollen.
    _, edge, value = cells(1024, 150, 1)
    pebble = smooth(edge, 0.0, 0.34)
    swell = noise(1024, 2, 14, 2)
    leather = Grain("leather", 0.24, pebble * 5.5e-5 + noise(1024, 60, 300, 3) * 1.2e-5 + swell * 8e-5,
                    0.60 - 0.13 * pebble + 0.04 * swell, 0.93 + 0.07 * pebble + 0.05 * swell + 0.03 * (value - 0.5), 0.86 + 0.14 * pebble)
    # Moulded cabin plastic: a fine, shallow leather print.
    _, edge, value = cells(512, 80, 4)
    print_ = smooth(edge, 0.0, 0.4)
    vinyl = Grain("vinyl", 0.12, print_ * 5e-5 + noise(512, 3, 20, 5) * 2e-5, 0.62 - 0.08 * print_, 0.96 + 0.04 * print_)
    # Powder coat, knobs and small mouldings: orange peel.
    peel = noise(512, 18, 90, 6, 0.6)
    plastic = Grain("plastic", 0.05, peel * 1.1e-5, 0.50 + 0.05 * peel)
    # Enamel on aluminium: nearly flat, a little uneven in its gloss.
    ripple = noise(512, 2, 12, 7)
    enamel = Grain("enamel", 0.60, ripple * 2.5e-5, 0.30 + 0.05 * noise(512, 3, 60, 8), 1.0 + 0.012 * ripple)
    # Cut-pile carpet.
    near, edge, value = cells(512, 90, 9)
    carpet = Grain("carpet", 0.12, (1 - smooth(near, 0.0, 0.8)) * 9e-4 + noise(512, 3, 16, 10) * 2e-4, 0.96, 0.62 + 0.5 * value * (1 - 0.5 * near) + 0.08 * noise(512, 2, 10, 11), 0.45 + 0.55 * (1 - smooth(near, 0.2, 0.9)))
    # Woven cloth: the headliner, belts and visors.
    p = (np.arange(512) + 0.5) / 512 * np.pi * 2 * 32
    x, y = np.meshgrid(p, p)
    weave = np.where(np.sin(x / 2) * np.sin(y / 2) > 0, np.abs(np.sin(x)), np.abs(np.sin(y)))
    cloth = Grain("cloth", 0.05, weave * 1.6e-4 + noise(512, 4, 40, 12) * 3e-5, 0.92, 0.86 + 0.16 * weave + 0.05 * noise(512, 2, 24, 13), 0.7 + 0.3 * weave)
    # Metal brushed along u.
    rng = np.random.default_rng(14)
    stroke = np.fft.irfft(np.fft.rfft(rng.standard_normal((512, 512)), axis=1) * np.exp(-np.arange(257) / 5.0), 512, axis=1)
    stroke /= stroke.std() * 3
    brushed = Grain("brushed", 0.10, stroke * 4e-6, 0.36 + 0.09 * stroke, 1.0 + 0.05 * stroke)
    # Tyres, mats and grips.
    rubber = Grain("rubber", 0.08, noise(512, 20, 160, 15, 0.4) * 2.5e-5, 0.86 + 0.05 * noise(512, 2, 30, 16), 1.0 + 0.08 * noise(512, 2, 40, 17))
    return dict(leather=leather, vinyl=vinyl, plastic=plastic, enamel=enamel, carpet=carpet, cloth=cloth, brushed=brushed, rubber=rubber)


MADE = {}
IMAGES = []


def init():
    """Makes them all; once a run, before any part is built."""
    import bpy
    g = grains()
    MADE.update(
        # Cockpit.
        panel=g["plastic"].material("panel", PANEL, rough=0.06),
        glare=g["leather"].material("glare", GLARE, rough=0.22, normal_scale=0.7),
        plastic_black=g["plastic"].material("plastic_black", "#2c2e31"),
        plastic_grey=g["plastic"].material("plastic_grey", "#858789"),
        plastic_ivory=g["plastic"].material("plastic_ivory", "#ded9cb"),
        plastic_red=g["plastic"].material("plastic_red", "#b3221d", rough=-0.12),
        rubber=g["rubber"].material("rubber", "#2b2c2e"),
        # Cabin.
        trim=g["vinyl"].material("trim", TRIM),
        trim_dark=g["vinyl"].material("trim_dark", TRIM_DARK),
        leather=g["leather"].material("leather", LEATHER),
        leather_dark=g["leather"].material("leather_dark", LEATHER_DARK),
        leather_black=g["leather"].material("leather_black", "#29282a"),
        liner=g["cloth"].material("liner", LINER),
        belt=g["cloth"].material("belt", BELT, rough=-0.25),
        carpet=g["carpet"].material("carpet", CARPET),
        stitch=paint.material("stitch", STITCH, 0.8),
        # Metal.
        chrome=paint.material("chrome", "#dfe2e5", 0.08, 1.0),
        steel=g["brushed"].material("steel", "#a7abb0", metal=1.0),
        aluminium=g["brushed"].material("aluminium", "#c4c7ca", metal=1.0, rough=0.08),
        dark_metal=g["brushed"].material("dark_metal", "#4a4d51", metal=1.0, rough=0.04),
        # Outside.
        white=g["enamel"].material("white", WHITE),
        navy=g["enamel"].material("navy", NAVY),
        accent=g["enamel"].material("accent", ACCENT),
        tyre=g["rubber"].material("tyre", "#1f2022"),
        black=paint.material("black", "#060607", 0.9),            # Holes, gaps and seams.
        # Print on small mouldings.
        print=paint.material("print", PRINT, 0.6),
    )
    IMAGES[:] = [image for image in bpy.data.images if image.users]


def M(name):
    return MADE[name]

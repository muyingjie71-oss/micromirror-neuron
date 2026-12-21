"""Extended Data Tables 1 and 2, typeset as pictures (Nature takes Extended Data tables as image files).

Table 1 compares published optical nonlinearities for optical neural networks with the requirements of the paper. Its
superscripts are the numbers of the works in the reference list of the paper (REFS below), and its notes a and b are in
the legend of the table. Table 2 lists the parameters of the simulations. The titles of both tables are in their legends.
Arial 6.5 pt, rules above and below the header and at the foot, no vertical rules.
Writes extended_data_table1.* and extended_data_table2.* (SVG with text kept as text, PDF, PNG) to output/.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the tables are written here

from extended_data_common import MM, axes_mm, ed_style, new_fig, save   # noqa: E402
import matplotlib.pyplot as plt                                          # noqa: E402

ed_style()

# Numbers of the cited works in the reference list of the paper
REFS = {"Li 2023": 10, "Feldmann 2019": 11, "Zuo 2019": 12, "Canora 2025": 36, "Bandyopadhyay 2024": 4, "Feng 2025": 37,
        "Wang 2023": 5, "Sun 2026": 38, "Michaeli 2026": 24, "Xia 2024": 18}


def ref(*works, note=""):
    """Superscript reference numbers (and a note letter) for a cell."""
    s = "{,}".join(str(REFS[w]) for w in works) + (f"{{,}}{note}" if note else "")
    return f"$^{{{s}}}$"


def wrap(text, width_mm, renderer, fig, size, weight="normal"):
    """Greedy word wrap by the rendered width of the text (mm)."""
    lines = []
    for para in str(text).split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = (cur + " " + word).strip()
            t = fig.text(0, 0, trial, fontsize=size, fontweight=weight)
            width = t.get_window_extent(renderer).width / fig.dpi * 25.4
            t.remove()
            if width <= width_mm or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def table(cols, rows, W_MM=183.0, FS=6.5):
    """cols: (header, width mm). rows: lists of cell strings; a row that is a single string is a group heading."""
    LINE, PAD = FS * 1.22 / 72 * 25.4, 0.9
    fig = plt.figure(figsize=(W_MM * MM, 100 * MM))
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    widths = [w for _, w in cols]
    x0s = np.cumsum([0.0] + widths[:-1]) + 1.0
    head = [wrap(h, w - 1.6, r, fig, FS, "bold") for h, w in cols]
    body = [("group", [[row]]) if isinstance(row, str) else ("row", [wrap(c, w - 1.6, r, fig, FS) for c, (_, w) in zip(row, cols)])
            for row in rows]
    h_head = max(len(h) for h in head) * LINE + 2 * PAD
    h_body = sum((max(len(c) for c in cells) * LINE + 2 * PAD) if kind == "row" else (LINE + 1.6 * PAD) for kind, cells in body)
    H = h_head + h_body + 1.2
    plt.close(fig)
    fig = new_fig(W_MM, H)
    ax = axes_mm(fig, 0, 0, W_MM, H)
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.6
    ax.plot([1.0, W_MM - 1.0], [y, y], color="k", lw=0.6)
    for x0, h in zip(x0s, head):
        for k, ln in enumerate(h):
            ax.text(x0, y - PAD - k * LINE, ln, fontsize=FS, fontweight="bold", ha="left", va="top")
    y -= h_head
    ax.plot([1.0, W_MM - 1.0], [y, y], color="k", lw=0.4)
    for kind, cells in body:
        if kind == "group":
            ax.text(1.0, y - 0.8 * PAD, cells[0][0], fontsize=FS, fontstyle="italic", ha="left", va="top")
            y -= LINE + 1.6 * PAD
            continue
        hrow = max(len(c) for c in cells) * LINE + 2 * PAD
        for x0, c in zip(x0s, cells):
            for k, ln in enumerate(c):
                ax.text(x0, y - PAD - k * LINE, ln, fontsize=FS, ha="left", va="top")
        y -= hrow
        ax.plot([1.0, W_MM - 1.0], [y, y], color="0.75", lw=0.3)
    ax.plot([1.0, W_MM - 1.0], [y, y], color="k", lw=0.6)
    return fig, H


# ================================================================== Table 1: published optical nonlinearities
COLS1 = [("Mechanism", 33.0), ("Light controls light", 17.0), ("No nonlinear material", 20.0), ("No electronics", 17.0),
         ("No optical resonance or interference", 24.0), ("Gain", 15.0), ("Light per activation", 30.0), ("Response", 25.0)]
ROWS1 = [
    ["Second-order nonlinear waveguide" + ref("Li 2023"), "Yes", "No: periodically poled lithium niobate", "Yes",
     "No: quasi-phase matching, coherent bias pulse", "No", "16 fJ, with a 270 fJ bias pulse", "About 75 fs"],
    ["Phase-change material on a microring" + ref("Feldmann 2019"), "Yes", "No: GST", "Yes", "No: microring",
     "No: reset after each firing", "430 pJ threshold (200 ns pulse)", "200 ns pulse, then a reset"],
    ["Electromagnetically induced transparency in atoms" + ref("Zuo 2019", "Canora 2025"), "Yes", "No: rubidium atoms",
     "Not stated (heated cell or cold atoms)", "No: atomic resonance", "No", "About 100 µW, continuous", "Not reported"],
    ["Photodiode driving a microring" + ref("Bandyopadhyay 2024"), "Yes", "Yes", "No: photocurrent and bias", "No: microring", "No",
     "About 30 fJ (about 3 pJ with the amplifier)", "About 1 ns"],
    ["Photodiode and liquid crystal" + ref("Feng 2025"), "Yes", "Yes", "No: 4–5.5 V bias", "Yes, between crossed polarizers", "No",
     "60–280 fJ per pixel", "About 10 ms"],
    ["Image intensifier" + ref("Wang 2023"), "Yes", "No: photocathode, microchannel plate, phosphor", "No: high voltage", "Yes",
     "Yes, about 800", "Threshold not given", "About 20 µs"],
    ["Optomechanical microcavity, simulated" + ref("Sun 2026", note="a"), "Yes", "Yes", "Yes", "No: high-Q whispering-gallery cavity",
     "No", "Microwatt threshold", "Not given"],
    ["Light-pressure membrane mirror, design" + ref("Michaeli 2026", note="b"), "Phase only", "Yes", "Yes",
     "No: the phase becomes brightness only by interference", "No", "About 24 mW for a phase of 2π",
     "Resonance 5.9 kHz, quality factor about 49,000"],
    ["Multiple-scattering cavity" + ref("Xia 2024"), "No: nonlinear only in the data written to a micromirror device", "Yes",
     "No: the data are written electronically", "No: coherent speckle", "Not applicable", "About 21 mW continuous, whole system",
     "Order switched at about 20 kHz"],
    ["This work: light-pushed mirror and total internal reflection (simulated)", "Yes", "Yes", "Yes",
     "Yes: the signal light may be incoherent, the read beam is collimated", "Yes: separate read beam",
     "Signal light 1.05 mW (22–199 nJ per operation), read light 6.8 mW (144–1,287 nJ per operation)", "21–189 µs"],
]
fig, H1 = table(COLS1, ROWS1)
save(fig, "extended_data_table1")
plt.close(fig)

# ================================================================== Table 2: parameters of the simulations
COLS2 = [("Quantity", 42.0), ("Value", 99.0), ("Where", 40.0)]
ROWS2 = [
    "Prism and read beam",
    ["Glass", "Refractive index 1.5, critical angle 41.8°", "All figures"],
    ["Prism and read beam", "Right-angle prism, read beam at 30° to the mirror normal. At rest it meets the long face at 43.8°, past the "
     "critical angle", "Fig. 1"],
    ["Read beam", "Gaussian, 4.46 times narrower than its swing at half maximum (5.02 resolvable directions)", "Figs 1–5"],
    ["Swing of the read beam", "1° (Figs 2, 3) and 3° (Figs 4, 5), scanned from 1° to 30°", "Figs 1–5, Extended Data Figs 1, 2"],
    "Mirror and hinge",
    ["Mirror", "40 µm across, 100 nm of silicon nitride (3,100 kg/m³). A second design 10 µm across and 20 nm thick",
     "Fig. 5, Extended Data Fig. 6"],
    ["Silicon layer, gap, hinges", "Layer 3 µm thick, mirror 3 µm above the glass, two torsion hinges 60 µm long", "Fig. 5a"],
    ["Swing of the mirror", "Nλ/(2D) = 1.85° for N = 5.02, λ = 514 nm, D = 40 µm", "Fig. 5"],
    ["Hinge stiffness", "kBT/(εθ)² with jitter ε = 3% of the swing θ at T = 295 K (kB, Boltzmann constant), natural frequency 1.68 kHz, "
     "quality factor 10,000 in vacuum", "Fig. 5b"],
    ["Signal light that moves the mirror through its swing", "1.05 mW, landing at the edge of the mirror", "Figs 4b, 5"],
    ["Read light per neuron", "6.8 mW in the deep networks. 1.7 and 3.4 mW for comparison", "Fig. 4, Extended Data Figs 3, 4"],
    ["Light limit", "The weights that a neuron sends to the next layer, summed in absolute value, are held below G·P·σ, with P its read "
     "light, σ the standard deviation of its output and G = 3°/(1.05 mW). Fan-out optics taken as lossless",
     "Fig. 4c–f, Extended Data Figs 3, 4"],
    "Networks",
    ["Neurons and readout", "64 micromirror neurons per layer, 1, 2, 4 or 8 layers (16 and 32 in Extended Data Fig. 4), read by "
     "detectors and a linear electronic weighted sum", "Figs 2–5"],
    ["References", "Digital networks with ReLU units and the same standardization between layers, and the one-layer network without "
     "its activation (linear model), all without noise", "Figs 2–4, Extended Data Figs 2, 4, 5"],
    ["Output noise", "1% of full scale on every output", "Figs 2–5"],
    ["Thermal jitter", "3% of the swing on every mirror (scanned from 1% to 30% in Fig. 5c), none in Figs 2 and 3 (tested in "
     "Supplementary Table 2)", "Figs 4, 5"],
    ["Control with linear responses", "Each neuron's response replaced by its tangent at its working point in the trained network of "
     "the same seed (mean read-beam direction over 2,048 training images), then trained again from the same start",
     "Fig. 4e,f, Extended Data Fig. 5"],
    ["Training", "Adam, weight decay 0.0001, batch 256, learning rate decaying as a cosine to 5% of its start, gradients clipped at "
     "norm 5", "Figs 2–5"],
    ["Learning rate", "Chosen for each setting by the validation accuracy of seed 0 and kept for seeds 1–4. Networks with the light "
     "limit use the rates of the same networks without it. 16 layers: 0.0003. 32 layers: 0.001, 0.0003, 0.0001 (shown) and 0.00003. "
     "Digital networks of 16 and 32 layers: 0.001 and 0.01, the better shown", "Figs 2–5, Extended Data Fig. 4"],
    ["Epochs", "100 (image tasks), 300 (two-dimensional tasks and vowels), 30 (Fig. 5c)", "Figs 2–5"],
    ["Networks per setting", "Five (seeds 0–4). One for each learning rate at 32 layers and for the digital networks of 16 and 32 "
     "layers", "Figs 2–5, Extended Data Fig. 4"],
    "Data",
    ["Tasks", "Circles, moons, XOR and two spirals (3,000 points each, 600 of them for testing), MNIST, Fashion-MNIST, CIFAR-10, "
     "BloodMNIST (28 × 28) and spoken vowels (Deterding)", "Figs 2, 3"],
    ["Splits", "10% of each training set held out for validation (fixed), test sets as published, pixels standardized per colour "
     "channel", "Figs 2–5"],
]
fig, H2 = table(COLS2, ROWS2)
save(fig, "extended_data_table2")
plt.close(fig)
print(f"heights: {H1:.1f} mm and {H2:.1f} mm")

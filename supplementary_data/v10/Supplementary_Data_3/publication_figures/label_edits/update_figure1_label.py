#!/usr/bin/env python3
"""Replace one terminology label in Figure 1 without changing plotted data."""
from pathlib import Path
import argparse
import hashlib
import json
import math

import fitz
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixels(page, scale=3):
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--font', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preview', type=Path, required=True)
    args = parser.parse_args()
    assert args.input.resolve() != args.output.resolve()
    original = fitz.open(args.input)
    document = fitz.open(args.input)
    page = document[0]
    rect = fitz.Rect(30.7, 292.5, 147.0, 303.2)
    page.add_redact_annot(rect, fill=(1, 1, 1))
    # The original legend is rasterized. Only its text rectangle is replaced.
    # Preserve the coloured key, neighbouring labels, plot marks and overlays.
    page.apply_redactions(images=2, graphics=0, text=1)
    label = 'HEC8 base composition'
    page.insert_text((31.3, 301.2), label, fontname='FigureLabelSerif',
                     fontfile=str(args.font), fontsize=10.0, color=(0, 0, 0))
    document.subset_fonts()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document.save(args.output, garbage=4, deflate=True)
    result = fitz.open(args.output)
    assert result.metadata == original.metadata
    assert result.embfile_names() == original.embfile_names()
    assert label in result[0].get_text()
    assert result[0].get_text().replace(label+'\n', '') == original[0].get_text()
    before = pixels(original[0])
    after = pixels(result[0])
    assert before.shape == after.shape
    different = np.any(before != after, axis=2)
    allowed = np.zeros(different.shape, dtype=bool)
    x0, y0, x1, y1 = rect
    allowed[math.floor(y0*3)-2:math.ceil(y1*3)+2,
            math.floor(x0*3)-2:math.ceil(x1*3)+2] = True
    outside = int(np.count_nonzero(different & ~allowed))
    assert outside == 0, outside
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    result[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(args.preview)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({
        'change': {'from': 'HEC8 Backbone', 'to': label},
        'source_sha256': sha(args.input),
        'output_sha256': sha(args.output),
        'label_rectangle_points': list(rect),
        'render_scale': 3,
        'changed_pixels': int(np.count_nonzero(different)),
        'changed_pixels_outside_label': outside,
        'metadata_preserved': True,
        'embedded_attachments_preserved': True,
        'numerical_data_unchanged': True,
    }, indent=2)+'\n')
    print(json.dumps({'label': label, 'changed_pixels_outside_label': outside}))


if __name__ == '__main__':
    main()

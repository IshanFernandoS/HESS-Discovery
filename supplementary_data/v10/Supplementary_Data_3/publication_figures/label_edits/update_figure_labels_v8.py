#!/usr/bin/env python3
"""Apply four terminology-only changes to the supplied V7 figure assets.

No data, measurements, microscopy, plots or numerical annotations are generated
or recalculated. A render comparison verifies that only the declared label
rectangles differ. PDF metadata and embedded attachments are not removed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import fitz
import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rgb(value):
    return ((value >> 16 & 255) / 255, (value >> 8 & 255) / 255, (value & 255) / 255)


def render_array(page, scale=3):
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True, help='Unmodified V7 project directory')
    parser.add_argument('--output', type=Path, required=True, help='Output directory containing figures/')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    sans = here / 'fonts' / 'LiberationSans-Regular.ttf'
    serif = here / 'fonts' / 'LiberationSerif-Regular.ttf'
    assert sans.is_file() and serif.is_file(), 'Bundled font files are required.'
    outfigs = args.output / 'figures'
    previews = args.output / 'previews'
    outfigs.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    records = []

    specs = [
        ('figS_retention_spreads20261017.pdf', [
            {'old': 'New specimens', 'new': 'New samples'},
            {'old': '6 specimens', 'new': '6 samples'},
        ]),
        ('figS_filter1_relationships20261018.pdf', [
            {'old': 'New specimens', 'new': 'New samples'},
        ]),
        ('figS06_composition_paths.pdf', None),
        ('figure4_current.pdf', None),
    ]

    for filename, replacements in specs:
        source = args.project / 'figures' / filename
        target = outfigs / filename
        original = fitz.open(source)
        document = fitz.open(source)
        page = document[0]
        metadata_before = document.metadata.copy()
        attachment_names_before = document.embfile_names()
        rectangles = []
        operations = []

        if replacements is not None:
            spans = [span for block in page.get_text('dict')['blocks']
                     for line in block.get('lines', []) for span in line['spans']]
            for replacement in replacements:
                hits = [span for span in spans if span['text'] == replacement['old']]
                assert len(hits) == 1, (filename, replacement, hits)
                span = hits[0]
                rect = fitz.Rect(span['bbox']) + (-.3, -.3, .3, .3)
                rectangles.append(list(rect))
                page.add_redact_annot(rect, fill=False)
                replacement['span'] = span
            page.apply_redactions(images=0, graphics=0, text=0)
            for replacement in replacements:
                span = replacement['span']
                page.insert_text(span['origin'], replacement['new'],
                                 fontname='LabelSansV8', fontfile=str(sans),
                                 fontsize=span['size'], color=rgb(span['color']))
                operations.append({'old': replacement['old'], 'new': replacement['new']})

        elif filename == 'figS06_composition_paths.pdf':
            # Three short lines keep the term within the existing shaded HEC8
            # column. Only the old bottom label is changed; the route is intact.
            rect = fitz.Rect(232, 220, 275, 249)
            rectangles.append(list(rect))
            page.add_redact_annot(rect, fill=False)
            page.apply_redactions(images=0, graphics=0, text=0)
            font = fitz.Font(fontfile=str(sans))
            for label, baseline in [('Mo–V–W', 228.5), ('base', 237.0), ('composition', 245.5)]:
                size = 7.5
                x = 253.53 - font.text_length(label, fontsize=size) / 2
                page.insert_text((x, baseline), label, fontname='LabelSansV8',
                                 fontfile=str(sans), fontsize=size, color=rgb(5264730))
            operations.append({'old': 'Mo–V–W\nbackbone', 'new': 'Mo–V–W\nbase\ncomposition'})

        else:
            # This source PDF has a raster composite. The rectangle contains
            # only the vertical axis title and no plot marks or tick labels.
            rect = fitz.Rect(372, 84, 391.5, 213)
            rectangles.append(list(rect))
            page.add_redact_annot(rect, fill=(1, 1, 1))
            # Preserve all overlay text: a neighbouring tick label's bounding
            # box touches the rectangle although its painted glyphs do not.
            page.apply_redactions(images=2, graphics=0, text=1)
            label = 'Excluded sample'
            size = 15.0
            font = fitz.Font(fontfile=str(serif))
            baseline = 149.5 + font.text_length(label, fontsize=size) / 2
            page.insert_text((387.0, baseline), label, fontname='LabelSerifV8',
                             fontfile=str(serif), fontsize=size, rotate=90, color=(0, 0, 0))
            operations.append({'old': 'Excluded Specimen', 'new': label})

        document.subset_fonts()
        document.save(target, garbage=4, deflate=True)
        result = fitz.open(target)
        assert result.metadata == metadata_before, (filename, 'metadata changed')
        assert result.embfile_names() == attachment_names_before, (filename, 'attachments changed')

        scale = 3
        before = render_array(original[0], scale)
        after = render_array(result[0], scale)
        assert before.shape == after.shape, filename
        changed = np.any(before != after, axis=2)
        allowed = np.zeros(changed.shape, dtype=bool)
        for x0, y0, x1, y1 in rectangles:
            # Two-pixel padding covers antialiasing at the declared rectangle.
            left = max(0, math.floor(x0 * scale) - 2)
            top = max(0, math.floor(y0 * scale) - 2)
            right = min(changed.shape[1], math.ceil(x1 * scale) + 2)
            bottom = min(changed.shape[0], math.ceil(y1 * scale) + 2)
            allowed[top:bottom, left:right] = True
        outside = int(np.count_nonzero(changed & ~allowed))
        assert outside == 0, (filename, 'pixels changed outside labels', outside)
        result[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(previews / (target.stem + '.png'))
        records.append({
            'relative_path': 'figures/' + filename,
            'source_sha256': sha256(source),
            'output_sha256': sha256(target),
            'operations': operations,
            'label_rectangles_points': rectangles,
            'render_comparison_scale': scale,
            'changed_pixels': int(np.count_nonzero(changed)),
            'changed_pixels_outside_label_rectangles': outside,
            'metadata_preserved': True,
            'embedded_attachments_preserved': True,
        })
        print(filename, 'changed label pixels:', records[-1]['changed_pixels'], 'outside:', outside)

    (args.output / 'figure_label_manifest_v8.json').write_text(json.dumps({
        'scope': 'Terminology-only labels; scientific data and images unchanged.',
        'files': records,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()

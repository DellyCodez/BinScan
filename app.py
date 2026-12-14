from pathlib import Path
from html import escape
import json
import os

import gradio as gr
import numpy as np
from PIL import Image, ImageOps


BIN_GUIDANCE = {
    'Compost': 'Organic waste may belong in the compost bin. Check which food scraps and other organic materials your local program accepts.',
    'Recycling': 'Check that the item is accepted by your local recycling program and is empty and clean when required.',
    'Trash': 'This item may belong in regular trash. Check whether it needs special disposal before throwing it away.'
}


def load_binscan(model_dir):
    import tensorflow as tf

    model_dir = Path(model_dir)
    info = json.loads((model_dir / 'model_info.json').read_text())
    model = tf.keras.models.load_model(model_dir / 'binscan_model.keras', compile=False)
    if info['class_names'] != ['Compost', 'Recycling', 'Trash']:
        raise ValueError('Unexpected class labels in model_info.json.')
    if info['image_size'] != [224, 224] or info['normalization'] != 'divide_by_255':
        raise ValueError('Unexpected image preprocessing in model_info.json.')
    if model.input_shape[1:] != (224, 224, 3) or model.output_shape[-1] != 3:
        raise ValueError('The saved model does not match the BinScan image classifier.')
    return model, info


def classify_waste(image, model, info):
    if image is None:
        return None, 'Upload or take a photo before scanning.'

    image = ImageOps.exif_transpose(image).convert('RGB')
    image = image.resize(tuple(info['image_size']), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    scores = model.predict(pixels[None, ...], verbose=0)[0]
    if len(scores) != 3 or not np.all(np.isfinite(scores)) or not np.isclose(np.sum(scores), 1.0, atol=1e-4):
        raise ValueError('Invalid classification scores.')

    labels = info['class_names']
    index = int(np.argmax(scores))
    label = labels[index]
    confidence = float(scores[index])
    probabilities = {name: float(score) for name, score in zip(labels, scores)}

    if confidence < 0.60:
        result = f'### Suggested bin: {label}\n**Model confidence: {confidence:.1%}**\n\nThe model is unsure. Check the item and local disposal guidelines.'
    else:
        result = f'### Suggested bin: {label}\n**Model confidence: {confidence:.1%}**\n\n{BIN_GUIDANCE[label]}'
    return probabilities, result


# ---------------------------------------------------------------------------
# Interface design
# Everything below only changes how results are displayed. The probabilities
# shown in the app always come from classify_waste, which runs the saved model.
# Bin colors are illustrative and do not represent any city's official colors.
# ---------------------------------------------------------------------------

LOW_CONFIDENCE = 0.60
CLASS_ORDER = ['Compost', 'Recycling', 'Trash']

BIN_STYLE = {
    # main color, light tint, dark shade
    'Compost': ('#2d6a3e', '#e3eedf', '#1d4529'),
    'Recycling': ('#1d5fa0', '#e2ecf7', '#143f6b'),
    'Trash': ('#3a3f42', '#e8e9e8', '#212527'),
}

# Short, practical steps shown with each result.
DISPOSAL_TIPS = {
    'Compost': [
        'Remove stickers, twist ties and any plastic packaging.',
        'Food scraps, coffee grounds and yard trimmings are commonly accepted.',
        'Check whether your program takes food-soiled paper or compostable plastics.',
    ],
    'Recycling': [
        'Empty the item and give it a quick rinse if it held food or drink.',
        'Flatten cardboard and keep paper dry.',
        'Plastic bags and film usually go to a store drop-off, not the bin.',
    ],
    'Trash': [
        'Check that no part of the item can be separated and recycled.',
        'Batteries, electronics, paint and chemicals need a special drop-off.',
        'Bag loose or messy items before putting them in the bin.',
    ],
}

# Content for the sorting guide below the scanner.
WASTE_GUIDE = {
    'Compost': {
        'summary': 'Food and other organic material that breaks down naturally.',
        'accepted': ['Fruit and vegetable scraps', 'Coffee grounds and paper filters', 'Yard trimmings and leaves',
                     'Food-soiled paper, if your program allows it'],
        'avoid': ['Plastic bags and wrappers', 'Produce stickers', 'Pet waste'],
    },
    'Recycling': {
        'summary': 'Clean packaging made of paper, metal, glass or rigid plastic.',
        'accepted': ['Plastic bottles, jugs and tubs', 'Aluminum and steel cans', 'Glass bottles and jars',
                     'Flattened cardboard and clean paper'],
        'avoid': ['Plastic bags and film', 'Greasy or food-soiled paper', 'Batteries and electronics'],
    },
    'Trash': {
        'summary': 'Items that cannot be composted or recycled in your area.',
        'accepted': ['Chip bags and snack wrappers', 'Foam cups and containers in many areas',
                     'Broken ceramics and dishware', 'Used tissues and napkins'],
        'avoid': ['Batteries and light bulbs', 'Paint, oil and chemicals', 'Needles and sharps'],
    },
}


# Small line icons drawn on a 24 x 24 grid.
ICONS = {
    'Compost': '<path d="M6 18.5C5 11 9.5 6 19 5.5c.4 9.5-4.6 14-12.2 13"/><path d="M6 18.5l7.5-7.5"/>',
    'Recycling': '<path d="M19.2 9.5A7.5 7.5 0 0 0 6.1 7.6"/><path d="M5.6 3.8v4.1h4.1"/>'
                 '<path d="M4.8 14.5a7.5 7.5 0 0 0 13.1 1.9"/><path d="M18.4 20.2v-4.1h-4.1"/>',
    'Trash': '<path d="M7.5 10.5c-1.6 2.8-2.2 5.6-1.5 8.5h12c.7-2.9.1-5.7-1.5-8.5z"/><path d="M9 10.5l3-4 3 4"/><path d="M10.5 6.5h3"/>',
}


def bin_svg(label, size=96, inverse=False):
    """Draw a wheelie bin. inverse=True draws a light bin for colored backgrounds."""
    main, light, dark = BIN_STYLE[label]
    if inverse:
        body, lid, emblem, mark, wheel = '#ffffff', light, main, '#ffffff', dark
    else:
        body, lid, emblem, mark, wheel = main, dark, '#ffffff', main, '#1f2a24'
    height = round(size * 1.15)
    return f'''<svg class="bs-bin" width="{size}" height="{height}" viewBox="0 0 80 92" aria-hidden="true">
      <rect x="30" y="4" width="20" height="7" rx="2.5" fill="{lid}"/>
      <rect x="6" y="10" width="68" height="11" rx="3" fill="{lid}"/>
      <path d="M11 21h58l-5.2 57.5a4 4 0 0 1-4 3.5H20.2a4 4 0 0 1-4-3.5z" fill="{body}"/>
      <path d="M11 21h58l-.8 7H11.8z" fill="#000" opacity=".1"/>
      <circle cx="40" cy="50" r="14" fill="{emblem}"/>
      <g transform="translate(29.2 39.2) scale(.9)" fill="none" stroke="{mark}" stroke-width="2.2"
         stroke-linecap="round" stroke-linejoin="round">{ICONS[label]}</g>
      <circle cx="22" cy="83" r="6" fill="{wheel}"/><circle cx="58" cy="83" r="6" fill="{wheel}"/>
      <circle cx="22" cy="83" r="2" fill="{body}"/><circle cx="58" cy="83" r="2" fill="{body}"/>
    </svg>'''


LOGO = '''<svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">
  <rect width="36" height="36" rx="9" fill="#1b4332"/>
  <g fill="none" stroke="#c6e86b" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M8 12.5V8h4.5M23.5 8H28v4.5M28 23.5V28h-4.5M12.5 28H8v-4.5"/></g>
  <rect x="12.2" y="12" width="11.6" height="2.8" rx="1.1" fill="#ffffff"/>
  <path d="M13.4 15.8h9.2l-.9 7.6a1 1 0 0 1-1 .9h-5.4a1 1 0 0 1-1-.9z" fill="#ffffff"/>
</svg>'''


def model_label(info):
    name = info.get('model', 'Saved model')
    if name == 'MobileNetV2' and info.get('mobilenet_version'):
        name += ' (' + str(info['mobilenet_version']) + ')'
    return escape(name)


def header_html(info):
    return f'''<header class="bs-top">
  <div class="bs-brand">{LOGO}<span class="bs-word">Bin<b>Scan</b></span></div>
  <div class="bs-status" title="Model loaded from model_info.json"><span class="bs-live"></span>{model_label(info)}</div>
</header>
<div class="bs-intro">
  <h1>Which bin does it go in?</h1>
  <p>Photograph one item on its own. BinScan suggests <span class="c-compost">Compost</span>,
  <span class="c-recycling">Recycling</span> or <span class="c-trash">Trash</span> and shows how confident the model is.</p>
</div>'''


CAPTURE_HEAD = '''<div class="bs-panel-head"><h2>Your item</h2>
<p>Upload a photo or use the camera icon below the frame.</p></div>'''

CAPTURE_TIPS = '''<ul class="bs-tips" aria-label="Photo tips">
<li><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2"/></svg>Good lighting</li>
<li><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"/><rect x="9" y="9" width="6" height="6" rx="1"/></svg>One item, centered</li>
<li><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M4 15l4-4 5 5 3-3 4 4"/></svg>Plain background</li>
</ul>'''


EMPTY_RESULT = '<section class="bs-state bs-empty"><div class="bs-empty-bins">' + ''.join(
    f'<figure>{bin_svg(label, 58)}<figcaption>{label}</figcaption></figure>' for label in CLASS_ORDER
) + '''</div><h2>Your result will appear here</h2>
<p>Add a photo of a single item, then select <b>Analyze item</b>. You will see the suggested bin,
the model confidence and the score for each class.</p></section>'''

LOADING_RESULT = '''<section class="bs-state bs-loading" role="status" aria-live="polite">
<div class="bs-skel-verdict"><div><span class="bs-skel w40"></span><span class="bs-skel w70 tall"></span>
<span class="bs-skel w50"></span></div><span class="bs-skel bin"></span></div>
<p class="bs-loading-text"><span class="bs-spinner" aria-hidden="true"></span>Analyzing your photo</p>
<span class="bs-skel w100"></span><span class="bs-skel w100"></span><span class="bs-skel w100"></span>
</section>'''


def notice_html(kind, title, message):
    icons = {
        'missing': '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M12 9v6M9 12h6"/>',
        'error': '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.01"/>',
    }
    return f'''<section class="bs-state bs-notice bs-notice-{kind}" role="alert">
<span class="bs-notice-icon"><svg viewBox="0 0 24 24" aria-hidden="true">{icons[kind]}</svg></span>
<h2>{escape(title)}</h2><p>{escape(message)}</p></section>'''


def render_result(probabilities, message):
    if probabilities is None:
        if not message:
            return EMPTY_RESULT
        return notice_html('missing', 'Add a photo first', message)

    ranked = sorted(CLASS_ORDER, key=lambda name: probabilities[name], reverse=True)
    label, runner_up = ranked[0], ranked[1]
    confidence = probabilities[label]
    is_low = confidence < LOW_CONFIDENCE

    rows = ''
    for name in CLASS_ORDER:
        score = probabilities[name]
        main = BIN_STYLE[name][0]
        top = ' is-top' if name == label else ''
        rows += f'''<div class="bs-row{top}"><span class="bs-row-name"><i style="background:{main}"></i>{name}</span>
<span class="bs-track" aria-hidden="true"><span class="bs-fill" style="width:{score * 100:.2f}%;background:{main}"></span>
<span class="bs-mark"></span></span><span class="bs-row-val">{score:.1%}</span></div>'''

    warning = ''
    if is_low:
        warning = f'''<div class="bs-warning" role="note"><svg viewBox="0 0 24 24" aria-hidden="true">
<path d="M12 4 2.8 19.5h18.4z"/><path d="M12 10v4.5M12 17v.01"/></svg><p><b>Low confidence.</b>
{confidence:.1%} is below the {LOW_CONFIDENCE:.0%} threshold. The next most likely bin is
{runner_up} ({probabilities[runner_up]:.1%}), so check the item and your local rules before sorting.</p></div>'''

    tips = ''.join(f'<li>{escape(tip)}</li>' for tip in DISPOSAL_TIPS[label])
    verdict_label = 'Best guess' if is_low else 'Put it in'
    return f'''<section class="bs-result bs-{label.lower()}{' is-low' if is_low else ''}" aria-live="polite">
<div class="bs-verdict"><div class="bs-verdict-text"><p class="bs-verdict-label">{verdict_label}</p>
<h2>{label}</h2><p class="bs-conf"><b>{confidence:.1%}</b> model confidence</p></div>
{bin_svg(label, 104, inverse=True)}</div>
{warning}
<div class="bs-result-body">
<div class="bs-block"><h3>Score for each class</h3>{rows}
<p class="bs-caption"><span class="bs-mark-key"></span>{LOW_CONFIDENCE:.0%} confidence threshold</p></div>
<div class="bs-block"><h3>Before you toss it</h3><ul class="bs-steps">{tips}</ul>
<p class="bs-caption">{escape(BIN_GUIDANCE[label])}</p></div>
</div></section>'''


def guide_html(info):
    columns = ''
    for label in CLASS_ORDER:
        entry = WASTE_GUIDE[label]
        accepted = ''.join(f'<li>{escape(item)}</li>' for item in entry['accepted'])
        avoid = ''.join(f'<li>{escape(item)}</li>' for item in entry['avoid'])
        columns += f'''<article class="bs-guide-col bs-{label.lower()}">
<div class="bs-guide-title">{bin_svg(label, 44)}<div><h3>{label}</h3><p>{entry['summary']}</p></div></div>
<h4>Usually accepted</h4><ul class="yes">{accepted}</ul>
<h4>Keep out</h4><ul class="no">{avoid}</ul></article>'''
    return f'''<section class="bs-guide" id="waste-guide">
<div class="bs-guide-head"><h2>Sorting guide</h2>
<p>General guidance only. Accepted items vary by city and campus, so check your local program when unsure.</p></div>
<div class="bs-guide-cols">{columns}</div>
<div class="bs-special"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4 2.8 19.5h18.4z"/><path d="M12 10v4.5M12 17v.01"/></svg>
<p><b>Special waste does not belong in any of these bins.</b> Batteries, electronics, light bulbs, paint,
chemicals and sharps need a household hazardous waste or retail drop-off.</p></div></section>
<footer class="bs-footer"><div class="bs-brand small">{LOGO}<span class="bs-word">Bin<b>Scan</b></span></div>
<p>CS 450 &middot; San Diego State University &middot; Model: {model_label(info)}</p>
<p>Suggestions come from an image classifier. Model confidence is not a guarantee of correctness.</p></footer>'''


# Theme values replace Gradio's defaults. The dark values match the light ones
# so the app keeps the same look when the browser prefers dark mode.
def _light_only(**values):
    import inspect
    available = inspect.signature(gr.themes.Base.set).parameters
    settings = {}
    for name, value in values.items():
        settings[name] = value
        if name + '_dark' in available:
            settings[name + '_dark'] = value
    return settings


APP_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.green,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont('Instrument Sans', weights=(400, 500, 600, 700)),
          'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
).set(**_light_only(
    body_background_fill='#f5f6f1',
    body_text_color='#14271d',
    body_text_color_subdued='#4f5f54',
    background_fill_primary='#ffffff',
    background_fill_secondary='#f5f6f1',
    block_background_fill='#ffffff',
    block_border_color='#dde2d8',
    border_color_primary='#dde2d8',
    input_background_fill='#ffffff',
    color_accent='#1b4332',
    color_accent_soft='#e3eedf',
    button_primary_background_fill='#1b4332',
    button_primary_background_fill_hover='#245a43',
    button_primary_text_color='#ffffff',
    button_secondary_background_fill='#ffffff',
    button_secondary_background_fill_hover='#eef1ea',
    button_secondary_text_color='#14271d',
))


APP_CSS = r'''
:root { color-scheme: light; }
.gradio-container {
  --bs-bg: #f5f6f1; --bs-surface: #ffffff; --bs-subtle: #eef1ea; --bs-line: #dde2d8;
  --bs-ink: #14271d; --bs-ink-2: #3c4c41; --bs-ink-3: #56665b; --bs-brand: #1b4332;
  --bs-compost: #2d6a3e; --bs-recycling: #1d5fa0; --bs-trash: #3a3f42;
  --bs-ease: cubic-bezier(.22, 1, .36, 1);
  box-sizing: border-box !important; max-width: 1240px !important; margin: 0 auto !important; padding: 0 !important;
  background: var(--bs-bg) !important; color: var(--bs-ink);
}
/* Gradio adds its own page padding; a fluid gutter replaces it on every screen size. */
.gradio-container > .main { padding: 0 clamp(14px, 4vw, 32px) 32px !important; }
body, gradio-app { background: #f5f6f1 !important; }
.gradio-container h1, .gradio-container h2, .gradio-container h3 { text-wrap: balance; }
.gradio-container footer:not(.bs-footer) { display: none !important; }

/* Header */
.bs-top { display: flex; align-items: center; justify-content: space-between; gap: 16px;
  padding: 18px 0; border-bottom: 1px solid var(--bs-line); }
.bs-brand { display: flex; align-items: center; gap: 10px; }
.bs-word { font-size: 21px; font-weight: 600; letter-spacing: -0.02em; color: var(--bs-ink); }
.bs-word b { font-weight: 600; color: var(--bs-compost); }
.bs-status { display: inline-flex; white-space: nowrap; align-items: center; gap: 8px; padding: 6px 12px; border: 1px solid var(--bs-line);
  border-radius: 999px; background: var(--bs-surface); font-size: 13px; font-weight: 500; color: var(--bs-ink-2); }
.bs-live { width: 7px; height: 7px; border-radius: 50%; background: #3f9b53; box-shadow: 0 0 0 3px #3f9b5326; }
.bs-intro { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 420px); align-items: end; gap: 32px; padding: 28px 0 22px; }
.bs-intro h1 { margin: 0 !important; font-size: 40px !important; line-height: 1.08 !important; font-weight: 600 !important;
  letter-spacing: -0.03em !important; color: var(--bs-ink) !important; }
.bs-intro p { margin: 0 !important; font-size: 15px !important; line-height: 1.55 !important; color: var(--bs-ink-2) !important; }
.c-compost { color: var(--bs-compost); font-weight: 600; }
.c-recycling { color: var(--bs-recycling); font-weight: 600; }
.c-trash { color: var(--bs-trash); font-weight: 600; }

/* Workspace */
#bs-workspace { gap: 20px !important; align-items: stretch !important; }
#bs-workspace > .column { min-width: 0 !important; }
.bs-capture { background: var(--bs-surface) !important; border: 1px solid var(--bs-line) !important;
  border-radius: 14px !important; padding: 20px !important; gap: 14px !important; }
.bs-capture .block, .bs-result-col .block { border: none !important; box-shadow: none !important;
  background: transparent !important; padding: 0 !important; }
.bs-capture .html-container, .bs-result-col .html-container, .bs-shell .html-container { padding: 0 !important; }
.bs-panel-head h2 { margin: 0 0 2px !important; font-size: 18px !important; font-weight: 600 !important;
  letter-spacing: -0.01em !important; color: var(--bs-ink) !important; }
.bs-panel-head p { margin: 0 !important; font-size: 13.5px !important; color: var(--bs-ink-3) !important; }

.bs-capture .block.bs-photo { border: 1.5px dashed #b9c6b4 !important; border-radius: 10px !important; overflow: hidden !important;
  background: #f8faf6 !important; transition: border-color .2s var(--bs-ease), background-color .2s var(--bs-ease); }
.bs-capture .block.bs-photo:hover { border-color: var(--bs-compost) !important; background: #f3f7f0 !important; }
.bs-photo img { object-fit: contain !important; }
.bs-photo .upload-container, .bs-photo .image-frame { background: transparent !important; }
.bs-photo button { color: var(--bs-ink-2) !important; }
.bs-photo .source-selection { border-top: 1px solid var(--bs-line) !important; background: #ffffff !important; }
.bs-photo .wrap { color: var(--bs-ink-2) !important; font-size: 14px !important; }
.bs-photo label[data-testid="block-label"] { display: none !important; }

.bs-actions { gap: 10px !important; flex-wrap: nowrap !important; }
.bs-actions > *, .bs-actions button { min-width: 0 !important; }
.bs-actions button { min-height: 48px !important; border-radius: 10px !important; font-size: 15px !important;
  font-weight: 600 !important; transition: background-color .18s var(--bs-ease), transform .12s var(--bs-ease); }
.bs-actions button:active { transform: scale(.98); }
.bs-actions button:focus-visible { outline: 3px solid #8fbf7a !important; outline-offset: 2px !important; }
.bs-actions .bs-primary { background: var(--bs-brand) !important; color: #fff !important; border: 1px solid var(--bs-brand) !important; }
.bs-actions .bs-primary:hover { background: #245a43 !important; }
.bs-actions .bs-primary:disabled { opacity: .55 !important; cursor: progress !important; }
.bs-actions .bs-secondary { background: #fff !important; color: var(--bs-ink) !important; border: 1px solid #cfd7cb !important; }
.bs-actions .bs-secondary:hover { background: var(--bs-subtle) !important; }

.bs-tips { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 0 !important; padding: 0 !important; list-style: none; }
.bs-tips li { display: flex; align-items: center; gap: 6px; margin: 0 !important; font-size: 13px; color: var(--bs-ink-3); }
.bs-tips svg { width: 16px; height: 16px; fill: none; stroke: var(--bs-compost); stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round; }

/* Result panel states */
.bs-result-col { min-width: 0 !important; }
.bs-state, .bs-result { height: 100%; min-height: 540px; box-sizing: border-box; border-radius: 14px;
  border: 1px solid var(--bs-line); background: var(--bs-surface); }
.bs-empty { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 40px 32px; }
.bs-empty-bins { display: flex; gap: 22px; margin-bottom: 26px; }
.bs-empty-bins figure { margin: 0; display: flex; flex-direction: column; align-items: center; gap: 8px; }
.bs-empty-bins figcaption { font-size: 12.5px; font-weight: 600; color: var(--bs-ink-2); }
.bs-empty h2, .bs-notice h2 { margin: 0 0 8px !important; font-size: 21px !important; font-weight: 600 !important;
  letter-spacing: -0.015em !important; color: var(--bs-ink) !important; }
.bs-empty p, .bs-notice p { margin: 0 !important; max-width: 380px; font-size: 14.5px !important; line-height: 1.55 !important;
  color: var(--bs-ink-2) !important; }

.bs-notice { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 40px 32px; }
.bs-notice-icon { width: 56px; height: 56px; border-radius: 14px; display: grid; place-items: center; margin-bottom: 18px; background: var(--bs-subtle); }
.bs-notice-icon svg { width: 28px; height: 28px; fill: none; stroke: var(--bs-ink-2); stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.bs-notice-error { background: #fdf5f4; border-color: #efcdc9; }
.bs-notice-error .bs-notice-icon { background: #f9e1de; }
.bs-notice-error .bs-notice-icon svg { stroke: #9b2c22; }
.bs-notice-error h2 { color: #7f241c !important; }

.bs-loading { padding: 22px; display: flex; flex-direction: column; gap: 12px; }
.bs-skel-verdict { display: flex; justify-content: space-between; align-items: center; gap: 16px; padding: 22px;
  border-radius: 10px; background: var(--bs-subtle); }
.bs-skel-verdict > div { flex: 1; display: flex; flex-direction: column; gap: 10px; }
.bs-skel { display: block; height: 14px; border-radius: 6px;
  background: linear-gradient(90deg, #e6eae2 0%, #f3f5f0 50%, #e6eae2 100%); background-size: 200% 100%;
  animation: bs-shimmer 1.3s linear infinite; }
.bs-skel.tall { height: 36px; } .bs-skel.bin { width: 86px; height: 98px; border-radius: 10px; }
.bs-skel.w40 { width: 40%; } .bs-skel.w50 { width: 50%; } .bs-skel.w70 { width: 70%; } .bs-skel.w100 { width: 100%; height: 22px; }
.bs-loading-text { display: flex; align-items: center; gap: 10px; margin: 8px 0 4px !important; font-size: 14px !important;
  font-weight: 600; color: var(--bs-ink-2) !important; }
.bs-spinner { width: 16px; height: 16px; border-radius: 50%; border: 2px solid #cfd7cb; border-top-color: var(--bs-brand);
  animation: bs-spin .8s linear infinite; }
@keyframes bs-shimmer { to { background-position: -200% 0; } }
@keyframes bs-spin { to { transform: rotate(360deg); } }

.bs-result { overflow: hidden; display: flex; flex-direction: column; animation: bs-rise .32s var(--bs-ease); }
.bs-verdict { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 24px 26px;
  background: var(--bin); color: #fff; }
.bs-compost { --bin: #2d6a3e; } .bs-recycling { --bin: #1d5fa0; } .bs-trash { --bin: #3a3f42; }
.bs-verdict-label { margin: 0 !important; font-size: 14px !important; font-weight: 500; color: #ffffffd9 !important; }
.bs-verdict h2 { margin: 2px 0 6px !important; font-size: 46px !important; line-height: 1.05 !important; font-weight: 700 !important;
  letter-spacing: -0.03em !important; color: #fff !important; }
.bs-conf { margin: 0 !important; font-size: 14px !important; color: #ffffffd9 !important; }
.bs-conf b { font-size: 22px; font-weight: 600; color: #fff; font-variant-numeric: tabular-nums; margin-right: 4px; }
.bs-verdict .bs-bin { flex-shrink: 0; filter: drop-shadow(0 8px 10px rgba(0, 0, 0, .18)); }

.bs-warning { display: flex; gap: 10px; align-items: flex-start; margin: 16px 22px 0; padding: 12px 14px; border-radius: 10px;
  background: #fff4db; border: 1px solid #ecd08e; }
.bs-warning svg { width: 20px; height: 20px; flex-shrink: 0; margin-top: 1px; fill: none; stroke: #8a5a00; stroke-width: 2;
  stroke-linejoin: round; stroke-linecap: round; }
.bs-warning p { margin: 0 !important; font-size: 13.5px !important; line-height: 1.5 !important; color: #5f3f00 !important; }

.bs-result-body { padding: 6px 22px 20px; display: flex; flex-direction: column; }
.bs-block { padding: 16px 0; }
.bs-block + .bs-block { border-top: 1px solid var(--bs-line); }
.bs-block h3 { margin: 0 0 12px !important; font-size: 14px !important; font-weight: 600 !important; color: var(--bs-ink) !important; }
.bs-row { display: grid; grid-template-columns: 104px minmax(0, 1fr) 58px; align-items: center; gap: 12px; padding: 5px 0;
  font-size: 14px; color: var(--bs-ink-2); }
.bs-row.is-top { color: var(--bs-ink); font-weight: 600; }
.bs-row-name { display: flex; align-items: center; gap: 8px; }
.bs-row-name i { width: 9px; height: 9px; border-radius: 3px; }
.bs-track { position: relative; height: 8px; border-radius: 99px; background: #e9ece6; }
.bs-fill { position: absolute; inset: 0 auto 0 0; border-radius: 99px; transform-origin: left;
  animation: bs-grow .6s var(--bs-ease); }
.bs-row:not(.is-top) .bs-fill { opacity: .55; }
.bs-mark, .bs-mark-key { position: absolute; left: 60%; top: -4px; bottom: -4px; width: 2px; border-radius: 1px; background: #14271d; opacity: .45; }
.bs-row-val { text-align: right; font-variant-numeric: tabular-nums; }
.bs-caption { display: flex; align-items: center; gap: 8px; margin: 10px 0 0 !important; font-size: 12.5px !important;
  line-height: 1.5 !important; color: var(--bs-ink-3) !important; }
.bs-mark-key { position: static; display: inline-block; width: 2px; height: 14px; }
.bs-steps { margin: 0 !important; padding: 0 !important; list-style: none; counter-reset: step; display: grid; gap: 8px; }
.bs-steps li { position: relative; margin: 0 !important; padding-left: 30px; font-size: 14px; line-height: 1.5; color: var(--bs-ink-2); counter-increment: step; }
.bs-steps li::before { content: counter(step); position: absolute; left: 0; top: 0; width: 20px; height: 20px; border-radius: 6px;
  display: grid; place-items: center; font-size: 11.5px; font-weight: 700; color: var(--bin); background: color-mix(in srgb, var(--bin) 12%, white); }
@keyframes bs-grow { from { transform: scaleX(0); } }
@keyframes bs-rise { from { opacity: 0; transform: translateY(6px); } }

/* Guide */
.bs-guide { padding: 44px 0 8px; }
.bs-guide-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; margin-bottom: 16px; }
.bs-guide-head h2 { margin: 0 !important; font-size: 26px !important; font-weight: 600 !important; letter-spacing: -0.02em !important; color: var(--bs-ink) !important; }
.bs-guide-head p { margin: 0 !important; max-width: 460px; font-size: 14px !important; line-height: 1.5 !important; color: var(--bs-ink-3) !important; }
.bs-guide-cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); background: var(--bs-surface);
  border: 1px solid var(--bs-line); border-radius: 14px; }
.bs-guide-col { padding: 22px 24px 20px; }
.bs-guide-col + .bs-guide-col { border-left: 1px solid var(--bs-line); }
.bs-guide-title { display: flex; gap: 14px; align-items: center; margin-bottom: 14px; }
.bs-guide-title .bs-bin { flex-shrink: 0; }
.bs-guide-title h3 { margin: 0 0 3px !important; font-size: 18px !important; font-weight: 600 !important; color: var(--bin) !important; }
.bs-guide-title p { margin: 0 !important; font-size: 13px !important; line-height: 1.45 !important; color: var(--bs-ink-3) !important; }
.bs-guide-col h4 { margin: 14px 0 6px !important; font-size: 12.5px !important; font-weight: 600 !important; color: var(--bs-ink) !important; }
.bs-guide-col ul { margin: 0 !important; padding: 0 !important; list-style: none; display: grid; gap: 5px; }
.bs-guide-col li { position: relative; margin: 0 !important; padding-left: 20px; font-size: 13.5px; line-height: 1.45; color: var(--bs-ink-2); }
.bs-guide-col ul.yes li::before { content: ''; position: absolute; left: 2px; top: 5px; width: 8px; height: 4px;
  border-left: 2px solid var(--bin); border-bottom: 2px solid var(--bin); transform: rotate(-45deg); }
.bs-guide-col ul.no li::before, .bs-guide-col ul.no li::after { content: ''; position: absolute; left: 2px; top: 9px; width: 10px; height: 2px;
  background: #a2463a; transform: rotate(45deg); }
.bs-guide-col ul.no li::after { transform: rotate(-45deg); }
.bs-special { display: flex; gap: 12px; align-items: flex-start; margin-top: 14px; padding: 14px 16px; border-radius: 12px;
  background: var(--bs-subtle); }
.bs-special svg { width: 20px; height: 20px; flex-shrink: 0; margin-top: 1px; fill: none; stroke: #8a5a00; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.bs-special p { margin: 0 !important; font-size: 13.5px !important; line-height: 1.5 !important; color: var(--bs-ink-2) !important; }
.bs-special b { color: var(--bs-ink); }

.bs-footer { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 24px; margin-top: 36px;
  padding-top: 18px; border-top: 1px solid var(--bs-line); }
.bs-footer .bs-brand.small svg { width: 26px; height: 26px; }
.bs-footer .bs-word { font-size: 17px; }
.bs-footer p { margin: 0 !important; font-size: 12.5px !important; color: var(--bs-ink-3) !important; }

/* Tablet and phone */
@media (max-width: 900px) {
  .bs-intro { grid-template-columns: 1fr; gap: 8px; padding: 20px 0 16px; }
  .bs-intro h1 { font-size: 30px !important; }
  #bs-workspace { flex-direction: column !important; }
  .bs-state, .bs-result { min-height: 0; }
  .bs-empty, .bs-notice { padding: 28px 20px; }
  .bs-guide-cols { grid-template-columns: 1fr; }
  .bs-guide-col + .bs-guide-col { border-left: none; border-top: 1px solid var(--bs-line); }
  .bs-guide-head { display: block; } .bs-guide-head p { margin-top: 6px !important; }
}
@media (max-width: 480px) {
  .bs-status { font-size: 12px; padding: 5px 10px; }
  .bs-word { font-size: 19px; }
  .bs-intro h1 { font-size: 28px !important; }
  .bs-capture { padding: 14px !important; }
  .bs-verdict { padding: 18px; }
  .bs-verdict h2 { font-size: 36px !important; }
  .bs-verdict .bs-bin { width: 76px; height: 88px; }
  .bs-result-body { padding: 4px 16px 16px; }
  .bs-warning { margin: 14px 16px 0; }
  .bs-row { grid-template-columns: 92px minmax(0, 1fr) 52px; gap: 10px; }
  .bs-empty-bins { gap: 14px; }
  .bs-empty-bins .bs-bin { width: 46px; height: 53px; }
}
@media (prefers-reduced-motion: reduce) {
  .bs-result, .bs-fill, .bs-skel, .bs-spinner { animation: none !important; }
  .bs-photo, .bs-actions button { transition: none !important; }
}
'''

# Scroll to the result on narrow screens, where it sits below the photo.
SCROLL_TO_RESULT = '''() => {
  if (window.innerWidth < 900) {
    const el = document.getElementById('bs-result');
    if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});
  }
}'''


def build_app(model, info):
    def start_scan():
        # Show the loading state right away and prevent double clicks.
        return LOADING_RESULT, gr.Button(interactive=False)

    def scan(image):
        try:
            probabilities, message = classify_waste(image, model, info)
            html = render_result(probabilities, message)
        except (ValueError, OSError):
            html = notice_html('error', 'We could not read that photo',
                               'The image could not be processed. Try another photo in JPG or PNG format.')
        except Exception as error:
            print('BinScan error:', repr(error))
            html = notice_html('error', 'Something went wrong',
                               'The model could not analyze this photo. Try again or use a different image.')
        return html, gr.Button(interactive=True)

    with gr.Blocks(title='BinScan', analytics_enabled=False) as demo:
        gr.HTML(header_html(info), elem_classes=['bs-shell'])
        with gr.Row(elem_id='bs-workspace', equal_height=True):
            with gr.Column(scale=11, min_width=320, elem_classes=['bs-capture']):
                gr.HTML(CAPTURE_HEAD)
                photo = gr.Image(label='Photo of a waste item', show_label=False, sources=['upload', 'webcam'],
                                 type='pil', image_mode='RGB', height=380, elem_classes=['bs-photo'])
                with gr.Row(elem_classes=['bs-actions']):
                    scan_button = gr.Button('Analyze item', variant='primary', elem_classes=['bs-primary'], scale=3)
                    clear_button = gr.Button('Clear', variant='secondary', elem_classes=['bs-secondary'], scale=1)
                gr.HTML(CAPTURE_TIPS)
            with gr.Column(scale=10, min_width=320, elem_classes=['bs-result-col']):
                result = gr.HTML(EMPTY_RESULT, elem_id='bs-result')
        gr.HTML(guide_html(info), elem_classes=['bs-shell'])

        scan_button.click(start_scan, inputs=None, outputs=[result, scan_button], queue=False) \
            .then(scan, inputs=photo, outputs=[result, scan_button], show_progress='hidden') \
            .then(None, js=SCROLL_TO_RESULT)
        photo.change(lambda: EMPTY_RESULT, inputs=None, outputs=result, queue=False)
        clear_button.click(lambda: (None, EMPTY_RESULT, gr.Button(interactive=True)), inputs=None,
                           outputs=[photo, result, scan_button], queue=False)
    return demo


def launch_binscan(model_dir, share=False, inline=False):
    model, info = load_binscan(model_dir)
    demo = build_app(model, info)
    demo.launch(share=share, inline=inline, theme=APP_THEME, css=APP_CSS, max_file_size='10mb', show_error=True)
    return demo

if __name__ == '__main__':
    model_dir = Path(__file__).resolve().parent / 'models'
    app_model, app_info = load_binscan(model_dir)
    app = build_app(app_model, app_info)
    app.launch(share=False, theme=APP_THEME, css=APP_CSS, max_file_size='10mb', show_error=True)

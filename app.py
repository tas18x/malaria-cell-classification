"""Malaria cell classifier - Streamlit web app.   Run:  streamlit run app.py"""
import io
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.inference import ModelPredictor, MODEL_FILES

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiments'
SAMPLES = ROOT / 'samples'
MAX_MB = 10
NAMES = {'proposed': 'MSD-CBAM-Net (ours)', 'resnet50': 'ResNet50', 'mobilenetv2': 'MobileNetV2',
         'densenet121': 'DenseNet121', 'efficientnetb0': 'EfficientNetB0'}
RED, GREEN, ACCENT = '#dc2626', '#16a34a', '#4f46e5'

st.set_page_config(page_title='Malaria Cell Classifier', page_icon='🔬', layout='wide')

# ---------------- Styling ----------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'Inter', sans-serif; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.6rem; max-width: 1250px; }}
[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stToolbar"] {{ display: none; }}
.hero {{ background: linear-gradient(120deg, #1e1b4b 0%, #4338ca 55%, #7c3aed 100%);
        border-radius: 18px; padding: 26px 30px; color: white; margin-bottom: 18px; }}
.hero h1 {{ color: white; font-size: 2.0rem; font-weight: 800; margin: 0; padding: 0; }}
.hero p {{ color: #e0e7ff; margin: 6px 0 14px 0; font-size: 1rem; }}
.chip {{ display: inline-block; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.28);
        border-radius: 999px; padding: 4px 12px; margin: 0 6px 6px 0; font-size: 0.82rem; font-weight: 500; }}
.card {{ background: white; border: 1px solid #e5e7eb; border-radius: 16px; padding: 20px 22px;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06); }}
.result {{ border-left: 7px solid var(--c); }}
.result .label {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: .08em; color: #64748b; font-weight: 600; }}
.result .verdict {{ font-size: 2.0rem; font-weight: 800; color: var(--c); margin: 2px 0 12px 0; }}
.bar {{ background: #f1f5f9; border-radius: 999px; height: 12px; overflow: hidden; margin: 6px 0 4px 0; }}
.bar > div {{ height: 100%; border-radius: 999px; background: var(--c); }}
.stats {{ display: flex; gap: 12px; margin-top: 14px; }}
.stat {{ flex: 1; background: #f8fafc; border-radius: 12px; padding: 10px 12px; }}
.stat b {{ display: block; font-size: 1.15rem; color: #0f172a; }}
.stat span {{ font-size: 0.75rem; color: #64748b; }}
.warn {{ background: #fffbeb; border: 1px solid #fcd34d; color: #92400e; border-radius: 12px;
        padding: 10px 14px; margin-top: 14px; font-size: 0.9rem; }}
.kpi {{ background: white; border: 1px solid #e5e7eb; border-radius: 14px; padding: 14px 16px; }}
.kpi span {{ color: #64748b; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }}
.kpi b {{ display: block; font-size: 1.6rem; color: #1e1b4b; margin-top: 2px; }}
.kpi small {{ color: #64748b; }}
.empty {{ text-align: center; color: #64748b; padding: 50px 10px; border: 2px dashed #e2e8f0; border-radius: 16px; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; font-size: 1rem; }}
[data-testid="stSidebar"] {{ background: #f8fafc; }}
</style>
""", unsafe_allow_html=True)


# ---------------- Helpers ----------------
@st.cache_resource(show_spinner='Loading model (only the first time)...')
def get_predictor(name):
    return ModelPredictor(ROOT, MODEL_FILES[name])          # loaded once, then reused


def read_image(data):
    """Return (PIL image, None) or (None, error message). Never crashes on bad files."""
    if len(data) > MAX_MB * 1024 * 1024:
        return None, f'File is larger than {MAX_MB} MB.'
    try:
        Image.open(io.BytesIO(data)).verify()                  # detects broken or fake image files
        image = Image.open(io.BytesIO(data)).convert('RGB')
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None, 'This file is not a valid image. Please upload a PNG or JPG cell image.'
    if min(image.size) < 32:
        return None, 'The image is too small (minimum 32 × 32 pixels).'
    return image, None


def load_csv(name, **kw):
    path = EXP / name
    return pd.read_csv(path, **kw) if path.exists() else None


def result_card(r):
    parasite = r['prediction'] == 'Parasitized'
    color = RED if parasite else GREEN
    icon = '🦠' if parasite else '✅'
    score = r['parasitized_score'] * 100
    warn = ('<div class="warn">⚠️ <b>Low confidence.</b> The model is unsure about this cell. '
            'A trained microscopist should check it.</div>') if r['low_confidence'] else ''
    return f"""
<div class="card result" style="--c:{color}">
  <div class="label">Prediction</div>
  <div class="verdict">{icon} {r['prediction']}</div>
  <div class="label">Parasitized score</div>
  <div class="bar"><div style="width:{score:.1f}%"></div></div>
  <div style="font-size:.8rem;color:#64748b">{score:.1f}% (decision threshold 50%)</div>
  <div class="stats">
    <div class="stat"><b>{r['confidence'] * 100:.1f}%</b><span>Confidence</span></div>
    <div class="stat"><b>{r['latency_ms']:.0f} ms</b><span>Inference time</span></div>
    <div class="stat"><b>Grad-CAM</b><span>Explanation</span></div>
  </div>
  {warn}
</div>"""


def kpi(label, value, note=''):
    return f'<div class="kpi"><span>{label}</span><b>{value}</b><small>{note}</small></div>'


# ---------------- Data for the page ----------------
available = [m for m in MODEL_FILES if (ROOT / MODEL_FILES[m]).exists()]
manifest_path = ROOT / 'saved_models/weights_manifest.json'
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
full = load_csv('lab4_master_full.csv', index_col='model')

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown('### 🔬 Settings')
    if not available:
        st.error('No saved models found. Put the trained `saved_models/` folder next to app.py.')
        st.stop()
    choice = st.selectbox('Model', available, format_func=lambda m: NAMES[m])
    info = manifest.get(choice, {})
    if info:
        st.caption(f"{info.get('parameters', 0) / 1e6:.2f} M parameters · {info.get('size_mb', '?')} MB file")
    if full is not None and choice in full.index:
        row = full.loc[choice]
        st.caption(f"Test macro-F1 {row.f1_macro:.4f} · sensitivity {row.sensitivity:.4f}")
    compare_all = st.toggle('Compare all models on the image', value=False)
    show_heatmap = st.toggle('Show raw heatmap too', value=False)
    st.divider()
    st.caption('AIC380 · Artificial Neural Networks & Deep Learning\n\nCOMSATS University Islamabad, Attock Campus')
    st.caption('⚕️ Educational project only, not a medical diagnosis tool.')

# ---------------- Header ----------------
chips = [f'Model: {NAMES[choice]}', 'Dataset: NIH, 27,558 cells', 'Explainability: Grad-CAM']
if full is not None and 'proposed' in full.index:
    chips.insert(1, f"Proposed macro-F1: {full.loc['proposed'].f1_macro * 100:.2f}%")
st.markdown(f"""
<div class="hero">
  <h1>🔬 Malaria Cell Classifier</h1>
  <p>Upload a thin-smear blood cell image. The model predicts <b>Parasitized</b> or <b>Uninfected</b>
  and shows where it looked.</p>
  {''.join(f'<span class="chip">{c}</span>' for c in chips)}
</div>""", unsafe_allow_html=True)

tab_predict, tab_results, tab_about = st.tabs(['🧪  Predict', '📊  Results dashboard', 'ℹ️  About the model'])

# ---------------- Tab 1: Predict ----------------
with tab_predict:
    left, right = st.columns([1, 1.15], gap='large')
    with left:
        st.markdown('#### 1. Choose an image')
        uploaded = st.file_uploader('Upload a cell image', type=['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'],
                                    label_visibility='collapsed')
        samples = sorted(SAMPLES.glob('*.png')) if SAMPLES.exists() else []
        if samples:
            st.caption('…or try a sample from the held-out test set:')
            cols = st.columns(len(samples))
            for col, path in zip(cols, samples):
                col.image(Image.open(path).convert('RGB').resize((96, 96)), width='stretch')
                if col.button('Use', key=path.name, width='stretch', help=path.stem.replace('_', ' ').title()):
                    st.session_state['sample'] = str(path)
        if uploaded is not None:
            st.session_state.pop('sample', None)
            data, source = uploaded.getvalue(), uploaded.name
        elif 'sample' in st.session_state:
            data, source = Path(st.session_state['sample']).read_bytes(), Path(st.session_state['sample']).name
        else:
            data, source = None, None

    with right:
        st.markdown('#### 2. Result')
        if data is None:
            st.markdown('<div class="empty">🩸<br><br>Upload an image or pick a sample to see the prediction.</div>',
                        unsafe_allow_html=True)
        else:
            image, error = read_image(data)
            if error:
                st.error(error)
            else:
                with st.spinner('Analysing the cell...'):
                    result = get_predictor(choice).predict(image)
                st.markdown(result_card(result), unsafe_allow_html=True)

    if data is not None and not error:
        st.markdown('#### 3. Where did the model look?')
        views = [(image.resize((224, 224)), f'Input: {source}'),
                 (result['explanation']['overlay'], 'Grad-CAM overlay (red = most important)')]
        if show_heatmap:
            heat = (np.stack([result['explanation']['heatmap']] * 3, -1) * 255).astype(np.uint8)
            views.append((heat, 'Raw heatmap'))
        for col, (img, cap) in zip(st.columns(4), views):
            col.image(img, caption=cap, width='stretch')

        if compare_all:
            st.markdown('#### 4. All models on this image')
            rows = []
            with st.spinner('Running every model...'):
                for name in available:
                    r = get_predictor(name).predict(image, explain=False)
                    rows.append({'Model': NAMES[name], 'Prediction': r['prediction'],
                                 'Parasitized score': r['parasitized_score'],
                                 'Confidence': r['confidence'], 'Latency (ms)': r['latency_ms']})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', column_config={
                'Parasitized score': st.column_config.ProgressColumn(format='%.3f', min_value=0, max_value=1),
                'Confidence': st.column_config.NumberColumn(format='percent'),
                'Latency (ms)': st.column_config.NumberColumn(format='%.1f')})

# ---------------- Tab 2: Results dashboard ----------------
with tab_results:
    if full is None:
        st.markdown('<div class="empty">📊<br><br>Copy the <code>experiments/</code> folder from the training run '
                    'next to <code>app.py</code> to see the results.</div>', unsafe_allow_html=True)
    else:
        st.markdown('#### Proposed model on the locked test set')
        p = full.loc['proposed'] if 'proposed' in full.index else full.iloc[0]
        base = full.drop(index='proposed', errors='ignore')
        best = base.f1_macro.idxmax() if len(base) else None
        def diff(col, pct=True):
            if best is None:
                return ''
            d = (p[col] - base.loc[best, col]) * (100 if pct else 1)
            return f'{d:+.2f}{" pts" if pct else " ms"} vs {NAMES.get(best, best)}'
        k = st.columns(4)
        k[0].markdown(kpi('Accuracy', f'{p.accuracy * 100:.2f}%', diff('accuracy')), unsafe_allow_html=True)
        k[1].markdown(kpi('Macro-F1', f'{p.f1_macro * 100:.2f}%', diff('f1_macro')), unsafe_allow_html=True)
        k[2].markdown(kpi('Sensitivity', f'{p.sensitivity * 100:.2f}%', diff('sensitivity')), unsafe_allow_html=True)
        k[3].markdown(kpi('Latency', f'{p.latency_ms:.0f} ms', diff('latency_ms', pct=False)), unsafe_allow_html=True)
        verdict = EXP / 'lab4_verdict.txt'
        if verdict.exists():
            with st.expander('Honest verdict (generated from the numbers)'):
                st.text(verdict.read_text())

        st.markdown('#### Metric comparison')
        long = (full[['accuracy', 'f1_macro', 'sensitivity', 'specificity', 'roc_auc']]
                .rename(columns={'accuracy': 'Accuracy', 'f1_macro': 'Macro-F1', 'sensitivity': 'Sensitivity',
                                 'specificity': 'Specificity', 'roc_auc': 'ROC-AUC'})
                .rename(index=NAMES).reset_index(names='Model').melt('Model', var_name='Metric', value_name='Score'))
        lo = max(0.0, float(long.Score.min()) - 0.01)
        colors = alt.Scale(domain=list(NAMES.values()), range=[ACCENT, '#94a3b8', '#cbd5e1', '#64748b', '#a5b4fc'])
        bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X('Model:N', title=None, sort=list(NAMES.values()), axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y('Score:Q', scale=alt.Scale(domain=[lo, 1.0], clamp=True), title=None), y2=alt.datum(lo),
            color=alt.Color('Model:N', scale=colors, legend=alt.Legend(orient='bottom', title=None)),
            column=alt.Column('Metric:N', title=None, header=alt.Header(labelFontWeight='bold')),
            tooltip=['Model', 'Metric', alt.Tooltip('Score:Q', format='.4f')]).properties(width=120, height=260)
        st.altair_chart(bars)
        st.caption(f'Y-axis starts at {lo:.2f} so small differences are visible.')

        c1, c2 = st.columns(2, gap='large')
        with c1:
            st.markdown('#### Accuracy vs speed')
            sc = full.rename(index=NAMES).reset_index(names='Model')
            pts = alt.Chart(sc).mark_circle(size=220, opacity=0.9).encode(
                x=alt.X('latency_ms:Q', title='Latency (ms / image)'),
                y=alt.Y('f1_macro:Q', title='Macro-F1', scale=alt.Scale(zero=False)),
                color=alt.Color('Model:N', scale=colors, legend=None),
                tooltip=['Model', alt.Tooltip('f1_macro:Q', format='.4f'), alt.Tooltip('latency_ms:Q', format='.1f'),
                         alt.Tooltip('parameters_m:Q', title='Params (M)', format='.2f')])
            text = pts.mark_text(dy=-14, fontSize=11).encode(text='Model:N', color=alt.value('#334155'))
            st.altair_chart((pts + text).properties(height=300), width='stretch')
        with c2:
            st.markdown('#### Mistakes on the test set')
            err = full[['fn', 'fp']].rename(index=NAMES).reset_index(names='Model').melt(
                'Model', var_name='Type', value_name='Count')
            err['Type'] = err.Type.map({'fn': 'Missed parasites (FN)', 'fp': 'False alarms (FP)'})
            st.altair_chart(alt.Chart(err).mark_bar().encode(
                y=alt.Y('Model:N', title=None, axis=alt.Axis(labelLimit=200)), x=alt.X('Count:Q', title='Number of cells'),
                color=alt.Color('Type:N', scale=alt.Scale(domain=['Missed parasites (FN)', 'False alarms (FP)'], range=[RED, '#f59e0b']),
                                legend=alt.Legend(orient='bottom', title=None)),
                yOffset='Type:N', tooltip=['Model', 'Type', 'Count']).properties(height=300), width='stretch')

        master = load_csv('lab4_master_comparison.csv')
        if master is not None:
            st.markdown('#### Master comparison table')
            styled = master.style.apply(lambda r: ['background-color:#eef2ff;font-weight:600'
                                                   if str(r['Category']).startswith('Proposed') else '' for _ in r],
                                        axis=1).format(precision=4)
            st.dataframe(styled, hide_index=True, width='stretch')

        ablation = load_csv('lab4_ablation_table.csv')
        if ablation is not None:
            st.markdown('#### Ablation study')
            st.caption('Delta = full model − variant, in percentage points. Positive = the removed part was helping.')
            d = ablation[ablation.model != 'A_full'][['description', 'delta_f1_macro', 'delta_sensitivity',
                                                      'delta_roc_auc']].copy()
            d = d.rename(columns={'delta_f1_macro': 'Macro-F1', 'delta_sensitivity': 'Sensitivity',
                                  'delta_roc_auc': 'ROC-AUC'}).melt('description', var_name='Metric', value_name='Delta')
            d['Delta'] *= 100
            st.altair_chart(alt.Chart(d).mark_bar().encode(
                x=alt.X('Delta:Q', title='Δ (percentage points)'), y=alt.Y('description:N', title=None, axis=alt.Axis(labelLimit=320)),
                yOffset='Metric:N', color=alt.Color('Metric:N', legend=alt.Legend(orient='bottom', title=None),
                                                    scale=alt.Scale(range=[ACCENT, RED, '#0ea5e9'])),
                tooltip=['description', 'Metric', alt.Tooltip('Delta:Q', format='+.2f')]).properties(height=260),
                width='stretch')
            with st.expander('Full ablation table'):
                st.dataframe(ablation.round(4), hide_index=True, width='stretch')

        for title, file, name in [('Statistical test (paired bootstrap, 95% CI)', 'lab4_significance.csv', None),
                                  ('Failure audit: 5 most confident mistakes', 'lab4_failure_audit.csv',
                                   'lab4_failure_cases.png'),
                                  ('ROC / PR curves (from the notebook)', None, 'lab4_comparison.png')]:
            if (file and (EXP / file).exists()) or (name and (EXP / name).exists()):
                with st.expander(title):
                    if file and (EXP / file).exists():
                        st.dataframe(pd.read_csv(EXP / file), hide_index=True, width='stretch')
                    if name and (EXP / name).exists():
                        st.image(str(EXP / name))

# ---------------- Tab 3: About ----------------
with tab_about:
    a, b = st.columns([1.2, 1], gap='large')
    with a:
        st.markdown("""
#### MSD-CBAM-Net, our proposed model
- **Backbone:** EfficientNetB0 pretrained on ImageNet; last 30 layers fine-tuned.
- **① Multi-scale dilated residual block:** three parallel convolutions (dilation 1, 2, 3) see parasites of
  different sizes; a skip connection keeps the pretrained features.
- **② CBAM attention:** channel attention decides *which* features matter, spatial attention decides *where*
  to look (the stained parasite).
- **③ Focal loss:** training focuses on hard cells and weights infected cells more (γ = 2, α = 0.6).
- **Head:** global average + max pooling → Dense(64) → Dropout(0.4) → sigmoid.
- **Explainability:** Grad-CAM on the final 7 × 7 feature map.

#### How to read the result
- **Parasitized score** is the model's probability of infection. Above 50% means *Parasitized*.
- **Confidence** below 70% shows a warning: a person should check the cell.
- **Grad-CAM** shows red where the evidence for the decision came from. A good model looks at the
  stained spot, not at the background.
""")
    with b:
        if (EXP / 'lab4_architecture.png').exists():
            st.image(str(EXP / 'lab4_architecture.png'), caption='Layer-by-layer tensor shapes', width='stretch')
    st.caption('Dataset: NIH Malaria cell images (27,558 thin-smear cells). Educational use only.')

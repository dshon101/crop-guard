/* ================================================================
   CropGuard AI — Application Logic
   Agricultural Crop Disease Detection · Zambia
   Eden University — Neural Networks Assignment (Earlleny Zvigumi)

   AI Analysis Pipeline mirrors the CNN design from the assignment:
     Input (128×128×3 RGB)
     → Conv Layer 1 (32 filters, 3×3, ReLU)  — low-level features
     → Conv Layer 2 (64 filters, 3×3, ReLU)  — mid-level shapes
     → MaxPooling (2×2)                       — dimensionality reduction
     → Fully Connected (128 neurons, ReLU)    — classification decision
     → Output / Softmax (5 classes)           — probability distribution
   ================================================================ */

'use strict';

// ── STATE ─────────────────────────────────────────────────────
var currentFile = null;
var currentB64  = null;
var currentMime = null;
var history_    = JSON.parse(localStorage.getItem('cropguard_history') || '[]');

// ── DISEASE KNOWLEDGE BASE ─────────────────────────────────────
// Maps each of the 5 output classes from the assignment to
// practical treatment and prevention knowledge.
var DISEASES = {
  'Healthy': {
    latin:    'No pathogen detected',
    desc:     'The leaf appears to be in good health with no visible signs of disease, pest damage, or nutrient deficiency. The plant is growing normally.',
    treatment:   ['No immediate action required.', 'Continue regular crop monitoring every 7–10 days.', 'Maintain current fertilisation and irrigation schedule.'],
    prevention:  ['Rotate crops each season to break disease cycles.', 'Use certified, disease-resistant seed varieties.', 'Keep field edges clear of weeds.'],
    field:    'Continue monitoring. Healthy plants can still become infected if conditions change — watch for early spotting or discolouration.',
    severity: 'none'
  },
  'Armyworm Damage': {
    latin:    'Spodoptera frugiperda (Fall Armyworm)',
    desc:     'Fall armyworm larvae feed on leaves and the whorl, leaving characteristic "window-pane" feeding damage, ragged leaf edges, and frass (sawdust-like droppings) inside the whorl.',
    treatment:   ['Apply recommended insecticide (e.g. Emamectin benzoate, Chlorpyrifos) in the early morning or evening.', 'Target spraying into the whorl where larvae shelter during the day.', 'For small farms, manually remove larvae and destroy them.', 'Consult your nearest ZARI or Ministry of Agriculture office for subsidised inputs.'],
    prevention:  ['Plant early to avoid peak moth flight periods.', 'Intercrop with legumes to disrupt pest habitat.', 'Use pheromone traps to monitor adult moth populations.', 'Encourage natural predators by reducing unnecessary insecticide use.'],
    field:    'Fall armyworm can destroy a field in days when populations are high. Act immediately — larval control is most effective in the 1st and 2nd instar stage before larvae burrow deep into the whorl.',
    severity: 'high'
  },
  'Grey Leaf Spot': {
    latin:    'Cercospora zeae-maydis',
    desc:     'Grey Leaf Spot is a fungal disease that causes rectangular, greyish lesions running parallel to leaf veins. In humid conditions it can cause severe leaf blight and significant yield loss.',
    treatment:   ['Apply a triazole or strobilurin fungicide if disease covers >5% of leaf area.', 'Remove and destroy heavily infected plant debris.', 'Improve air circulation by reducing plant density where possible.'],
    prevention:  ['Use grey leaf spot resistant hybrid varieties.', 'Avoid overhead irrigation — use drip or furrow irrigation.', 'Rotate maize with non-host crops (e.g. soybean, groundnut) for at least one season.', 'Plough crop residue deep after harvest to reduce spore load.'],
    field:    'Grey leaf spot thrives in warm, humid, and foggy conditions. Fields with poor air circulation and excessive dew are most at risk. Monitor lower canopy leaves first.',
    severity: 'medium'
  },
  'Northern Corn Leaf Blight': {
    latin:    'Exserohilum turcicum',
    desc:     'NCLB causes large, elongated (10–15 cm), cigar-shaped tan lesions on leaves. Under severe conditions entire leaves die off, reducing photosynthesis significantly and impacting grain fill.',
    treatment:   ['Apply foliar fungicide (mancozeb, propiconazole) at first sign of infection.', 'Prioritise treatment if infection occurs before or at tasseling — this is the most critical growth stage.', 'Remove severely infected leaves to reduce further sporulation.'],
    prevention:  ['Plant NCLB-resistant varieties — check with your seed supplier.', 'Avoid excessive nitrogen fertilisation which promotes dense canopy and humidity.', 'Rotate with non-grass crops for at least one season.'],
    field:    'NCLB is most damaging when infection occurs at or before tasseling. If infection starts in the lower canopy after grain fill, economic losses may be limited.',
    severity: 'high'
  },
  'Unknown / Unclear': {
    latin:    'Insufficient image data for confident classification',
    desc:     'The model could not make a high-confidence classification from this image. This may be due to image quality, unusual lighting, a disease or condition not in the training set, or a non-leaf subject.',
    treatment:   ['Take a new photo in good natural light, close to the leaf (30–40 cm distance).', 'Ensure the leaf fills most of the frame.', 'Try multiple leaves showing the same symptoms.', 'Consult a local agricultural extension officer with physical samples.'],
    prevention:  ['For best results: photograph leaves against a plain background in shade.', 'Capture both sides of the leaf if symptoms appear on the underside.'],
    field:    'If your crop is showing concerning symptoms and the app cannot identify them, please contact your nearest Ministry of Agriculture office or ZARI (Zambia Agriculture Research Institute) for in-person diagnosis.',
    severity: 'unknown'
  }
};

// ── FILE HANDLING ──────────────────────────────────────────────
function handleFile(input) {
  var file = input.files[0];
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    alert('Please select an image file.');
    return;
  }
  currentFile = file;
  currentMime = file.type;

  var reader = new FileReader();
  reader.onload = function(e) {
    var dataUrl = e.target.result;
    currentB64  = dataUrl.split(',')[1];

    document.getElementById('preview-img').src         = dataUrl;
    document.getElementById('file-name').textContent   = file.name.length > 30 ? file.name.substring(0, 30) + '…' : file.name;
    document.getElementById('file-size').textContent   = formatBytes(file.size);
    document.getElementById('file-type').textContent   = file.type;
    document.getElementById('preview-section').style.display = 'block';
    document.getElementById('analyse-btn').style.display    = 'flex';
    document.getElementById('result-card').style.display    = 'none';
    document.getElementById('warning-banner').style.display = 'none';
    input.value = '';
  };
  reader.readAsDataURL(file);
}

function clearImage() {
  currentFile = null;
  currentB64  = null;
  currentMime = null;
  document.getElementById('preview-section').style.display = 'none';
  document.getElementById('analyse-btn').style.display     = 'none';
  document.getElementById('result-card').style.display     = 'none';
  document.getElementById('loading-card').style.display    = 'none';
  document.getElementById('warning-banner').style.display  = 'none';
  document.getElementById('file-input').value = '';
}

function formatBytes(b) {
  if (b < 1024)    return b + ' B';
  if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
  return (b / 1048576).toFixed(1) + ' MB';
}

// ── DRAG AND DROP ──────────────────────────────────────────────
function initDragDrop() {
  var dz = document.getElementById('drop-zone');
  dz.addEventListener('dragover', function(e) {
    e.preventDefault();
    dz.classList.add('drag-over');
  });
  dz.addEventListener('dragleave', function() {
    dz.classList.remove('drag-over');
  });
  dz.addEventListener('drop', function(e) {
    e.preventDefault();
    dz.classList.remove('drag-over');
    var file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      handleFile({ files: [file] });
    }
  });
}

// ── LOADING ANIMATION ──────────────────────────────────────────
// Steps mirror the feedforward pass described in the assignment:
//   1. Preprocessing (resize to 128×128)
//   2. Conv Layer 1 — 32 filters, low-level feature detection
//   3. Conv Layer 2 — 64 filters, mid-level shape detection
//   4. MaxPool → FC (128 neurons) decision making
//   5. Softmax output — final probabilities
function showLoading() {
  document.getElementById('loading-card').style.display = 'block';
  document.getElementById('analyse-btn').disabled = true;

  var steps  = document.querySelectorAll('.loading-step');
  var delays = [0, 600, 1200, 1900, 2600];

  steps.forEach(function(s) {
    s.style.opacity = '0';
    s.classList.remove('active');
  });

  steps.forEach(function(s, i) {
    setTimeout(function() {
      s.classList.add('active');
    }, delays[i]);
  });
}

function hideLoading() {
  document.getElementById('loading-card').style.display = 'none';
  document.getElementById('analyse-btn').disabled = false;
}

// ── ANALYSE IMAGE ─────────────────────────────────────────────
// The AI prompt is designed to simulate the CNN pipeline from the
// assignment. It asks the model to reason as if it were each layer
// and return layer-by-layer feature observations in addition to the
// final Softmax probability distribution.
function analyseImage() {
  if (!currentB64) return;
  showLoading();
  document.getElementById('result-card').style.display    = 'none';
  document.getElementById('warning-banner').style.display = 'none';

  // This prompt mirrors the CNN architecture from the assignment:
  //   - Part 1 of the prompt describes the input preprocessing
  //   - Part 2 asks what Conv L1 (32 filters) detects (edges, colours)
  //   - Part 3 asks what Conv L2 (64 filters) detects (shapes, textures)
  //   - Part 4 simulates MaxPooling summary
  //   - Part 5 simulates the FC 128-neuron decision layer
  //   - Part 6 produces the Softmax output (5 class probabilities)
  //   - Part 7 computes a cross-entropy loss estimate (as described in Part 3 of the assignment)
  var prompt = [
    'You are simulating the inference pass of a Convolutional Neural Network (CNN) designed to detect crop diseases for Zambian smallholder farmers.',
    '',
    'The CNN architecture is:',
    '  Input: 128×128×3 RGB image (pixel values preprocessed and normalised)',
    '  Conv Layer 1: 32 filters, 3×3 kernel, ReLU activation — detects low-level features (edges, colour gradients, simple textures)',
    '  Conv Layer 2: 64 filters, 3×3 kernel, ReLU activation — detects mid-level patterns (spot shapes, lesion boundaries, vein patterns)',
    '  MaxPooling: 2×2 window — reduces spatial dimensions by 75%, retaining strongest activations',
    '  Fully Connected: 128 neurons, ReLU — combines all detected features into a classification decision',
    '  Output: Softmax over 5 classes — produces probability distribution',
    '',
    'The 5 output classes are:',
    '  1. Healthy',
    '  2. Armyworm Damage',
    '  3. Grey Leaf Spot',
    '  4. Northern Corn Leaf Blight',
    '  5. Unknown / Unclear',
    '',
    'Analyse the uploaded leaf image as this CNN would. For each layer, describe what features it detected.',
    'Then output the final Softmax probabilities and cross-entropy loss.',
    '',
    'Respond ONLY with valid JSON — no extra text, no markdown fences. Use this exact structure:',
    '{',
    '  "disease": "<one of the 5 class names exactly as listed>",',
    '  "confidence": <integer 0–100, the top class probability>,',
    '  "probabilities": {',
    '    "Healthy": <integer 0–100>,',
    '    "Armyworm Damage": <integer 0–100>,',
    '    "Grey Leaf Spot": <integer 0–100>,',
    '    "Northern Corn Leaf Blight": <integer 0–100>,',
    '    "Unknown / Unclear": <integer 0–100>',
    '  },',
    '  "cross_entropy_loss": <float — estimated categorical cross-entropy loss, e.g. 0.18 for high confidence, 1.6 for low confidence>,',
    '  "layer_insights": {',
    '    "input": "<1 sentence: describe the raw image — colour, condition, what crop if identifiable>",',
    '    "conv1": "<1 sentence: low-level features detected by the 32 filters — edges, colour gradients, spot boundaries, leaf texture>",',
    '    "conv2": "<1 sentence: mid-level patterns detected by the 64 filters — lesion shapes, vein patterns, damage geometry, spot distribution>",',
    '    "maxpool": "<1 sentence: strongest spatial signals retained after 2×2 pooling — what dominant feature region dominated>",',
    '    "fc": "<1 sentence: how the 128-neuron FC layer weighted the detected features to reach the classification decision>",',
    '    "output": "<1 sentence: explain the Softmax result — why the top class received its probability, what made other classes less likely>"',
    '  },',
    '  "is_leaf": <true or false>,',
    '  "warning": "<empty string if no issues, or a short message if image quality is poor, not a leaf, or confidence is very low>"',
    '}',
    '',
    'IMPORTANT:',
    '- The 5 probability values must sum to exactly 100.',
    '- If the image is not a leaf or is too unclear, set disease to "Unknown / Unclear" and confidence below 40.',
    '- Cross-entropy loss = -log(top_class_probability / 100). Calculate this properly.',
    '- layer_insights must reflect what this CNN architecture would actually detect at each stage for THIS image.'
  ].join('\n');

  fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'claude-sonnet-4-20250514',
      max_tokens: 900,
      messages: [{
        role: 'user',
        content: [
          {
            type: 'image',
            source: { type: 'base64', media_type: currentMime, data: currentB64 }
          },
          { type: 'text', text: prompt }
        ]
      }]
    })
  })
  .then(function(r) { return r.json(); })
  .then(function(data) {
    hideLoading();
    var raw = (data.content && data.content[0] && data.content[0].text)
      ? data.content[0].text.trim()
      : '';
    // Strip markdown code fences if model wraps in them
    raw = raw.replace(/^```json\s*/i, '').replace(/^```\s*/i, '').replace(/\s*```$/, '').trim();
    try {
      var result = JSON.parse(raw);
      showResult(result);
    } catch (e) {
      showError('Could not parse the AI response. Please try again. (Parse error: ' + e.message + ')');
    }
  })
  .catch(function(err) {
    hideLoading();
    showError('Network error: ' + err.message + '. Please check your internet connection.');
  });
}

// ── SHOW RESULT ────────────────────────────────────────────────
function showResult(r) {
  var disease = r.disease || 'Unknown / Unclear';
  var conf    = Math.round(r.confidence || 0);
  var probs   = r.probabilities || {};
  var layers  = r.layer_insights || {};
  var info    = DISEASES[disease] || DISEASES['Unknown / Unclear'];

  // Warning banner
  if (r.warning && r.warning.length > 2) {
    document.getElementById('warning-text').textContent    = r.warning;
    document.getElementById('warning-banner').style.display = 'flex';
  }

  // ── Header ────────────────────────────────────────────────
  document.getElementById('result-disease').textContent = disease;
  document.getElementById('result-latin').textContent   = info.latin;

  var badge = document.getElementById('conf-badge');
  badge.textContent = conf + '% confidence';
  badge.className   = 'result-confidence-badge ' +
    (conf >= 75 ? 'conf-high' : conf >= 50 ? 'conf-med' : 'conf-low');

  // ── Softmax probability bars ───────────────────────────────
  var sorted  = Object.keys(probs).sort(function(a, b) { return probs[b] - probs[a]; });
  var barsHtml = '';
  sorted.forEach(function(cls, idx) {
    var pct   = Math.round(probs[cls] || 0);
    var isTop = idx === 0;
    barsHtml +=
      '<div class="prob-item">' +
        '<div class="prob-row">' +
          '<span class="prob-name">' + cls + '</span>' +
          '<span class="prob-pct">' + pct + '%</span>' +
        '</div>' +
        '<div class="prob-bar-track">' +
          '<div class="prob-bar-fill ' + (isTop ? 'bar-top' : 'bar-other') +
          '" style="width:0%" data-w="' + pct + '%"></div>' +
        '</div>' +
      '</div>';
  });
  document.getElementById('prob-bars').innerHTML = barsHtml;
  setTimeout(function() {
    document.querySelectorAll('.prob-bar-fill').forEach(function(b) {
      b.style.width = b.getAttribute('data-w');
    });
  }, 80);

  // ── Cross-entropy loss display ─────────────────────────────
  // As described in Part 3 of the assignment: measures how wrong
  // the prediction was. Close to 0 = confident and correct.
  var lossVal = r.cross_entropy_loss != null
    ? parseFloat(r.cross_entropy_loss).toFixed(4)
    : (-Math.log(conf / 100)).toFixed(4);
  document.getElementById('loss-value').textContent = lossVal;
  document.getElementById('loss-interp').textContent =
    conf >= 85 ? 'Low loss — high confidence prediction' :
    conf >= 60 ? 'Moderate loss — reasonable confidence' :
                 'High loss — uncertain prediction';

  // ── CNN layer-by-layer insights ────────────────────────────
  // Renders what each layer of the CNN "detected" in this image,
  // directly mirroring the architecture described in Part 2 of the assignment.
  var layerDefs = [
    { key: 'input',   cls: 'l-input',  label: 'INPUT  128×128×3',       icon: '🖼️' },
    { key: 'conv1',   cls: 'l-conv1',  label: 'CONV L1  32 filters ReLU', icon: '🔍' },
    { key: 'conv2',   cls: 'l-conv2',  label: 'CONV L2  64 filters ReLU', icon: '🔬' },
    { key: 'maxpool', cls: 'l-pool',   label: 'MAX POOL  2×2',            icon: '📉' },
    { key: 'fc',      cls: 'l-fc',     label: 'FC LAYER  128 neurons',    icon: '🧠' },
    { key: 'output',  cls: 'l-output', label: 'SOFTMAX OUTPUT',           icon: '📊' },
  ];
  var insightHtml = '';
  layerDefs.forEach(function(lyr) {
    var text = layers[lyr.key] || '—';
    insightHtml +=
      '<div class="cnn-insight-card">' +
        '<div class="cnn-insight-layer ' + lyr.cls + '">' + lyr.icon + ' ' + lyr.label + '</div>' +
        '<div class="cnn-insight-text">' + escapeHtml(text) + '</div>' +
      '</div>';
  });
  document.getElementById('cnn-insight-rows').innerHTML = insightHtml;

  // ── Disease info panels ────────────────────────────────────
  document.getElementById('result-desc').textContent = info.desc;

  var tHtml = '';
  info.treatment.forEach(function(t) { tHtml += '<li>' + escapeHtml(t) + '</li>'; });
  document.getElementById('result-treatment').innerHTML = tHtml;

  var pHtml = '';
  info.prevention.forEach(function(p) { pHtml += '<li>' + escapeHtml(p) + '</li>'; });
  document.getElementById('result-prevention').innerHTML = pHtml;

  document.getElementById('result-field').textContent = info.field;

  document.getElementById('result-card').style.display = 'block';
  document.getElementById('result-card').scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  saveHistory(disease, conf, layers.input || '');
}

// ── HELPERS ────────────────────────────────────────────────────
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function showError(msg) {
  document.getElementById('warning-text').textContent    = msg;
  document.getElementById('warning-banner').style.display = 'flex';
}

// ── HISTORY ────────────────────────────────────────────────────
function saveHistory(disease, conf, observation) {
  var imgSrc = document.getElementById('preview-img').src;
  var entry  = {
    disease: disease,
    conf:    conf,
    obs:     observation,
    thumb:   imgSrc.length < 50000 ? imgSrc : '',
    time:    new Date().toLocaleString('en-ZM', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
  };
  history_.unshift(entry);
  if (history_.length > 6) history_ = history_.slice(0, 6);
  try { localStorage.setItem('cropguard_history', JSON.stringify(history_)); } catch (e) {}
  renderHistory();
}

function renderHistory() {
  if (!history_.length) return;
  var section = document.getElementById('history-section');
  var list    = document.getElementById('history-list');
  section.style.display = 'block';
  list.innerHTML = history_.map(function(h) {
    return '<div class="history-item">' +
      (h.thumb
        ? '<img class="history-thumb" src="' + h.thumb + '" alt="Leaf thumbnail">'
        : '<div class="history-thumb" style="display:flex;align-items:center;justify-content:center;font-size:20px">🍃</div>') +
      '<div class="history-info">' +
        '<div class="history-disease">' + escapeHtml(h.disease) + '</div>' +
        '<div class="history-meta">' + h.time + (h.obs ? ' · ' + escapeHtml(h.obs.substring(0, 60)) + '…' : '') + '</div>' +
      '</div>' +
      '<div class="history-badge">' + h.conf + '%</div>' +
    '</div>';
  }).join('');
}

// ── INIT ────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', function() {
  initDragDrop();
  renderHistory();
});

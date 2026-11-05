function metricNumber(raw) { return raw === null || raw === undefined ? NaN : Number(raw); }
const $ = selector => document.querySelector(selector);
const labels = {train: 'Training', val: 'Validation', validation: 'Validation', test: 'Test · metadata only', final_hidden: 'Protected test', quarantine: 'Quarantined', roman_quarantine: 'Roman quarantine', unknown: 'Unassigned'};
const kinds = {factory: 'Randomized views', triplet_csv: 'Renderer comparison', flight: 'Flight captures'};
let state, currentRun, currentFrame, imageIndex = 0, requestVersion = 0;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function format(value) {
  if (value === null || value === undefined || value === '') return 'Not recorded';
  return typeof value === 'object' ? JSON.stringify(value) : String(value);
}
async function get(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
function fail(error) { $('#issues').textContent = error.message; }
function detailList(target, fields) {
  const list = element('dl');
  for (const [name, value] of Object.entries(fields)) list.append(element('dt', name), element('dd', format(value)));
  target.replaceChildren(list);
}
function summaryStat(value, label) {
  const stat = element('div');
  stat.append(element('span', value, 'summary-number'), element('span', label, 'summary-label'));
  return stat;
}
function savePosition() {
  if (currentRun) history.replaceState(null, '', '#'+new URLSearchParams({run: currentRun.dataset.id, image: imageIndex + 1}));
}
function showRunContext() {
  const run = currentRun.dataset;
  $('#run-title').textContent = run.label;
  $('#run-kind').textContent = kinds[run.format] || 'Saved run';
  $('#run-subtitle').textContent = 'Review recorded images, data use and evaluation in one place.';
  $('#export-run').href = '/api/export?' + new URLSearchParams({dataset: run.id});
  const reportCount = currentRun.reports.length;
  $('#run-summary').replaceChildren(
    summaryStat(currentRun.total.toLocaleString(), 'Recorded images'),
    summaryStat(currentRun.visible.toLocaleString(), 'Available to review'),
    summaryStat((currentRun.total-currentRun.visible).toLocaleString(), 'Metadata only'),
    summaryStat(String(reportCount), reportCount === 1 ? 'Linked evaluation report' : 'Linked evaluation reports')
  );
  $('#split-summary').replaceChildren();
  const counts = {};
  for (const [role, count] of Object.entries(currentRun.split_counts)) {
    const label = labels[role] || role;
    counts[label] = (counts[label] || 0) + count;
  }
  for (const [label, count] of Object.entries(counts)) {
    const chip = element('div', undefined, 'split-chip');
    chip.append(element('strong', count.toLocaleString()), document.createTextNode(label));
    $('#split-summary').append(chip);
  }
  $('#usage-note').textContent = 'Previous use: ' + (run.prior_use || 'Not documented for this run.') + '. Split assignments are shown as recorded and cannot be edited here.';
  detailList($('#split-details'), {
    'Flight / run': run.flight_id,
    'Family': run.family_id,
    'Registry': run.registry,
    'Connected family record': currentRun.families.length ? currentRun.families : 'No verified G2-17 family link for this run',
    'Prior-use evidence': run.prior_use_evidence,
    'Membership source': run.split_file || (run.registry ? 'G2-17 registry' : 'No split manifest attached'),
    'Split source hash': run.split_sha256
  });
  $('#run-scope').textContent = run.scope;
  showReports();
}
function addScore(target, value, label) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return;
  const score = element('div');
  score.append(element('span', Number(value).toFixed(4), 'score-value'), element('span', label, 'score-label'));
  target.append(score);
}
function showReports() {
  const target = $('#run-reports');
  target.replaceChildren();
  if (!currentRun.reports.length) {
    target.append(element('div', 'No evaluation report is linked to this run. You can inspect the recorded images, but no model score is claimed for this dataset.', 'empty-report'));
    return;
  }
  for (const report of currentRun.reports) {
    const card = element('article', undefined, 'report-card');
    card.append(element('h4', report.label || report.id, 'report-title'));
    if (report.protected) {
      card.append(element('p', 'This report is protected. Only its existence is shown.'));
      target.append(card);
      continue;
    }
    const data = report.data;
    card.append(element('p', 'Report binding: ' + report.binding_status + ' — ' + (report.binding_notes || []).join('; ')));
    card.append(element('p', report.scope), element('p', 'These are saved aggregate results for the original evaluation subset, not a score for the image currently displayed.'));
    card.append(element('p', 'Model: ' + format(data.model) + ' · Renderer: ' + String(data.renderer || 'not recorded').toUpperCase() + (data.splits ? ' · Recorded split sizes: ' + Object.entries(data.splits).map(([role, count]) => (labels[role] || role) + ' ' + count.toLocaleString()).join(', ') : '')));
    const scores = element('div', undefined, 'score-grid');
    addScore(scores, data.mIoU_core, 'Core-class mIoU');
    addScore(scores, data.mIoU_all, 'All-class mIoU');
    card.append(scores);
    if (data.core_classes) card.append(element('p', 'Core classes: ' + data.core_classes.join(', ')));
    const table = element('table', undefined, 'metric-table');
    const head = element('tr');
    head.append(element('th', 'Component'), element('th', 'IoU'));
    const thead = element('thead'); thead.append(head); table.append(thead);
    const tbody = element('tbody');
    for (const [label, raw] of Object.entries(data.per_class_IoU || {})) {
      const row = element('tr');
      const name = element('td', label.replaceAll('_', ' '));
      const value = metricNumber(raw);
      if (Number.isFinite(value)) {
        // Use a native progress element to avoid inline styles under the content policy.
        const meter = element('progress'); meter.max = 1; meter.value = Math.max(0, Math.min(1, value));
        meter.setAttribute('aria-label', label + ' IoU'); name.append(meter);
      }
      row.append(name, element('td', Number.isFinite(value) ? value.toFixed(4) : 'Unavailable'));
      tbody.append(row);
    }
    table.append(tbody); card.append(table);
    const details = element('details', undefined, 'technical-details');
    details.append(element('summary', 'Model, scoring scope and original report'));
    const provenance = element('div');
    detailList(provenance, {'Model': data.model, 'Renderer': data.renderer, 'Scored classes': data.classes_scored, 'Split': data.split_source, 'Dataset provenance': report.dataset_provenance, 'Report hash': report.sha256, 'Source': report.source});
    details.append(provenance, element('pre', JSON.stringify(data, null, 2)));
    card.append(details); target.append(card);
  }
}
function loadImage(card, frame, slot, mask) {
  const image = element('img'); image.alt = slot.toUpperCase() + ' frame ' + frame.frame;
  image.hidden = true;
  const loading = element('div', 'Loading recorded image…', 'empty');
  card.append(loading, image);
  const url = '/api/image?' + new URLSearchParams({id: frame.id, slot, ...(mask ? {overlay: mask} : {})});
  fetch(url).then(async response => {
    if (!response.ok) { const error = await response.json(); throw new Error(error.error || 'Image unavailable'); }
    return response.blob();
  }).then(blob => {
    const objectURL = URL.createObjectURL(blob);
    image.onload = () => { URL.revokeObjectURL(objectURL); loading.remove(); image.hidden = false; };
    image.onerror = () => { URL.revokeObjectURL(objectURL); loading.textContent = 'Unable to display this image.'; image.remove(); };
    image.src = objectURL;
  }).catch(error => { loading.textContent = error.message; image.remove(); });
}
function showFrame() {
  const frame = currentFrame;
  if (!frame) return;
  $('#frame-number').value = imageIndex + 1;
  $('#frame-number').max = currentRun.total;
  $('#frame-total').textContent = 'of ' + currentRun.total.toLocaleString();
  $('#previous').disabled = imageIndex <= 0;
  $('#next').disabled = imageIndex + 1 >= currentRun.total;
  $('#frame-label').textContent = 'Frame ' + frame.frame;
  $('#frame-role').textContent = labels[frame.role] || frame.role;
  $('#frame-message').textContent = frame.protected ? 'Images withheld; membership only.' : 'Recorded view';
  const overlay = $('#overlay');
  overlay.querySelector('[value=gt]').disabled = !(frame.allowed_overlays || []).includes('gt');
  overlay.querySelector('[value=prediction]').disabled = !(frame.allowed_overlays || []).some(slot => slot.startsWith('prediction_'));
  if (overlay.selectedOptions[0].disabled) overlay.value = 'none';
  overlay.disabled = frame.protected;
  $('#images').replaceChildren();
  const names = {raster: ['Raster (nvdiffrast)', 'Raster-rendered image'], rt: ['RTX Real-Time Path Tracing (RT)', 'RTX RealTimePathTracing'], pt: ['Path Tracing (PT)', 'RTX PathTracing']};
  for (const slot of ['raster', 'rt', 'pt']) {
    const card = element('article', undefined, 'image-card');
    const header = element('header');
    header.append(element('h4', names[slot][0]), element('p', slot === 'raster' && frame.raster_display ? 'HDR display preview' : names[slot][1]));
    card.append(header);
    const mask = overlay.value === 'gt' ? 'gt' : overlay.value === 'prediction' ? 'prediction_' + slot : null;
    if (frame.protected) card.append(element('div', 'Protected or unassigned image. Metadata remains available below.', 'empty'));
    else if (!frame.slots.includes(slot)) card.append(element('div', 'No matching image is recorded for this renderer.', 'empty'));
    else if (mask && !frame.slots.includes(mask)) card.append(element('div', 'No saved overlay for this renderer.', 'empty'));
    else loadImage(card, frame, slot, mask);
    $('#images').append(card);
  }
  $('#display-note').textContent = frame.raster_display
    ? 'Raster uses a fixed logarithmic HDR display preview. RT/PT retain their original PNG display. This view does not establish equal lighting response or full semantic alignment.'
    : 'Missing counterparts and overlays are left empty. Displayed images are existing outputs.';
  detailList($('#frame-details'), {'Comparison qualification': frame.comparison_status, 'Overlay qualification': frame.overlay_status, 'Capture ID': frame.id, 'Flight': frame.flight, 'Family': frame.family_id, 'Causal group': frame.component_id, 'Recorded policy / route': frame.policy, 'Split source hash': frame.split_sha256, 'Raster display contract': frame.raster_display, 'GT class mapping': frame.gt_class_mapping_sha256, 'Prediction class mapping': frame.prediction_class_mapping_sha256});
  savePosition();
}
async function selectRun(id, index = 0) {
  const version = ++requestVersion;
  currentFrame = null;
  $('#previous').disabled = true; $('#next').disabled = true; $('#frame-number').disabled = true;
  $('#review-loading').hidden = false; $('#review-loading').textContent = 'Loading this run…';
  $('#selected-run').hidden = true;
  const [run, page] = await Promise.all([
    get('/api/run?' + new URLSearchParams({dataset: id})),
    get('/api/frames?' + new URLSearchParams({dataset: id, offset: Math.max(0, index), limit: 1}))
  ]);
  if (version !== requestVersion) return;
  currentRun = run; imageIndex = page.items.length ? Math.max(0, index) : 0;
  if (!page.items.length && run.total) return selectRun(id, 0);
  for (const card of document.querySelectorAll('.run-card')) card.classList.toggle('active', card.dataset.run === id);
  showRunContext();
  $('#review-loading').hidden = true; $('#selected-run').hidden = false;
  if (page.items.length) { $('#frame-number').disabled = false; currentFrame = page.items[0]; showFrame(); }
  else { $('#images').replaceChildren(element('p', 'No valid frames were indexed for this run.')); $('#frame-label').textContent = ''; }
}
async function moveTo(index) {
  if (!currentRun || index < 0 || index >= currentRun.total) return;
  const version = ++requestVersion;
  $('#images').replaceChildren(element('p', 'Loading image…'));
  const page = await get('/api/frames?' + new URLSearchParams({dataset: currentRun.dataset.id, offset: index, limit: 1}));
  if (version !== requestVersion || !page.items.length) return;
  imageIndex = index; currentFrame = page.items[0]; showFrame();
}
function showReferences() {
  const target = $('#references'); target.replaceChildren();
  for (const ref of state.references) {
    const row = element('div', undefined, 'reference-row');
    row.append(element('strong', ref.owner + ' · ' + ref.purpose));
    row.append(element('p', ref.path || 'Publication reference still to be resolved'));
    row.append(element('span', ref.verified ? 'Source hash verified · runtime scope separate' : 'Reference not yet verified', 'reference-status' + (ref.verified ? '' : ' unresolved')));
    target.append(row);
  }
  const scene=state.setup.locked_scene;
  const sceneRow=element('div',undefined,'reference-row');
  sceneRow.append(element('strong','Group 2 fixed scene · '+scene.label),element('p',scene.root_file),element('p','Root SHA256: '+scene.root_sha256),element('p','Manifest SHA256: '+scene.manifest_sha256));target.prepend(sceneRow);
  detailList($('#settings'), Object.fromEntries(state.settings.map(setting => [setting.name, setting.value_source + ' — ' + setting.rationale])));
  $('#policy-references').textContent = JSON.stringify(state.policy_trajectory, null, 2);
}
function options(selector, values, selected) {
  const target = $(selector); target.replaceChildren();
  for (const value of values) {
    const option = element('option', value.label); option.value = String(value.id);
    option.disabled = Boolean(value.disabled); target.append(option);
  }
  if (selected !== undefined && [...target.options].some(option => option.value === String(selected) && !option.disabled)) target.value = String(selected);
}
function outputFolder() {
  const slug = $('#experiment-name').value.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0,80) || 'new-experiment';
  return state.setup.defaults.output_root + '/' + slug + '/';
}
function selectedFlight() { return state.setup.flights.find(flight => flight.id === $('#flight-record').value); }
function updateOutput() { $('#output-preview').textContent = outputFolder(); }
function updateDraftControls() {
  const setup = state.setup, source = $('#view-source').value;
  const replay = source === 'existing_flight', flight = source !== 'randomized';
  $('#flight-input-row').hidden = !replay;
  $('#flight-record-note').hidden = !replay;
  $('#policy-section').hidden = source !== 'new_flight';
  $('#cadence-row').hidden = !flight;
  $('#image-count-row').hidden = flight;
  $('#camera-distance-row').hidden = flight;
  $('#camera-distance-inputs').hidden = flight || $('#camera-distance-mode').value !== 'metres';
  for(const id of ['camera-distance-min','camera-distance-max'])$('#'+id).disabled=$('#camera-distance-inputs').hidden;
  $('#capture-budget').disabled = flight;
  $('#flight-target').hidden = !flight;
  $('#seed-choice').disabled = replay;
  $('#episode-steps').disabled = replay || !flight;
  $('#capture-interval').disabled = !flight;
  const record = replay ? selectedFlight() : null;
  if (window.captureSource !== source) {
    $('#resolution-choice').value=source==='randomized'?'1920x1080':'2464x2056';
    window.captureSource=source;
  }
  if (record) {
    $('#seed-choice').value = record.seed;
    if (window.captureRecord !== record.id) {
      $('#capture-interval').value=record.capture_interval_steps; $('#interval-unit').value='steps'; $('#episode-steps').value=record.steps; window.captureRecord=record.id;
    }
    $('#flight-record-note').textContent = 'Recorded ' + format(record.policy) + ' flight · ' + format(record.steps) + ' simulation steps. Its seed, policy and route are preserved; capture cadence can be requested separately. Scene compatibility and data-use permissions will be checked before replay.';
  } else if (replay) $('#flight-record-note').textContent = 'No verified flight records are configured.';
  const playbook = setup.playbooks.find(item => item.id === $('#playbook-choice').value);
  $('#playbook-description').textContent = playbook?.description || 'Select an enrolled playbook.';
  $('#region-row').hidden = source !== 'new_flight' || playbook?.inspection_mode !== 'segment_total_nbv';
  const steps = Number($('#episode-steps').value);
  $('#capture-interval').step=$('#interval-unit').value==='seconds'?'0.1':'1';
  $('#capture-interval').min=$('#interval-unit').value==='seconds'?'0.1':'1';
  const interval = captureSteps();
  const dt = record?.simulation_dt_s || setup.defaults.simulation_dt_s;
  $('#flight-target-value').textContent = steps && interval ? Math.ceil(steps/interval).toLocaleString() + ' target captures · ' + steps.toLocaleString() + ' steps' + (dt ? ' · every ' + (interval*dt).toLocaleString() + ' simulation seconds' : '') : 'Requires a complete playbook';
  $('#cadence-summary').textContent = Number.isSafeInteger(interval) && interval>0 ? interval+' steps · '+(interval*dt).toLocaleString()+' simulation seconds between captures. Simulation timestep: '+dt+' s.' : 'Choose an interval equivalent to a whole number of simulation steps.';
  $('#width-row').hidden=$('#height-row').hidden=$('#resolution-choice').value!=='custom';
  $('#image-width').disabled=$('#image-height').disabled=$('#resolution-choice').value!=='custom';
  $('#exposure-ev').disabled=$('#exposure-mode').value!=='manual';
  $('#fill-controls').hidden=$('#lighting-choice').value!=='fixed_fill_candidate';
  $('#exposure-row').hidden=$('#exposure-mode').value!=='manual';
  updateOutput();
  updateCaptureAvailability();
}
function initializeFills(){
  const target=$('#directional-fills');target.replaceChildren();
  for(const direction of Object.keys(state.setup.directional_fill_defaults||{})){
    const value=1;
    const label=element('label',direction.replace('positive_','+').replace('negative_','−').toUpperCase()+' fill ');
    const output=element('output',value+'×'),input=element('input');input.type='range';input.min='0';input.max='2';input.step='0.05';input.value=value;input.dataset.fill=direction;
    input.addEventListener('input',()=>output.textContent=Number(input.value)+'×');label.append(output,input);target.append(label);
  }
}
function resolution(){return $('#resolution-choice').value==='custom'?[Number($('#image-width').value),Number($('#image-height').value)]:$('#resolution-choice').value.split('x').map(Number);}
function captureSteps(){
 const record=$('#view-source').value==='existing_flight'?selectedFlight():null;
 const dt=record?.simulation_dt_s||state.setup.defaults.simulation_dt_s;
 const value=Number($('#capture-interval').value);
 const steps=$('#interval-unit').value==='seconds'?value/dt:value;
 return Math.abs(steps-Math.round(steps))<1e-8?Math.round(steps):NaN;
}
function initializeCapture() {
  const setup = state.setup;
  const scene = setup.locked_scene;
  $('#fixed-scene-label').textContent = scene.label || 'Group 2 scene not configured';
  $('#fixed-scene-note').textContent = scene.verified ? 'Source pins verified' : 'Source pins unverified';
  options('#policy-choice', setup.policies, 'scripted');
  options('#playbook-choice', setup.playbooks);
  options('#region-choice', [{id:'all',label:'All authored components'}, ...setup.regions]);
  const flights = setup.flights.map(flight => {
    const date = flight.created_at ? new Date(flight.created_at).toLocaleDateString('en-US',{month:'short',day:'numeric',timeZone:'America/New_York'}) : flight.id.slice(0,8);
    return {id:flight.id,label:date + ' · Seed ' + flight.seed + ' · Scripted inspection · ' + flight.id.split('_').at(-1)};
  });
  options('#flight-record', flights.length ? flights : [{id:'',label:'No recorded flights configured',disabled:true}], setup.defaults.reference_flight);
  $('#seed-choice').value=setup.defaults.seed;
  $('#capture-interval').value=setup.defaults.capture_interval_steps;
  $('#episode-steps').value=setup.defaults.episode_steps;
  initializeFills();
  options('#lighting-choice', setup.lighting_options,'recorded');
  $('#capture-budget').value=setup.defaults.capture_budget||100;
  if (setup.errors.length) $('#issues').textContent = [$('#issues').textContent,...setup.errors].filter(Boolean).join('\n');
  updateDraftControls();
}
function downloadJSON(data, filename) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const link = element('a'); link.href=url; link.download=filename; link.click(); URL.revokeObjectURL(url);
}
function cameraDistance(){
 if($('#view-source').value!=='randomized'||$('#camera-distance-mode').value==='template')return null;
 return {min:Number($('#camera-distance-min').value),max:Number($('#camera-distance-max').value)};
}
function captureSettings() {
  if (!$('#generation-form').reportValidity()) return;
  const dimensions=resolution();
  if (!dimensions.every(value=>Number.isSafeInteger(value)&&value>=1080)) { $('#draft-status').textContent='Resolution must be whole pixels, at least 1080 × 1080.'; return; }
  const distance=cameraDistance();
  if(distance&&(![distance.min,distance.max].every(value=>Number.isFinite(value)&&value>0)||distance.max<distance.min)){$('#draft-status').textContent='Camera distance requires positive minimum ≤ maximum metres.';return;}
  const interval=captureSteps();
  if ($('#view-source').value!=='randomized'&&(!Number.isSafeInteger(interval)||interval<1)) { $('#draft-status').textContent='Capture interval must equal a whole number of simulation steps.'; return; }
  if (!new FormData($('#generation-form')).getAll('renderer').length) { $('#draft-status').textContent='Select at least one renderer.'; return; }
  const setup=state.setup, source=$('#view-source').value, record=source==='existing_flight'?selectedFlight():null;
  const playbook=source==='new_flight'?setup.playbooks.find(item=>item.id===$('#playbook-choice').value):null;
  const config={
    schema_version:'g2_generation_setup_draft_v3',status:'unvalidated_draft',executable:false,
    name:$('#experiment-name').value.trim()||null,viewpoint_source:source,scene:setup.locked_scene,
    flight_record:record?{id:record.id,manifest_sha256:record.manifest_sha256,telemetry:record.telemetry}:null,
    policy:source==='new_flight'?$('#policy-choice').value:record?.policy||null,policy_checkpoint:$('#policy-checkpoint').value,playbook,
    component_regions:playbook?.inspection_mode==='segment_total_nbv'?($('#region-choice').value==='all'?setup.regions.map(region=>region.id):[$('#region-choice').value]):null,
    seed:Number($('#seed-choice').value),capture_interval_steps:source==='randomized'?null:interval,
    episode_steps:source==='randomized'?null:Number($('#episode-steps').value),
    capture_interval_request:source==='randomized'?null:{value:Number($('#capture-interval').value),unit:$('#interval-unit').value},
    camera_distance_m:cameraDistance(),
    camera_framing:source==='randomized'?$('#camera-framing').value:null,
    resolution:dimensions,calibration_policy:'Regenerate intrinsics and match aperture to selected aspect ratio; no image stretching',
    pt_samples_per_pixel:null, // Preserve the source configuration; no sampling override.
    exposure_offset_ev:$('#exposure-mode').value==='source'?null:Number($('#exposure-ev').value),
    lighting_source_ref:state.references.find(ref=>ref.id==='g3_lighting'),
    directional_fill_multipliers:$('#fill-controls').hidden?null:Object.fromEntries([...document.querySelectorAll('[data-fill]')].map(input=>[input.dataset.fill,Number(input.value)])),
    image_count:source==='randomized'?Number($('#capture-budget').value):null,
    renderers:new FormData($('#generation-form')).getAll('renderer'),lighting_condition:$('#lighting-choice').value,
    camera_profile:setup.camera_profiles.find(profile=>profile.id===(source==='randomized'?'randomized-v2':'inspector-native')),output:outputFolder(),
    reference_config_sha256:state.config_sha256,note:'Planning only. Validate scene composition, runtime capabilities, split eligibility and resource plan before execution.'
  };
  return config;
}
function downloadDraft() {
  const config=captureSettings();if(!config)return;
  downloadJSON(config,'g2-capture-settings.json');
  $('#draft-status').textContent='Settings JSON downloaded. It contains your selections and provenance; no images were captured.';
}
function modelDataChanged(){
 const d=state.setup.model_datasets?.find(item=>item.id===$('#model-dataset').value);
 $('#model-data-path').value=d?.root||'';$('#model-split-path').value=d?.split_file||'';
 $('#model-split').value=d?.split_file?'recorded':'custom';$('#model-prior-use').value=d?'development':'unknown';
 for(const [role,id] of [['train','train'],['val','val'],['test','test']])$('#model-'+id+'-count').value=d?.counts?.[role]??'';
 updateModelControls();
}
function modelWeightsChanged(){
 const m=state.setup.models.find(item=>item.id===$('#base-model').value);
 $('#model-weights-path').value=m?.checkpoint_path||'';$('#model-weights-sha').value=m?.checkpoint_sha256||'';
 updateModelControls();
}
function updateModelControls(){
 const arch=$('#model-architecture').value,init=$('#model-init').value,mode=$('#model-mode').value;
 const variant=arch==='unet'?'compact_unet':'resnet50';
 $('#model-variant').value=variant;$('#model-variant-label').textContent=arch==='unet'?'Group 2 compact U-Net':'ResNet-50';
 $('#base-model-row').hidden=init!=='checkpoint';
 $('#checkpoint-path-row').hidden=init==='random';$('#checkpoint-sha-row').hidden=init==='random';
 $('#recipe-section').hidden=mode==='evaluate';$('#model-group-row').hidden=$('#model-grouping').value==='frame';
 $('#model-data-path').readOnly=$('#model-dataset').value!=='custom';
 $('#model-split-path').readOnly=$('#model-split').value==='recorded';
 const proposal=$('#model-split').value==='proposal',recorded=$('#model-split').value==='recorded';
 const data=state.setup.model_datasets?.find(d=>d.id===$('#model-dataset').value);
 $('#model-split option[value="recorded"]').disabled=!data?.split_file;
 $('#model-split-path-row').hidden=proposal;
 $('#model-split-path').required=!proposal;
 for(const [role,label] of [['train','Training'],['val','Validation'],['test','Test']]){
   const input=$('#model-'+role+'-count');
   input.readOnly=recorded;input.placeholder=proposal?'Enter planned views':'Optional count check';
   $('#model-'+role+'-label').textContent=label+' views'+(proposal?' · planned':recorded?' · recorded':' · optional check');
 }
 $('#model-split-note').textContent=proposal?'Enter the number of views you want in each subset. This exports a plan only; it does not assign images. Create and review a split file, then choose “Use my own split file” before running.':recorded?'The split path and counts are filled from this dataset’s record. No split entry is needed. These memberships stay unchanged.':'Enter the path to an existing split JSON on the workstation. Leave counts blank to use the file’s counts, or enter expected counts for validation. This does not modify the file.';
 const issues=[];
 if(mode!=='train'&&init!=='checkpoint')issues.push('Fine-tuning and evaluation require an existing segmentation checkpoint.');
 if(arch==='unet'&&init==='backbone')issues.push('This compact U-Net has no pretrained-backbone adapter. Choose random weights or a compatible segmentation checkpoint.');
 const m=state.setup.models.find(item=>item.id===$('#base-model').value);
 if(init==='checkpoint'&&m&&m.architecture!==(arch==='unet'?'unet':'deeplabv3_r50'))issues.push('The selected checkpoint belongs to a different architecture.');
 if($('#model-renderer').value==='raster')issues.push('Raster (nvdiffrast) requires prepared rgb_raster_*.png with the same GT and frame IDs; raw HDR previews are not training inputs.');
 $('#model-profile').textContent=issues.join(' ')||'Architecture and initialization are independent. A recipe preset only fills the editable training settings.';
}
function initializeModel(){
 options('#model-dataset',[...state.datasets.map(d=>({id:d.id,label:d.label})),{id:'custom',label:'Other dataset · enter path'}],state.datasets.find(d=>d.split_sha256)?.id);
 options('#model-mode',state.model_workspace.modes,'train');
 options('#base-model',[...state.setup.models,{id:'custom',label:'Other checkpoint · enter path'}]);
 options('#model-recipe',[{id:'custom',label:'Custom settings'},...state.setup.recipes]);
 modelDataChanged();modelWeightsChanged();
}
function applyModelRecipe(){
 const recipe=state.setup.recipes.find(r=>r.id===$('#model-recipe').value);if(!recipe)return;
 for(const [key,id] of Object.entries({epochs:'epochs',batch:'batch',lr:'lr',lr_schedule:'schedule',warmup_epochs:'warmup',class_weights:'class-weights',amp:'precision'}))if(recipe.values[key]!==undefined)$('#model-'+id).value=recipe.values[key];
 updateModelControls();
}
function modelSettings(){
 if(!$('#model-form').reportValidity())return;
 const count=id=>$('#model-'+id+'-count').value===''?null:Number($('#model-'+id+'-count').value);
 const data=state.setup.model_datasets?.find(d=>d.id===$('#model-dataset').value);
 return {schema_version:'g2_model_setup_v2',experiment:$('#model-name').value,mode:$('#model-mode').value,
 dataset:{id:$('#model-dataset').value,path:$('#model-data-path').value,layout:$('#model-layout').value,renderer:$('#model-renderer').value,prior_use:$('#model-prior-use').value},
 split:{source:$('#model-split').value,path:$('#model-split').value==='proposal'?'':$('#model-split-path').value,sha256:$('#model-split').value==='recorded'?data?.split_sha256:null,grouping:$('#model-grouping').value,group_map:$('#model-group-path').value,counts:{train:count('train'),val:count('val'),test:count('test')}},
 architecture:$('#model-architecture').value,variant:$('#model-variant').value,initialization:$('#model-init').value,
 weights:{path:$('#model-weights-path').value,sha256:$('#model-weights-sha').value},
 recipe:{preset:$('#model-recipe').value,epochs:Number($('#model-epochs').value),batch:Number($('#model-batch').value),lr:Number($('#model-lr').value),schedule:$('#model-schedule').value,warmup:Number($('#model-warmup').value),class_weights:$('#model-class-weights').value,augmentation:$('#model-augmentation').value,precision:$('#model-precision').value},
 input:{width:Number($('#model-width').value),height:Number($('#model-height').value),normalization:'rgb_div_255',taxonomy:'group2'},seed:Number($('#model-seed').value),evaluation_role:$('#model-eval-role').value,
 resources:{plan:$('#model-plan-path').value,cpus:Number($('#model-cpus').value),memory_gib:Number($('#model-memory').value),hours:Number($('#model-hours').value)},reference_config_sha256:state.config_sha256};
}
function downloadModelDraft(){const settings=modelSettings();if(!settings)return;downloadJSON(settings,'g2-model-settings.json');$('#model-draft-status').textContent='Model settings downloaded. Split specifications are recorded without changing membership.';}
async function exportModelSlurm(){
 const settings=modelSettings();if(!settings)return;
 try{
  const response=await fetch('/api/model/export',{method:'POST',headers:{'Content-Type':'application/json','X-Probe-Token':state.model_export.token},body:JSON.stringify(settings)});
  if(!response.ok){const result=await response.json();throw new Error(result.error||'Export failed');}
  const url=URL.createObjectURL(await response.blob()),link=element('a');link.href=url;link.download='g2-model-slurm.zip';link.click();URL.revokeObjectURL(url);
  $('#model-draft-status').textContent='Model Slurm package downloaded. Run its preflight on the workstation before submission. No model job was launched.';
 }catch(error){$('#model-draft-status').textContent=error.message;}
}
async function boot() {
  try {
    state = await get('/api/summary');
    $('#issues').textContent = state.errors.join('\n');
    for (const run of state.datasets) {
      const card = element('button', undefined, 'run-card'); card.dataset.run = run.id;
      card.append(element('span', kinds[run.format] || 'Saved run', 'run-icon'), element('strong', run.label), element('span', run.frames.toLocaleString() + ' images', 'run-meta'));
      card.addEventListener('click', () => selectRun(run.id).catch(fail)); $('#runs').append(card);
    }
    showReferences(); initializeCapture(); initializeModel(); initializeProbe(); initializeDatasetCapture();
    const hash = new URLSearchParams(location.hash.slice(1));
    const selected = state.datasets.find(run => run.id === hash.get('run')) || state.datasets[0];
    if (selected) {
      const stored = Number(hash.get('image') || 1);
      await selectRun(selected.id, Number.isSafeInteger(stored) && stored > 0 ? stored - 1 : 0);
    }
    else $('#review-loading').textContent = 'No saved runs configured. Add an approved local data source to begin.';
  } catch (error) { fail(error); $('#review-loading').textContent = 'Unable to load the selected run.'; }
}
for (const button of document.querySelectorAll('[data-workspace]')) {
  button.addEventListener('click', () => {
    for (const item of document.querySelectorAll('[data-workspace]')) item.removeAttribute('aria-current');
    button.setAttribute('aria-current', 'page');
    for(const name of ['review','generate','model'])$('#'+name+'-workspace').hidden=button.dataset.workspace!==name;
  });
}
$('#previous').addEventListener('click', () => moveTo(imageIndex - 1).catch(fail));
$('#next').addEventListener('click', () => moveTo(imageIndex + 1).catch(fail));
$('#frame-number').addEventListener('change', () => {
  const index = Number($('#frame-number').value) - 1;
  if (!Number.isInteger(index) || !currentRun || index < 0 || index >= currentRun.total) { $('#frame-number').value = imageIndex + 1; return; }
  moveTo(index).catch(fail);
});
$('#overlay').addEventListener('change', showFrame);
$('#open-references').addEventListener('click', () => $('#references-dialog').showModal());
$('#close-references').addEventListener('click', () => $('#references-dialog').close());
$('#view-source').addEventListener('change',()=>{updateDraftControls();captureEpoch++;clearTimeout(captureTimer);pollCapture();});
$('#policy-choice').addEventListener('change',()=>{$('#policy-checkpoint-row').hidden=$('#policy-choice').value==='scripted';updateDraftControls();});
for(const id of ['camera-distance-mode','flight-record','playbook-choice','capture-interval','interval-unit','episode-steps','resolution-choice','lighting-choice','exposure-mode'])$('#'+id).addEventListener('change',updateDraftControls);
$('#scene-reference').addEventListener('click',()=>$('#references-dialog').showModal());
$('#reset-fills').addEventListener('click',initializeFills);
$('#render-probe').addEventListener('click',startLightingProbe);
for(const id of ['capture-interval','episode-steps'])$('#'+id).addEventListener('input',updateDraftControls);
$('#experiment-name').addEventListener('input',updateOutput);
$('#model-dataset').addEventListener('change',modelDataChanged);
$('#model-split').addEventListener('change',()=>{
 if($('#model-split').value==='recorded'){modelDataChanged();return;}
 $('#model-split-path').value='';
 for(const role of ['train','val','test'])$('#model-'+role+'-count').value='';
 updateModelControls();
});
$('#base-model').addEventListener('change',modelWeightsChanged);
$('#model-recipe').addEventListener('change',applyModelRecipe);
for(const id of ['model-mode','model-architecture','model-init','model-split','model-grouping','model-renderer'])$('#'+id).addEventListener('change',updateModelControls);
$('#export-model-slurm').addEventListener('click',exportModelSlurm);
$('#model-form').addEventListener('submit',event=>event.preventDefault());
$('#save-model-draft').addEventListener('click',downloadModelDraft);
$('#generation-form').addEventListener('submit', event => event.preventDefault());
$('#save-draft').addEventListener('click', downloadDraft);
boot();

let probeTimer,previewJobId=null,probeEpoch=0;
function initializeProbe(){
 const probe=state.lighting_probe;
 options('#probe-pose',probe?.poses||[{id:'',label:'Probe worker unavailable',disabled:true}]);
 $('#render-probe').disabled=!probe?.enabled;
 $('#probe-status').textContent=probe?.enabled?'Ready · one scheduled GPU render at a time.':'Lighting probe is not enabled on this server.';
 if(probe?.enabled)pollProbe();
}
async function startLightingProbe(){
 probeEpoch++;clearTimeout(probeTimer);
 $('#render-probe').disabled=true;
 $('#probe-images').replaceChildren();$('#probe-display-note').hidden=true;$('#probe-result-title').hidden=true;
 $('#probe-settings-note').textContent='';
 $('#probe-status').textContent='Submitting one-view GPU probe…';
 try{
  const response=await fetch('/api/probe',{method:'POST',headers:{'Content-Type':'application/json','X-Probe-Token':state.lighting_probe.token},body:JSON.stringify({
   resolution:resolution(),lighting:$('#view-source').value==='randomized'&&$('#lighting-choice').value==='recorded'?'sun_only_candidate':$('#lighting-choice').value,pose:Number($('#probe-pose').value),experiment:$('#experiment-name').value||'lighting-probe',
   exposure_ev:$('#exposure-mode').value==='source'?null:Number($('#exposure-ev').value),
   fills:$('#fill-controls').hidden?{}:Object.fromEntries([...document.querySelectorAll('[data-fill]')].map(input=>[input.dataset.fill,Number(input.value)]))
  })});
  const result=await response.json();if(!response.ok)throw new Error(result.error||'Probe submission failed');
  previewJobId=result.id;showProbe(result);
 }catch(error){$('#probe-status').textContent=error.message;$('#render-probe').disabled=false;}
}
function showProbe(result){
 const active=['queued','running'].includes(result.state);
 $('#render-probe').disabled=active;
 $('#probe-status').textContent=result.state==='idle'?'Ready · one scheduled GPU render at a time.':
  'Job '+result.job_id+' · '+result.state+(result.scheduler_state?' · '+result.scheduler_state:'')+(result.state==='completed'?' · three new images validated':'');
 $('#probe-log-details').hidden=!result.job_id;
 $('#probe-log').textContent=[result.output||'',...(result.validation_errors||[]),result.log_tail||''].join('\n');
 if(result.state==='completed'){
  const captured=result.result.request;
  $('#probe-settings-note').textContent='Rendered settings: '+(state.lighting_probe.poses.find(item=>item.id===captured.pose)?.label||'Preview angle')+' · '+captured.resolution.join(' × ')+' · '+({recorded:'source-authored lighting',sun_only_candidate:'Sun only',fixed_fill_candidate:'fixed directional fills'}[captured.lighting])+'. Change controls, then render again to update these images.';
  $('#probe-images').replaceChildren();
  for(const [slot,label] of [['raster','Raster (nvdiffrast)'],['rt','RTX Real-Time Path Tracing (RT)'],['pt','Path Tracing (PT)']]){
   const card=element('article',undefined,'image-card'),header=element('header');header.append(element('h4',label));card.append(header);
   const image=element('img');image.alt=label+' lighting probe';image.src='/api/probe/image?'+new URLSearchParams({id:result.id,slot});card.append(image);$('#probe-images').append(card);
  }
  $('#probe-display-note').hidden=false;$('#probe-result-title').hidden=false;
 }
 if(active)probeTimer=setTimeout(pollProbe,4000);
}
async function pollProbe(){const epoch=probeEpoch;try{const result=await get('/api/probe/status');if(epoch!==probeEpoch)return;if(!previewJobId&&result.state==='completed')return;if(['queued','running'].includes(result.state))previewJobId=result.id;showProbe(result);}catch(error){$('#probe-status').textContent='Unable to read probe status: '+error.message;$('#render-probe').disabled=false;}}

let captureBusy=false,captureTimer,captureEpoch=0;
function updateCaptureAvailability(){
 const isFlight=$('#view-source').value!=='randomized',capabilities=isFlight?state?.flight_capture:state?.dataset_capture;
 const outputs=new FormData($('#generation-form')).getAll('renderer');
 let reason=!capabilities?.enabled?'Capture is not enabled on this server.':'';
 if(!reason&&$('#exposure-mode').value!=='source')reason='Choose Keep source exposure for this runner.';
 if(!reason&&resolution().reduce((a,b)=>a*b,1)>state.dataset_capture.max_pixels)reason='This resolution needs sizing; choose inspector-native resolution or smaller.';
 if(!reason&&(!outputs.includes('rt')||!outputs.includes('pt')))reason='Matched capture requires RT and PT.';
 if(isFlight){


 }else{
  const limit=outputs.includes('raster')?capabilities?.max_raster_frames:capabilities?.max_frames;
  if(!reason&&Number($('#capture-budget').value)>limit)reason='For more than '+limit+' views, use Export Slurm job.';
 }
 $('#capture-availability').textContent=reason||(isFlight?'Ready · Group 2 flight capture with matched RT/PT, optional Raster and GT. Saved settings start a new flight; they do not replay historical poses.':'Ready · randomized Factory capture. The lighting preview is optional.');
 $('#start-capture').disabled=Boolean(reason)||captureBusy;
 $('#export-slurm').disabled=!capabilities?.enabled;
 $('#export-slurm').title='Export workstation settings and the corresponding Slurm launcher';$('#start-capture').title=reason||'Start capture';
}
function initializeDatasetCapture(){
 updateCaptureAvailability();
 if(state.dataset_capture?.enabled)pollCapture();
}
function capturePayload(){return {
 resolution:resolution(),lighting:$('#lighting-choice').value,seed:Number($('#seed-choice').value),budget:Number($('#capture-budget').value),viewpoint_source:$('#view-source').value,
 camera_distance_m:cameraDistance(),
 camera_framing:$('#view-source').value==='randomized'?$('#camera-framing').value:null,
 renderers:new FormData($('#generation-form')).getAll('renderer'),experiment:$('#experiment-name').value||'new-experiment',
 exposure_ev:$('#exposure-mode').value==='source'?null:Number($('#exposure-ev').value),
 fills:$('#fill-controls').hidden?{}:Object.fromEntries([...document.querySelectorAll('[data-fill]')].map(input=>[input.dataset.fill,Number(input.value)]))
};}
async function downloadSlurm(){
 const settings=captureSettings();if(!settings)return;
 $('#export-slurm').disabled=true;$('#draft-status').textContent='Preparing workstation Slurm package…';
 try{
  const flight=$('#view-source').value!=='randomized';
  const response=await fetch(flight?'/api/flight/export':'/api/capture/export',{method:'POST',headers:{'Content-Type':'application/json','X-Probe-Token':flight?state.flight_capture.token:state.dataset_capture.token},body:JSON.stringify(flight?settings:{request:capturePayload(),settings})});
  if(!response.ok){const result=await response.json();throw new Error(result.error||'Export failed');}
  const url=URL.createObjectURL(await response.blob()),link=element('a');link.href=url;link.download=flight?'g2-flight-slurm.zip':'g2-slurm-capture.zip';link.click();URL.revokeObjectURL(url);
  $('#draft-status').textContent=flight?'Flight package downloaded. Run python3 submit.py --plan, then --submit on the workstation. Group 3 CLI handles Slurm.':'Slurm package downloaded. Run bash submit.sh --plan, then --submit on the workstation.';
 }catch(error){$('#draft-status').textContent=error.message;}
 finally{$('#export-slurm').disabled=false;}
}
$('#export-slurm').addEventListener('click',downloadSlurm);
async function startDatasetCapture(){
 if(!$('#generation-form').reportValidity())return;
 captureEpoch++;captureBusy=true;updateCaptureAvailability();clearTimeout(captureTimer);
 $('#capture-result').replaceChildren();$('#capture-progress').textContent='';$('#capture-log').textContent='';$('#capture-logs').hidden=true;
 const flight=$('#view-source').value!=='randomized';
 $('#capture-status').textContent=flight?'Submitting Group 3 CLI flight…':'Submitting randomized dataset capture…';
 try{
  const response=await fetch(flight?'/api/flight':'/api/capture',{method:'POST',headers:{'Content-Type':'application/json','X-Probe-Token':flight?state.flight_capture.token:state.dataset_capture.token},body:JSON.stringify(flight?captureSettings():capturePayload())});
  const result=await response.json();if(!response.ok)throw new Error(result.error||'Capture submission failed');showCapture(result);
 }catch(error){captureBusy=false;updateCaptureAvailability();$('#capture-status').textContent=error.message;}
}
function showCapture(result){
 captureBusy=['queued','running'].includes(result.state);updateCaptureAvailability();
 $('#capture-status').textContent=result.state==='idle'?'No capture job started.':'Job '+result.job_id+' · '+result.state+(result.scheduler_state?' · '+result.scheduler_state:'');
 $('#capture-progress').textContent=result.progress?result.progress.rendered+' / '+result.progress.target+(result.kind==='flight'?' flight views validated.':' views rendered. Checkpoint validation completes before the job reports success.'):'';
 $('#capture-result').replaceChildren();
 if(result.state==='completed'){
  const completed=result.result;
  $('#capture-result').append(element('strong',completed.frames+(result.kind==='flight'?' flight captures · required outputs verified':' new captures · frame checkpoints verified')),element('p',completed.dataset,'field-note'),element('p','Development dataset. Split assignment and modeling acceptance are separate.','field-note'));
 }
 $('#capture-logs').hidden=!result.job_id;$('#capture-log').textContent=[result.output||'',...(result.validation_errors||[]),result.log_tail||''].join('\n');
 if(captureBusy)captureTimer=setTimeout(pollCapture,4000);
}
async function pollCapture(){const epoch=captureEpoch;try{const result=await get($('#view-source').value==='randomized'?'/api/capture/status':'/api/flight/status');if(epoch!==captureEpoch)return;showCapture(result);}catch(error){$('#capture-status').textContent='Unable to read capture status: '+error.message;}}
$('#start-capture').addEventListener('click',startDatasetCapture);
for(const id of ['capture-budget','image-width','image-height'])$('#'+id).addEventListener('input',updateCaptureAvailability);
for(const input of document.querySelectorAll('[name=renderer]'))input.addEventListener('change',updateCaptureAvailability);

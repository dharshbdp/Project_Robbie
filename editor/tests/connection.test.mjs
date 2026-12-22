import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createContext, runInContext } from 'node:vm';

const source = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');

function harness({ native, preview = false } = {}) {
  const elements = new Map();
  const status = { dataset: {}, title: '' };
  const context = createContext({
    console, URLSearchParams, setTimeout, clearTimeout, setInterval, clearInterval,
    localStorage: { getItem: () => null },
    window: { location: { search: preview ? '?preview=1' : '' }, addEventListener() {},
      ...(native ? { __TAURI__: { core: { invoke: native } } } : {}) },
    document: {
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, { textContent: '', style: {}, innerHTML: '',
          closest: () => status, appendChild() {} });
        return elements.get(id);
      },
      createElement(tag) {
        return {
          tagName: tag.toUpperCase(),
          className: '',
          textContent: '',
          innerHTML: '',
          style: {},
          appendChild() {},
        };
      }
    },
  });
  runInContext(source, context);
  runInContext('showToast = () => {}', context);
  return { context, elements, status, run: code => runInContext(code, context) };
}

test('ordinary browser mode cannot silently return mock chat', async () => {
  const app = harness();
  await assert.rejects(app.run("invoke('ask_robbie', {prompt: 'hello'})"), /launch_editor/);
});

test('preview mode is explicit and identifies sample data', async () => {
  const app = harness({ preview: true });
  await app.run('syncBackendStatus()');
  assert.equal(app.elements.get('sidebar-model-label').textContent, 'Preview — sample data');
  assert.equal(app.status.dataset.connected, 'false');
});

test('backend errors propagate instead of being treated as an empty answer', async () => {
  const app = harness({ native: async () => JSON.stringify({ error: 'Missing checkpoint' }) });
  await assert.rejects(app.run("invoke('ask_robbie', {prompt: 'hello'})"), /Missing checkpoint/);
});

test('status displays the backend checkpoint and actual configuration', async () => {
  const app = harness({ native: async () => JSON.stringify({ loaded: true, model: 'Robbie 26.4M',
    device: 'cuda', checkpoint: 'checkpoints/answers_run/best_answers.pt',
    context_tokens: 256, max_tokens: 100, temperature: 0 }) });
  await app.run('syncBackendStatus()');
  assert.equal(app.elements.get('sidebar-model-label').textContent, 'Robbie 26.4M · CUDA');
  assert.match(app.elements.get('settings-model-checkpoint').textContent, /answers_run/);
  assert.match(app.elements.get('settings-model-config').textContent, /256 token context/);
  assert.equal(app.status.dataset.connected, 'true');
});

test('new chat resets backend before clearing the visible conversation', async () => {
  const calls = [];
  const app = harness({ native: async command => { calls.push(command); return '{"turns":0}'; } });
  app.run("state.chatMessages = [{role: 'user', content: 'hello'}]");
  await app.run('resetChatSession()');
  assert.deepEqual(calls, ['reset_chat']);
  assert.equal(app.run('state.chatMessages.length'), 0);
});

test('failed reset preserves the visible conversation', async () => {
  const app = harness({ native: async () => { throw new Error('Disconnected'); } });
  app.run("state.chatMessages = [{role: 'user', content: 'hello'}]");
  await app.run('resetChatSession()');
  assert.equal(app.run('state.chatMessages.length'), 1);
});

test('chat history restoration correctly identifies Robbie assistant vs user messages', async () => {
  const app = harness({ native: async () => JSON.stringify({
    loaded: true,
    model: 'Robbie 50M',
    device: 'cuda',
    checkpoint: 'checkpoints/stage2_50m_conversational_transformer.pt',
    context_tokens: 512,
    max_tokens: 128,
    temperature: 0.7,
    turns: 2,
    history: [
      { role: 'User', content: 'hello from human' },
      { role: 'Robbie', content: 'Hello! I am Robbie.' }
    ]
  }) });
  await app.run('syncBackendStatus()');
  assert.equal(app.run('state.chatMessages.length'), 2);
  assert.equal(app.run('state.chatMessages[0].role'), 'user');
  assert.equal(app.run('state.chatMessages[1].role'), 'assistant');
});

test('patent lab renders score, boosted score, claim chart, and boosters cleanly', async () => {
  const app = harness({ preview: true });
  const raw = await app.run("invoke('evaluate_patent', { title: 'Test Valve', description: 'Closed-loop valve.' })");
  const report = JSON.parse(raw);
  assert.equal(report.profile.title, 'Test Valve');
  assert.equal(report.boosted_score, 64.5);
  app.run(`renderPatentReport(${raw})`);
  assert.equal(app.elements.get('patent-score-main').textContent, 'N/A');
  assert.equal(app.elements.get('patent-score-boosted').textContent, 'N/A');
  assert.match(app.elements.get('patent-chart-tbody').innerHTML, /F1/);
  assert.match(app.elements.get('patent-boosters-list').innerHTML, /P1/);
});


test('patent boost sends dossier_id and updates live score breakdown', async () => {
  const seen = [];
  const app = harness({
    native: async (command, args) => {
      seen.push({ command, args });
      if (command === 'boost_patent') {
        return JSON.stringify({
          dossier_id: args.dossier_id,
          profile: { title: 'AIDL', domain_tags: ['Mechanical'], cpc_codes: ['F16H', 'B60G'] },
          score: {
            evidence_status: 'screened', overall_score: 81.4,
            anticipation_safety: 85.0,
            non_obviousness: 82.0,
            technical_specificity: 90.0,
            whitespace_score: 68.0,
            patentability_band: 'High Patentability Potential',
          },
          evidence_version: 2,
          comparison: {status: 'compared', delta: -1.4, revision: 'cam follower', feature_id: 'F1'},
          boosted_score: 80.0,
          claim_chart: [{ feature_id: 'F1', feature_text: 'Opposed cam tracks', status: 'novel', similarity: 0.18 }],
          boosters: [{ pivot_id: 'P1', title: 'Compliant Preload', verified_safe: true, projected_score_gain: 5.4, prior_art_limitation: 'L', proposed_modification: 'M', draft_claim_limitation: 'C', verification_query: 'rover compliant preload cam' }],
          prior_art: [],
          draft_claims: ['1. Claim'],
          search_stats: { patents_found: 1, papers_found: 2, code_found: 0 },
          disclaimer: 'Advisory only.',
        });
      }
      return '{}';
    },
  });
  app.run("state.activePatentReport = { dossier_id: 'pat_aidl_1' }");
  app.run("document.getElementById('patent-feature').value = 'F1'; document.getElementById('patent-revision').value = 'cam follower'");
  await app.run('handleBoostPatent()');
  assert.equal(seen[0].args.revision, 'cam follower');
  assert.equal(seen[0].args.feature_id, 'F1');
  assert.match(app.elements.get('patent-score-delta').textContent, /-1.4/);
  assert.equal(seen[0].command, 'boost_patent');
  assert.equal(seen[0].args.dossier_id, 'pat_aidl_1');
  assert.equal(app.elements.get('patent-score-main').textContent, '81.4/100');
  assert.equal(app.elements.get('patent-score-boosted').textContent, '80.0/100');
});


test('claim chart links the local passage to its retrieved evidence', () => {
  const app = harness({ preview: true });
  const report = {
    evidence_version: 2, score: { evidence_status: 'insufficient' },
    search_stats: {scored_documents: 1, discovery_only: 3},
    claim_chart: [{feature_id: 'F2', feature_text: 'Encoder', origin: 'Design.pdf, page 8',
      best_doc_id: 'US123', best_doc_url: 'https://example.org/patent',
      matched_section: 'claim 21', matched_excerpt: 'Optical encoder', similarity: 0.92}]
  };
  app.run(`renderPatentReport(${JSON.stringify(report)})`);
  const chart = app.elements.get('patent-chart-tbody').innerHTML;
  assert.match(chart, /Design.pdf, page 8/);
  assert.match(chart, /claim 21/);
  assert.match(chart, /Optical encoder/);
  assert.match(app.elements.get('patent-comparison').textContent, /3 search-only/);
  assert.equal(app.elements.get('patent-score-main').textContent, 'N/A');
});


test('patent progress follows backend frames and resets after a failed run', async () => {
  let channel, rejectJob;
  const app = harness({native(command, args) {
    assert.equal(command, 'boost_patent');
    channel = args.progress;
    return new Promise((_, reject) => { rejectJob = reject; });
  }});
  app.run("window.__TAURI__.core.Channel = class {}; state.activePatentReport = {dossier_id: 'demo'}");
  const job = app.run('handleBoostPatent()');
  const bar = app.elements.get('patent-progress-bar');
  const meter = app.elements.get('patent-progress-meter');
  meter.removeAttribute = key => { delete meter[key]; };
  assert.equal(bar.style.display, 'flex');
  channel.onmessage({message: 'Comparing F2\nwith US123', completed: 1, total: 7});
  assert.equal(app.elements.get('patent-progress-text').textContent, 'Comparing F2 with US123');
  assert.equal(meter.value, 1);
  assert.equal(meter.max, 7);
  channel.onmessage({message: 'Saving report'});
  assert.equal(meter.value, undefined);
  assert.equal(app.elements.get('patent-progress-count').textContent, '');
  rejectJob(new Error('failed'));
  await job;
  assert.equal(bar.style.display, 'none');
  assert.equal(app.elements.get('btn-patent-boost').disabled, false);
  channel.onmessage({message: 'late update'});
  assert.equal(app.elements.get('patent-progress-text').textContent, 'Saving report');
});

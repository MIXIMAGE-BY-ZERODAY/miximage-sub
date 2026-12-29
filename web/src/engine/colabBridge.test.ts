import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  COLAB_GITHUB_NOTEBOOK_URL,
  ColabUnavailableError,
  checkColabHealth,
  generateColabNotebookJson,
  generateColabServerPython,
  normalizeColabUrl,
} from './colabBridge';

test('normalizeColabUrl trims whitespace, strips trailing slashes, and prepends https://', () => {
  assert.equal(normalizeColabUrl(''), '');
  assert.equal(normalizeColabUrl('   '), '');
  assert.equal(
    normalizeColabUrl('  abc-123.trycloudflare.com///  '),
    'https://abc-123.trycloudflare.com'
  );
  assert.equal(
    normalizeColabUrl('https://xyz.trycloudflare.com/'),
    'https://xyz.trycloudflare.com'
  );
  assert.equal(
    normalizeColabUrl('http://127.0.0.1:8765/'),
    'http://127.0.0.1:8765'
  );
});

test('checkColabHealth returns ok:false immediately for blank URL', async () => {
  const res = await checkColabHealth('   ');
  assert.equal(res.ok, false);
  assert.equal(res.cuda, false);
  assert.ok(res.error && res.error.length > 0);
});

test('ColabUnavailableError exposes distinct class and error name', () => {
  const err = new ColabUnavailableError('GPU quota exhausted');
  assert.ok(err instanceof Error);
  assert.ok(err instanceof ColabUnavailableError);
  assert.equal(err.name, 'ColabUnavailableError');
  assert.equal(err.message, 'GPU quota exhausted');
});

test('generateColabServerPython includes async job endpoints and NVENC -> libx264 fallback', () => {
  const py = generateColabServerPython();
  assert.ok(py.includes('/health'));
  assert.ok(py.includes('/render/start'));
  assert.ok(py.includes('/render/status/'));
  assert.ok(py.includes('/render/chunk/'));
  assert.ok(py.includes('/render/ack/'));
  assert.ok(py.includes('/render/result/'));
  assert.ok(py.includes('/render/cancel/'));
  assert.ok(py.includes('torch.inference_mode()'));
  assert.ok(py.includes('"nv12"'));
  assert.ok(py.includes('h264_nvenc'));
  assert.ok(py.includes('silk_ribbon_flow'));
  assert.ok(py.includes('liquid_glass_wave'));
  assert.ok(py.includes('velvet_nebula'));
  assert.ok(py.includes('liquid_pearls'));
  assert.ok(py.includes('cinematic_horizon'));
  assert.ok(py.includes('orbital_silk_ring'));
  assert.ok(py.includes('3d_horizon_wave'));
  assert.ok(py.includes('3d_chrome_torus'));
  assert.ok(py.includes('3d_aurora_ribbons'));
  assert.ok(py.includes('3d_particle_tunnel'));
  assert.ok(py.includes('3d_prism_gyro'));
  assert.ok(py.includes('3d_spectrum_city'));
  assert.ok(py.includes('DRIVE_RENDER_DIR'));
  assert.ok(py.includes('MixImage_3D_Renders'));
  assert.ok(py.includes('driveMounted'));
  assert.ok(py.includes('saveToDrive'));
  assert.ok(py.includes('overlayBlendMode'));
  assert.ok(py.includes('HAS_ASS_FILTER'));
  assert.ok(py.includes('subtitles.ass'));
  assert.ok(py.includes('SERVER_VERSION'));
  assert.ok(py.includes('_probe_video_meta'));
  assert.ok(py.includes('class _VideoFrameSource'));
  assert.ok(py.includes('_try_init_stream'));
  assert.ok(py.includes('setpts=(PTS-STARTPTS)'));
  assert.ok(py.includes('cv2.CAP_PROP_FPS'));
  assert.ok(py.includes('cfg.get("videoDuration")'));
  assert.ok(py.includes('cfg.get("overlayVideoDuration")'));
  assert.ok(py.includes('style == "dot_halftone"'));
  assert.ok(py.includes('style == "pixel_grid"'));
  assert.ok(py.includes('style == "double_flame"'));
  assert.ok(py.includes('style == "mirror_needles"'));
  assert.ok(py.includes('style == "mesh_ribbon"'));
  assert.ok(py.includes('style == "dot_mountains"'));
  assert.ok(py.includes('style == "harmonic_waves"'));
  assert.ok(py.includes('style == "triple_sine"'));
  assert.ok(py.includes('trail_amount'));
  assert.ok(py.includes('glow_intensity'));
  assert.ok(py.includes('libx264'));
  assert.ok(py.includes('CORSMiddleware'));
  assert.ok(py.includes('allow_origins=["*"]'));
});

test('generateColabNotebookJson produces valid nbformat 4 notebook matching disk copy', () => {
  const nbJson = generateColabNotebookJson();
  const nb = JSON.parse(nbJson) as {
    nbformat: number;
    metadata?: { colab?: { machine_shape?: string }; accelerator?: string; gpuClass?: string };
    cells: Array<{ cell_type: string; source: string[] }>;
  };

  assert.equal(nb.nbformat, 4);
  assert.equal(nb.metadata?.accelerator, 'GPU');
  assert.ok(Array.isArray(nb.cells) && nb.cells.length === 3);

  const combinedSource = nb.cells.map((c) => c.source.join('')).join('\n');
  assert.ok(combinedSource.includes('trycloudflare.com'));
  assert.ok(combinedSource.includes('colab_render_server.py'));
  assert.ok(combinedSource.includes('overlay_3d_engine.py'));
  assert.ok(combinedSource.includes('MixImage_3D_Renders'));
  assert.ok(combinedSource.includes('MixImage_3D_Overlays'));
  assert.ok(combinedSource.includes('h264_nvenc'));
  assert.ok(COLAB_GITHUB_NOTEBOOK_URL.includes('MIXIMAGE-BY-ZERODAY/miximage-sub'));
  assert.ok(COLAB_GITHUB_NOTEBOOK_URL.includes('colab/MixImage_Studio_Colab_GPU.ipynb'));
  assert.ok(!combinedSource.includes('mixmv.miximage.shop'), 'Notebook must not reference deleted mixmv domain');
  assert.ok(combinedSource.includes('mixsub.miximage.shop'));

  const diskPath = path.resolve(process.cwd(), 'colab/MixImage_Studio_Colab_GPU.ipynb');
  assert.ok(fs.existsSync(diskPath), 'colab/MixImage_Studio_Colab_GPU.ipynb should exist on disk');
  const diskRaw = fs.readFileSync(diskPath, 'utf8');
  assert.equal(diskRaw.replace(/\r\n/g, '\n'), nbJson.replace(/\r\n/g, '\n'));

  const publicPath = path.resolve(process.cwd(), 'public/MixImage_Studio_Colab_GPU.ipynb');
  assert.ok(fs.existsSync(publicPath), 'public/MixImage_Studio_Colab_GPU.ipynb should exist on disk');
  const publicRaw = fs.readFileSync(publicPath, 'utf8');
  assert.equal(publicRaw.replace(/\r\n/g, '\n'), nbJson.replace(/\r\n/g, '\n'));
});

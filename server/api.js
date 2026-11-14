const express = require('express');
const multer = require('multer');
const crypto = require('crypto');
const path = require('path');
const fs = require('fs');

const ID_RE = /^[0-9a-f]{24}$/;
const FINAL = new Set(['done', 'empty', 'error']);

function readJson(file, fallback) {
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch {
    return fallback;
  }
}

function digest(value) {
  return crypto.createHash('sha256').update(String(value)).digest();
}

// Запускает API заданий распознавания на отдельном порту; без токена не стартует
function startApi({ port, token, incomingDir, transcriptsDir, tmpDir, maxUploadMb, mediaExt, log }) {
  if (!token) {
    log('API заданий выключен: не задан API_TOKEN');
    return null;
  }
  const jobsDir = path.join(incomingDir, 'api');
  const outDir = path.join(transcriptsDir, 'api');
  const resultsFile = path.join(transcriptsDir, '.results.json');
  const expected = digest(token);
  fs.mkdirSync(jobsDir, { recursive: true });

  const app = express();
  const upload = multer({ dest: tmpDir, limits: { fileSize: maxUploadMb * 1024 * 1024 } });

  app.use((req, res, next) => {
    const m = /^Bearer (.+)$/.exec(req.get('authorization') || '');
    if (!m || !crypto.timingSafeEqual(digest(m[1]), expected)) {
      return res.status(401).json({ error: 'unauthorized' });
    }
    return next();
  });

  // Файлы задания во входящих: аудио, мета и кэши распознавания
  const jobFiles = (id) => {
    try {
      return fs.readdirSync(jobsDir).filter((f) => f.startsWith(`${id}.`));
    } catch {
      return [];
    }
  };
  const tombstone = (id) => path.join(jobsDir, `${id}.deleted`);

  app.get('/api/v1/health', (req, res) => res.json({ ok: true }));

  app.post('/api/v1/jobs', upload.single('file'), (req, res) => {
    const cleanup = () => {
      if (req.file) fs.unlink(req.file.path, () => {});
    };
    try {
      if (!req.file) return res.status(400).json({ error: 'missing file' });
      const ext = path.extname(req.file.originalname || '').toLowerCase();
      if (!mediaExt.has(ext)) {
        cleanup();
        return res.status(400).json({ error: 'unsupported media type' });
      }
      const body = req.body || {};
      const speakers = parseInt(body.speakers, 10);
      const meta = {
        mode: 'api',
        diarize: String(body.diarize).toLowerCase() !== 'false',
        language: /^[a-z]{2,3}$/.test(body.language || '') ? body.language : null,
        speakers: speakers > 0 && speakers <= 20 ? speakers : null,
      };
      const id = crypto.randomBytes(12).toString('hex');
      fs.writeFileSync(path.join(jobsDir, `${id}.meta.json`), JSON.stringify(meta));
      fs.renameSync(req.file.path, path.join(jobsDir, `${id}${ext}`));
      log(`API JOB: ${id}${ext} (${req.file.size} bytes, diarize=${meta.diarize})`);
      return res.json({ id });
    } catch (err) {
      log('API ERROR:', err.message);
      cleanup();
      return res.status(500).json({ error: 'server error' });
    }
  });

  app.get('/api/v1/jobs/:id', (req, res) => {
    const { id } = req.params;
    if (!ID_RE.test(id) || fs.existsSync(tombstone(id))) {
      return res.status(404).json({ error: 'not found' });
    }
    const entry = readJson(resultsFile, {})[`api/${id}`];
    if (entry && entry.status === 'done') {
      const result = readJson(path.join(outDir, `${id}.json`), null);
      if (!result) return res.status(404).json({ error: 'not found' });
      return res.json({ status: 'done', result });
    }
    if (entry && entry.status === 'error') {
      return res.json({ status: 'error', error: entry.error || '' });
    }
    if (entry && ['processing', 'empty'].includes(entry.status)) {
      return res.json({ status: entry.status });
    }
    if (jobFiles(id).some((f) => mediaExt.has(path.extname(f).toLowerCase()))) {
      return res.json({ status: 'queued' });
    }
    return res.status(404).json({ error: 'not found' });
  });

  app.delete('/api/v1/jobs/:id', (req, res) => {
    const { id } = req.params;
    if (!ID_RE.test(id)) return res.status(404).json({ error: 'not found' });
    const entry = readJson(resultsFile, {})[`api/${id}`];
    const files = jobFiles(id);
    if (files.some((f) => !f.endsWith('.deleted')) && !(entry && FINAL.has(entry.status))) {
      fs.writeFileSync(tombstone(id), '');
    }
    for (const f of files) {
      if (!f.endsWith('.deleted')) fs.rmSync(path.join(jobsDir, f), { force: true });
    }
    fs.rmSync(path.join(outDir, `${id}.json`), { force: true });
    log(`API DELETE: ${id}`);
    return res.json({ ok: true });
  });

  app.use((err, req, res, next) => {
    if (err && err.code === 'LIMIT_FILE_SIZE') {
      return res.status(413).json({ error: 'file too large' });
    }
    log('API ERROR:', err.message);
    return res.status(500).json({ error: 'server error' });
  });

  return app.listen(port, () => log(`API заданий распознавания слушает порт ${port}`));
}

module.exports = { startApi };

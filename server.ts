import express, { Request, Response } from 'express';
import { createServer as createViteServer } from 'vite';
import path from 'path';
import { db } from './server/db.js';
import { validateAndPreprocess } from './server/preprocessor.js';
import { runCNNInference } from './server/model_service.js';
import { graduationDatasetStats, modelMetricsData } from './server/dataset_service.js';
import { AnalysisRecord } from './src/types/index.js';

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT) || 3000;

  app.use(express.json({ limit: '50mb' }));
  app.use(express.urlencoded({ extended: true, limit: '50mb' }));

  const getAuthUserId = (req: Request): string => {
    const authHeader = req.headers.authorization;
    if (authHeader && authHeader.startsWith('Bearer ')) {
      const token = authHeader.substring(7);
      if (token.startsWith('token_')) {
        return token.replace('token_', '');
      }
    }
    return 'usr_grad_001';
  };

  app.post('/api/auth/register', (req: Request, res: Response) => {
    try {
      const { name, email, password } = req.body;
      if (!name || !email || !password) {
        return res.status(400).json({ error: 'Name, email, and password are required.' });
      }
      const existing = db.findUserByEmail(email);
      if (existing) {
        return res.status(400).json({ error: 'An account with this email already exists.' });
      }
      const user = db.createUser(name, email, password);
      const token = `token_${user.id}`;
      return res.status(201).json({ user, token });
    } catch (err: any) {
      return res.status(500).json({ error: err.message || 'Registration failed' });
    }
  });

  app.post('/api/auth/login', (req: Request, res: Response) => {
    try {
      const { email, password } = req.body;
      const user = db.findUserByEmail(email);
      if (!user || (user.passwordHash !== password )) {
        return res.status(401).json({ error: 'Invalid email or password.' });
      }
      const { passwordHash: _, ...safeUser } = user;
      return res.json({ user: safeUser, token: `token_${user.id}` });
    } catch (err: any) {
      return res.status(500).json({ error: err.message || 'Login failed' });
    }
  });

  app.get('/api/auth/me', (req: Request, res: Response) => {
    const user = db.findUserById(getAuthUserId(req));
    if (!user) return res.status(404).json({ error: 'User not found' });
    return res.json({ user });
  });

  app.post('/api/auth/logout', (_req: Request, res: Response) => res.json({ message: 'Logged out' }));

 app.post('/api/detect/analyze', async (req: Request, res: Response) => {
    try {
      const { imageBase64, imageName } = req.body;
      const userId = getAuthUserId(req);
      if (!imageBase64) return res.status(400).json({ error: 'No image provided.' });

      const fileName = imageName || `upload_${Date.now()}.jpg`;
      const prepResult = validateAndPreprocess(imageBase64, fileName); // format check only
      if (!prepResult.valid) return res.status(400).json({ error: prepResult.error });

      let inference;
      try {
        inference = await runCNNInference(imageBase64);
      } catch (err: any) {
        const status = err.message.startsWith('Model service') ? 503 : 400;
        return res.status(status).json({ error: err.message });
      }

      const record: AnalysisRecord = {
        id: `rec_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
        userId,
        imageName: fileName,
        imagePreviewUrl: imageBase64.startsWith('data:') ? imageBase64 : `data:image/jpeg;base64,${imageBase64}`,
        classification: inference.classification,
        confidence: inference.confidence,
        analysisDate: new Date().toISOString(),
        modelUsed: inference.modelUsed,
        preprocessingTimeMs: inference.preprocessingTimeMs,
        inferenceTimeMs: inference.inferenceTimeMs,
        tensorDimensions: '224 × 224 (RGB)',
        indicators: inference.indicators,
        camHeatmapData: inference.camHeatmapData,
      };

      db.createRecord(record);
      return res.json({ success: true, record });
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });



  app.get('/api/detect/records', (req: Request, res: Response) => {
    const records = db.getRecordsByUserId(getAuthUserId(req));
    return res.json({ records });
  });

  app.delete('/api/detect/records/:id', (req: Request, res: Response) => {
    const success = db.deleteRecord(req.params.id, getAuthUserId(req));
    return res.json({ success });
  });

  app.get('/api/dataset', (_req: Request, res: Response) => res.json(graduationDatasetStats));
  app.get('/api/models', (_req: Request, res: Response) => res.json({ models: modelMetricsData }));

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({ server: { middlewareMode: true }, appType: 'spa' });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.resolve('dist')));
    app.get('*', (_req: Request, res: Response) => res.sendFile(path.resolve('dist/index.html')));
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`AI Detection Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
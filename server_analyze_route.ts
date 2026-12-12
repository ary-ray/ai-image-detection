// TruthLens AI - replacement for the /api/detect/analyze route in server.ts (Step 2).
// Replace the whole old  app.post('/api/detect/analyze', ...)  block with this one.
// Changes: the handler is async, it awaits the real model, it uses the MEASURED
// times from Python, and it returns 503 (not a fake result) if the model is down.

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

/**
 * ISRO LISS-IV Cloud Removal Framework - Production Server
 * 
 * Express reverse-proxy server that:
 * 1. Spawns the FastAPI backend (Uvicorn) on port 8000.
 * 2. Serves the pre-compiled React frontend static files from /dist on port 3000.
 * 3. Proxies API requests (/api/*) to the FastAPI backend.
 */

import express from 'express';
import path from 'path';
import { spawn } from 'child_process';
import { createProxyMiddleware } from 'http-proxy-middleware';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3000;
const BACKEND_PORT = 8000;
const BACKEND_HOST = '127.0.0.1';

// 1. Spawn FastAPI Backend in the background
console.log('Starting FastAPI backend server...');
const pythonProcess = spawn('python3', [
  '-m', 'uvicorn', 'backend.main:app',
  '--host', BACKEND_HOST,
  '--port', BACKEND_PORT.toString(),
  '--workers', '2'
], {
  stdio: 'inherit',
  env: { ...process.env, PYTHONUNBUFFERED: '1' }
});

pythonProcess.on('error', (err) => {
  console.error('Failed to start FastAPI backend process:', err);
});

pythonProcess.on('exit', (code, signal) => {
  console.log(`FastAPI backend exited with code ${code} and signal ${signal}`);
});

// 2. Proxy API requests to backend
app.use('/api', createProxyMiddleware({
  target: `http://${BACKEND_HOST}:${BACKEND_PORT}`,
  changeOrigin: true,
  logLevel: 'info',
  onError: (err, req, res) => {
    res.status(502).json({ detail: "Gateway Error: FastAPI backend is starting up or unreachable." });
  }
}));

// 3. Serve Frontend Static files in production
const distPath = path.join(__dirname, 'dist');
app.use(express.static(distPath));

// Fallback all other requests to index.html for Single Page Application routing
app.get('*', (req, res) => {
  res.sendFile(path.join(distPath, 'index.html'));
});

// 4. Start listening on Port 3000
app.listen(PORT, '0.0.0.0', () => {
  console.log(`=============================================================`);
  console.log(`Production server running on http://0.0.0.0:${PORT}`);
  console.log(`Reverse-proxying /api to http://${BACKEND_HOST}:${BACKEND_PORT}`);
  console.log(`=============================================================`);
});

// Graceful shutdown handling
process.on('SIGTERM', () => {
  console.log('SIGTERM signal received. Shutting down gracefully...');
  pythonProcess.kill('SIGTERM');
  process.exit(0);
});

process.on('SIGINT', () => {
  console.log('SIGINT signal received. Shutting down gracefully...');
  pythonProcess.kill('SIGINT');
  process.exit(0);
});

# Repair NLP API - Render Deployment

🚀 **FastAPI backend for AI-powered repair assistance** - Ready for Render deployment

## 🎯 Models Used

This API integrates two specialized AI models from Hugging Face:

- **Q&A Model**: [`Vedant367/model_qna`](https://huggingface.co/Vedant367/model_qna) - T5-based repair Q&A
- **Anomaly Detection**: [`Vedant367/models_anamoly`](https://huggingface.co/Vedant367/models_anamoly) - Safety analysis

## 🚀 Deploy to Render

### Option 1: Direct GitHub Deploy (Recommended)

1. **Push to GitHub**:
   ```bash
   git add .
   git commit -m "Add Render deployment configuration"
   git push origin main
   ```

2. **Deploy on Render**:
   - Go to [render.com](https://render.com)
   - Create new "Web Service"
   - Connect your GitHub repository
   - Select this folder: `render_deployment/`
   - Use auto-detected settings or configure manually:

### Manual Configuration:

**Build Settings:**
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`

**Environment Variables** (copy from `.env.example`):
```bash
PYTHON_VERSION=3.9.18
HF_HOME=/tmp/huggingface
HF_MODEL_QNA=Vedant367/model_qna
HF_MODEL_ANOMALY=Vedant367/models_anamoly
ENVIRONMENT=production
LOG_LEVEL=info
CORS_ORIGINS=https://your-frontend-app.vercel.app,http://localhost:3000
```

### Option 2: Infrastructure as Code

Use the included `render.yaml` for automated deployment:

```bash
# Render will automatically detect and use render.yaml
# Just connect your repo and deploy!
```

## 📊 API Endpoints

### Health Check
- `GET /` - Basic health check
- `GET /health` - Detailed health with model status
- `GET /models` - Model information

### Core Features  
- `POST /ask` - Ask repair questions
- `POST /detect` - Analyze repair steps for anomalies

### API Documentation
- `/docs` - Swagger UI (Interactive API docs)
- `/redoc` - ReDoc documentation

## 🔧 Local Testing

Test the deployment configuration locally:

```bash
# Install dependencies
pip install -r requirements.txt

# Run with production settings
python main.py

# Or use uvicorn directly
uvicorn main:app --host 0.0.0.0 --port 8000
```

## 🌐 After Deployment

1. **Note your Render URL**: `https://repair-nlp-api-xyz.onrender.com`
2. **Update CORS**: Add your frontend domain to `CORS_ORIGINS`
3. **Test endpoints**: Visit `/docs` for interactive testing
4. **Monitor logs**: Check Render dashboard for deployment status

## ⚡ Performance Notes

- **First Request**: May take 30-60s (model loading)
- **Subsequent Requests**: ~1-3s response time
- **Memory Usage**: ~4GB RAM (Starter plan recommended)
- **Cold Starts**: Models stay loaded after first use

## 🔒 Security Features

- **CORS Protection**: Configured for specific origins
- **Input Validation**: Pydantic models with validation
- **Error Handling**: Graceful error responses
- **Health Monitoring**: Built-in health check endpoints

## 📈 Monitoring & Logs

The API includes comprehensive logging:
- **Startup logs**: Model loading progress
- **Request logs**: API usage and performance
- **Error logs**: Detailed error information
- **Health metrics**: Model status and uptime

## 🔄 Updates & Maintenance

To update your deployment:

1. **Code changes**: Push to GitHub
2. **Auto-deploy**: Render deploys automatically
3. **Model updates**: Models auto-update from HF Hub
4. **Environment variables**: Update via Render dashboard

## 🆘 Troubleshooting

### Common Issues:

**Models not loading**:
- Check memory allocation (upgrade to Starter plan)
- Verify HF model names in environment variables

**CORS errors**:
- Ensure `CORS_ORIGINS` includes your frontend domain
- Check protocol (http vs https)

**Timeouts**:
- First request is slow (model loading) - this is normal
- Consider upgrading service plan for better performance

## 🔗 Integration

This API works seamlessly with:
- **React Frontend**: Update `REACT_APP_API_URL` to your Render URL
- **Vercel Deployment**: Add Render URL to frontend environment variables
- **HF Spaces**: Your Gradio app at https://huggingface.co/spaces/Vedant367/nlp_repair_api

## 📝 Environment Variables Reference

| Variable | Required | Description | Example |
|----------|----------|-------------|---------|
| `PYTHON_VERSION` | Yes | Python version | `3.9.18` |
| `HF_HOME` | Yes | HF cache directory | `/tmp/huggingface` |
| `HF_MODEL_QNA` | Yes | Q&A model name | `Vedant367/model_qna` |
| `HF_MODEL_ANOMALY` | Yes | Anomaly model name | `Vedant367/models_anamoly` |
| `CORS_ORIGINS` | Yes | Allowed origins | `https://yourapp.vercel.app` |
| `ENVIRONMENT` | No | Environment name | `production` |
| `LOG_LEVEL` | No | Logging level | `info` |

---

**🎉 Your Repair NLP API is ready for production deployment on Render!**

Visit your deployed API at: `https://your-service-name.onrender.com/docs`
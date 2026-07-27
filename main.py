from fastapi import FastAPI
from contextlib import asynccontextmanager
from config.settings import settings
from src.database.base import init_db
from routes import document_routes, ai_routes

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title=settings.app_name, lifespan=lifespan)

# Connect all our routes
app.include_router(document_routes.router)
app.include_router(ai_routes.router)

@app.get("/")
def health_check():
    return {"status": "healthy", "service": settings.app_name}
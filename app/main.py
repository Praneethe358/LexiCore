from fastapi import FastAPI
from app.core.config import settings
from app.services.vector_db import vector_db
from app.api.endpoints import router as api_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

# Include endpoint routes
app.include_router(api_router, prefix=settings.API_V1_STR)

@app.get("/health")
def health_check():
    db_status = vector_db.health_check()
    return {
        "status": "healthy" if db_status else "degraded",
        "vector_database": "connected" if db_status else "disconnected"
    }

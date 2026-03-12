import logging
from motor.motor_asyncio import AsyncClient, AsyncDatabase
from app.core.config import settings

logger = logging.getLogger(__name__)

class MongoDB:
    client: AsyncClient = None
    database: AsyncDatabase = None

mongodb = MongoDB()

async def connect_to_mongodb():
    """Connect to MongoDB"""
    try:
        mongodb.client = AsyncClient(settings.MONGODB_URL)
        mongodb.database = mongodb.client[settings.DATABASE_NAME]
        logger.info("Connected to MongoDB")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {str(e)}")
        raise

async def close_mongodb_connection():
    """Close MongoDB connection"""
    try:
        mongodb.client.close()
        logger.info("Disconnected from MongoDB")
    except Exception as e:
        logger.error(f"Failed to close MongoDB connection: {str(e)}")
        raise

async def get_database() -> AsyncDatabase:
    """Get MongoDB database instance"""
    return mongodb.database

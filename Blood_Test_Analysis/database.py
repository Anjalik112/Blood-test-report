import motor.motor_asyncio
import os

MONGO_URI = os.getenv("MONGO_URI")

# Name of the database to use
DB_NAME = "blood_report_test_db"

# Without MONGO_URI nothing is saved. (The old code then fell back to localhost:27017,
# and every request waited 30 s for a database that wasn't there before replying.)
if MONGO_URI:
    client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    db = client[DB_NAME]
    reports_collection = db["reports"]
else:
    client = db = reports_collection = None

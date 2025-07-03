# mongo.py
import os
from pymongo import MongoClient
from dotenv import load_dotenv
from bson.objectid import ObjectId

load_dotenv()

client = MongoClient(os.getenv("MONGO_URI"))
db = client["smart_recruitment"]

def get_collection(company_id, name):
    return db[f"{company_id}_{name}"]

def save_company_data(company_id, name, data_list):
    collection = get_collection(company_id, name)
    collection.delete_many({})
    if data_list:
        collection.insert_many(data_list)

def get_company_data(company_id, name):
    collection = get_collection(company_id, name)
    return list(collection.find({}, {'_id': False}))

# mongo.py (extensión para auth)
def get_item(collection_name, query, projection=None):
    return db[collection_name].find_one(query, projection or {'_id': False})

def insert_item(collection_name, item):
    db[collection_name].insert_one(item)

def update_item(collection_name, query, update_fields):
    db[collection_name].update_one(query, {'$set': update_fields})

def delete_item(collection_name, query):
    result = db[collection_name].delete_one(query)
    return result.deleted_count > 0

def get_all_items(collection_name, query=None, projection=None):
    return list(db[collection_name].find(query or {}, projection or {'_id': False}))

def replace_collection(collection_name, data_list):
    db[collection_name].delete_many({})
    if data_list:
        db[collection_name].insert_many(data_list)

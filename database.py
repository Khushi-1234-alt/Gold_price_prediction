# database.py
import sqlite3
import pandas as pd
from datetime import datetime
import os

class GoldPriceDatabase:
    def __init__(self, db_path="gold_prices.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS gold_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date DATE NOT NULL UNIQUE,
                spx FLOAT,
                usd FLOAT,
                slv FLOAT,
                eur FLOAT,
                gld FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
        conn.close()
        print("Database initialized successfully")
    
    def add_daily_data(self, data_dict):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO gold_prices 
                (date, spx, usd, slv, eur, gld)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                data_dict['date'], data_dict['spx'], data_dict['usd'], 
                data_dict['slv'], data_dict['eur'], data_dict['gld']
            ))
            conn.commit()
            return True
        except Exception as e:
            print(f"Error adding data: {e}")
            return False
        finally:
            conn.close()
    
    def get_all_data(self):
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM gold_prices ORDER BY date", conn)
        conn.close()
        return df
    
    def get_data_count(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM gold_prices")
        count = cursor.fetchone()[0]
        conn.close()
        return count
    
    def get_latest_date(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(date) FROM gold_prices")
        latest_date = cursor.fetchone()[0]
        conn.close()
        return latest_date
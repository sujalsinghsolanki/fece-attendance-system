# create_tables.py
import sqlite3

conn = sqlite3.connect('attendance.db')
cursor = conn.cursor()

# Students table create karo
cursor.execute('''
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    roll_number TEXT UNIQUE NOT NULL,
    email TEXT,
    photo_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
''')

print(" Students table created successfully!")
conn.commit()
conn.close()
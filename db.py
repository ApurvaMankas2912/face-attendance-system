import pyodbc

def connect_db():
    conn = pyodbc.connect(
        "Driver={SQL Server};"
        "Server=APURVA;"
        "Database=FaceAttendance;"
        "Trusted_Connection=yes;"
    )
    return conn

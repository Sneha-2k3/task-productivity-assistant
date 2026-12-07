
import mysql.connector
from mysql.connector import Error

from app.config import DB_CONFIG


def get_db_connection(): #Establish connection to the MySQL database using the configuration from app/config.py

    try:
        connection = mysql.connector.connect(
            **DB_CONFIG
        )

        if connection.is_connected():
            return connection

    except Error as e:
        print(f"MySQL connection error: {e}")
        raise

    return None

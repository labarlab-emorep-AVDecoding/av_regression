"""Methods for interacting with mysql.

DbConnect : connect to and interact with mysql server

"""

import os
import platform
import pandas as pd
from contextlib import contextmanager

if os.environ["LS2_PLATFORM"] in platform.uname().node:
    import mysql.connector
elif "dcc" in platform.uname().node:
    import pymysql
    import paramiko
    from sshtunnel import SSHTunnelForwarder


class DbConnect:
    """Supply db_emorep database connection and interaction methods.

    Attributes
    ----------
    con : mysql.connector.connection_cext.CMySQLConnection
        Connection object to database

    Methods
    -------
    close_con()
        Close database connection
    exec_many()
        Update mysql db_emorep.tbl_* with multiple values
    fetch_df()
        Return pd.DataFrame from query statement
    fetch_rows()
        Return rows from query statement

    Notes
    -----
    Requires environment variable 'SQL_PASS' to contain user password
    for mysql db_emorep.

    Example
    -------
    db_con = DbConnect()
    row = db_con.fetch_rows("select * from ref_subj limit 1")
    db_con.close_con()

    """

    def __init__(self):
        """Set con attr as mysql connection."""
        try:
            os.environ["SQL_PASS"]
        except KeyError as e:
            raise Exception(
                "No global variable 'SQL_PASS' defined in user env"
            ) from e

        if os.environ["LS2_PLATFORM"] in platform.uname().node:
            self._connect_ls2()
        elif "dcc" in platform.uname().node:
            self._connect_dcc()

    def _connect_ls2(self):
        """Connect to MySQL server from the lab server."""
        self.con = mysql.connector.connect(
            host="localhost",
            user=os.environ["USER"],
            password=os.environ["SQL_PASS"],
            database="db_emorep",
        )

    def _connect_dcc(self):
        """Connect to MySQL server from DCC."""
        try:
            os.environ["RSA_LS2"]
        except KeyError as e:
            raise Exception(
                "No global variable 'RSA_LS2' defined in user env"
            ) from e

        self._connect_ssh()
        self.con = pymysql.connect(
            host="127.0.0.1",
            user=os.environ["USER"],
            password=os.environ["SQL_PASS"],
            database="db_emorep",
            port=self._ssh_tunnel.local_bind_port,
        )

    def _connect_ssh(self):
        """Start ssh tunnel."""
        rsa_file_server = paramiko.RSAKey.from_private_key_file(
            os.environ["RSA_LS2"]
        )
        self._ssh_tunnel = SSHTunnelForwarder(
            (os.environ["LS2_IP"], 22),
            ssh_username=os.environ["USER"],
            ssh_pkey=rsa_file_server,
            remote_bind_address=("127.0.0.1", 3306),
        )
        self._ssh_tunnel.start()

    @contextmanager
    def _con_cursor(self):
        """Yield cursor."""
        cursor = self.con.cursor()
        try:
            yield cursor
        finally:
            cursor.close()

    def exec_many(self, sql_cmd: str, value_list: list):
        """Update db_emorep via executemany.

        Example
        -------
        db_con = sql_database.DbConnect()
        sql_cmd = (
            "insert ignore into ref_subj (subj_id, subj_name) values (%s, %s)"
        )
        tbl_input = [(9, "ER0009"), (16, "ER0016")]
        db_con.exec_many(sql_cmd, tbl_input)

        """
        with self._con_cursor() as cur:
            cur.executemany(sql_cmd, value_list)
            self.con.commit()

    def fetch_df(self, sql_cmd: str, col_names: list) -> pd.DataFrame:
        """Return dataframe from query output.

        Example
        -------
        db_con = sql_database.DbConnect()
        sql_cmd = "select * from ref_subj"
        col_names = ["subj_id", "subj_name"]
        df_subj = db_con.fetch_df(sql_cmd, col_names)

        """
        return pd.DataFrame(self.fetch_rows(sql_cmd), columns=col_names)

    def fetch_rows(self, sql_cmd: str) -> list:
        """Return rows from query output.

        Example
        -------
        db_con = sql_database.DbConnect()
        sql_cmd = "select * from ref_subj"
        rows = db_con.fetch_rows(sql_cmd)

        """
        with self._con_cursor() as cur:
            cur.execute(sql_cmd)
            rows = cur.fetchall()
        return rows

    def close_con(self):
        """Close database connection."""
        self.con.close()
